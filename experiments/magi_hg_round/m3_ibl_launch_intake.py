"""Pinned six-animal IBL intake for the frozen MAGI-HG M3 launch.

Only the protocol's three 180 s phases per animal are materialised.  The two M0
originals come from the already cached whole sorted Parquet objects; CSH and the
three v3 animals use archived footer projections and exact three-column ranges.
Every remote range must match a prior archived receipt, and every sidecar is
reopened from the pre-existing offline cache.  No outcome value is an input.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryFile
from urllib.error import URLError
from urllib.parse import quote, urlparse

import numpy as np

from . import launch_contract as contract
from . import m0_ibl as m0, m0_ibl_ranges as ranges, m0_ibl_sources as src
from . import m1_ibl_temporal as temporal
from .m0_ibl_sources import IntakeError

REGIONS = ("Isocortex", "TH")
SIDECARS = temporal.SIDECARS
PHASES = ("fit", "calibration", "evaluation")
PHASE_SECONDS = 180
UNITS_PER_REGION = 20

_SIDECAR_PATTERNS = {
    "ap_meta": lambda path: "/raw_ephys_data/" in path and ".ap." in path and path.endswith(".meta"),
    "sync": lambda path: "/raw_ephys_data/" in path and ".sync." in path and path.endswith(".npy"),
    "trial": lambda path: "_ibl_trials.table" in path and path.endswith(".pqt"),
    "bpod": lambda path: "_ibl_trials.intervals_bpod" in path and path.endswith(".npy"),
    "wheel_t": lambda path: "_ibl_wheel.timestamps" in path and path.endswith(".npy"),
    "wheel_x": lambda path: "_ibl_wheel.position" in path and path.endswith(".npy"),
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise IntakeError(message)


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _read_result(rel: str, sha: str, label: str) -> dict:
    path = contract.ROOT / rel
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == sha, f"{label} SHA-256 differs from its frozen pin")
    return json.loads(raw)


def _read_internal_result(rel: str) -> tuple[dict, str]:
    """Read a prior archive whose own protocol/runner pins are its frozen identity."""
    path = contract.ROOT / rel
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _check_code(pins: dict[str, str], label: str, records: dict[str, str]) -> None:
    for rel, digest in pins.items():
        path = contract.ROOT / rel
        _require(path.is_file(), f"{label} code file is missing: {rel}")
        actual = _sha_file(path)
        _require(actual == digest, f"{label} code file differs from its archived pin: {rel}")
        records[rel] = actual


def _validate_windows(windows) -> list[list[int]]:
    _require(isinstance(windows, list) and len(windows) == 3, "Each animal must have exactly three phases")
    cleaned = []
    for phase in windows:
        _require(isinstance(phase, list) and len(phase) == 2, "A phase must be a half-open second interval")
        _require(all(isinstance(x, int) and not isinstance(x, bool) for x in phase), "Phase edges must be integers")
        start, end = phase
        _require(0 <= start < end and end - start == PHASE_SECONDS, "Each phase must be 180 forward seconds")
        cleaned.append([start, end])
    fit, cal, evaluation = cleaned
    _require(fit[1] <= cal[0], "Fit must end before calibration starts")
    _require(cal[1] <= evaluation[0], "Calibration must end before evaluation starts")
    return cleaned


def _validate_panel(panel, label: str) -> list[list[int]]:
    _require(isinstance(panel, list) and len(panel) == len(REGIONS), f"{label} must have two regions")
    cleaned = []
    for region, ids in zip(REGIONS, panel, strict=True):
        _require(isinstance(ids, list) and len(ids) == UNITS_PER_REGION,
                 f"{label} {region} must have exactly {UNITS_PER_REGION} units")
        _require(all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in ids),
                 f"{label} {region} unit IDs must be nonnegative integers")
        _require(ids == sorted(set(ids)), f"{label} {region} unit IDs must be sorted and unique")
        cleaned.append(list(ids))
    _require(not set(cleaned[0]).intersection(cleaned[1]), f"{label} regions must not share units")
    return cleaned


def _counts(value, label: str) -> np.ndarray:
    array = np.asarray(value)
    _require(array.shape == (PHASE_SECONDS, len(REGIONS)), f"{label} witness must be 180 by 2")
    _require(np.issubdtype(array.dtype, np.number) and np.isfinite(array).all() and (array >= 0).all(),
             f"{label} witness is not finite nonnegative numeric data")
    rounded = np.rint(array)
    _require(np.abs(array - rounded).max(initial=0.0) <= 1e-9, f"{label} witness is not an integer count")
    return rounded.astype(np.int64)


def _rate_counts(value, label: str) -> np.ndarray:
    rates = np.asarray(value)
    _require(rates.shape == (300, len(REGIONS)), f"{label} regional rates must be 300 by 2")
    _require(np.isfinite(rates).all() and (rates >= 0).all(), f"{label} regional rates are not finite")
    scaled = rates[:PHASE_SECONDS] * UNITS_PER_REGION
    counts = np.rint(scaled).astype(np.int64)
    _require(np.abs(scaled - counts).max(initial=0.0) <= 1e-9, f"{label} fit rate is not an exact count")
    return counts


def _fit_reference(mean, rho, scale, source: str) -> dict:
    return {"mean_hz_per_unit": np.asarray(mean, dtype=np.float64).tolist(),
            "rho": np.asarray(rho, dtype=np.float64).tolist(),
            "scale_hz_per_unit": None if scale is None else np.asarray(scale, dtype=np.float64).tolist(),
            "source": source}


def _path_prefix(url: str) -> str:
    path = urlparse(url).path
    marker = "/alf/probe00/pykilosort/"
    _require(marker in path, "Sorted insertion URL has no session prefix")
    return path.split(marker, 1)[0] + "/"


def _session_objects(objects: list[dict], prefix: str) -> list[dict]:
    return [row for row in objects
            if row.get("url") and "byte_range_half_open" not in row
            and urlparse(row["url"]).path.startswith(prefix)]


def _passing_object(objects: list[dict], prefix: str) -> dict:
    rows = [row for row in _session_objects(objects, prefix) if "passingSpikes.table" in row["url"]]
    _require(len(rows) == 1, "Expected exactly one archived sorted insertion object")
    row = rows[0]
    _require(all(key in row for key in ("url", "bytes", "sha256", "listed_etag")),
             "Archived sorted object lacks size, digest or ETag")
    return {"url": row["url"], "bytes": int(row["bytes"]), "sha256": row["sha256"],
            "listed_etag": row["listed_etag"]}


def _sidecar_pins(objects: list[dict], prefix: str) -> dict[str, dict]:
    rows = _session_objects(objects, prefix)
    pins = {}
    for slot, pattern in _SIDECAR_PATTERNS.items():
        matches = [row for row in rows if pattern(urlparse(row["url"]).path)]
        _require(len(matches) == 1, f"Expected exactly one archived {slot} sidecar")
        row = matches[0]
        _require(all(key in row for key in ("url", "bytes", "sha256", "listed_etag")),
                 f"Archived {slot} sidecar lacks size, digest or ETag")
        pins[slot] = {"url": row["url"], "bytes": int(row["bytes"]),
                      "sha256": row["sha256"], "listed_etag": row["listed_etag"]}
    return pins


def _prior_ranges(objects: list[dict]) -> list[dict]:
    priors = []
    for row in objects:
        if "byte_range_half_open" not in row:
            continue
        priors.append({"url": row["url"], "listed_etag": row.get("listed_etag"),
                       "purpose": row["purpose"], "row_group": row["row_group"],
                       "byte_range_half_open": list(row["byte_range_half_open"]),
                       "bytes": int(row["bytes"]), "sha256": row["sha256"]})
    _require(priors, "Archived range receipt is empty")
    return priors


def _asset_url(bucket: str, key: str) -> str:
    return bucket + quote(key, safe="/")


def _cache_name(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest() + Path(urlparse(url).path).suffix


def _load_materials(m0_cache: Path, v3_cache: Path) -> dict:
    for cache in (m0_cache, v3_cache):
        _require(cache.is_dir(), f"Pinned cache directory is missing: {cache}")
    protocol = contract.load_protocol()
    pins = protocol["m3"]["inputs"]
    loaded = {name: contract.pinned_json(pin) for name, pin in pins.items()}
    m0_results, m0_protocol = loaded["m0"], loaded["m0_protocol"]
    range_results, mean_protocol = loaded["range"], loaded["mean_protocol"]
    replication_protocol = loaded["replication_protocol"]
    v3_protocol, v3_split, v3_results = loaded["v3_protocol"], loaded["v3_split"], loaded["v3"]

    _require(m0_results.get("protocol_sha256") == pins["m0_protocol"]["sha256"],
             "M0 results were not produced by the pinned M0 protocol")
    _require(m0_results.get("regions_in_column_order") == list(REGIONS)
             and m0_results.get("chosen_units_per_region") == UNITS_PER_REGION,
             "M0 panel layout differs from the fixed two-region 20-unit scheme")
    _require(sum(bool(row.get("pass")) for row in m0_results.get("sessions", [])) == 2,
             "M0 archive must contain the two accepted original sessions")
    _require(m0_protocol.get("sampling", {}).get("parent_regions") == list(REGIONS),
             "M0 protocol regions differ from the fixed regions")

    range_protocol = _read_result("results/magi_hg/m0_ibl_range_v1_protocol.json",
                                  range_results["protocol_sha256"], "M0 range protocol")
    _require(range_protocol["parent"]["protocol_sha256"] == pins["m0_protocol"]["sha256"]
             and range_protocol["parent"]["results_sha256"] == pins["m0"]["sha256"],
             "M0 range protocol parent does not identify the pinned M0 round")
    _require(range_results.get("parent_results_sha256") == pins["m0"]["sha256"]
             and range_results.get("supplement_acceptance") is True
             and range_results.get("regions_in_column_order") == list(REGIONS)
             and range_results.get("units_per_region") == UNITS_PER_REGION,
             "M0 range results do not belong to the pinned M0 round")
    session = range_results.get("session", {})
    _require(session.get("pass") is True and session.get("clock", {}).get("ap_pass") is True
             and session.get("clock", {}).get("bpod_pass") is True,
             "M0 range session did not pass the frozen clocks")

    replication_protocol_pin = pins["replication_protocol"]
    calibration_pin = replication_protocol["sources"]["discovery_results"]
    calibration_results = _read_result(calibration_pin["path"], calibration_pin["sha256"],
                                       "M1 calibration results")
    _require(calibration_results.get("protocol_sha256") == pins["mean_protocol"]["sha256"],
             "M1 calibration results were not produced by the pinned M1 protocol")
    _require(calibration_results.get("m0_archive_sha256") == pins["range"]["sha256"],
             "M1 calibration results do not bind the pinned M0 range archive")
    _require(calibration_results.get("sources", {}).get("m0_range_protocol", {}).get("sha256")
             == range_results["protocol_sha256"],
             "M1 calibration range-protocol digest differs from the M0 range protocol")
    identity = calibration_results.get("identity", {})
    _require(identity.get("subject") == session.get("subject")
             and identity.get("eid") == session.get("eid")
             and identity.get("pid") == session.get("pid")
             and identity.get("probe_name") == session.get("probe_name"),
             "M1 calibration identity differs from the M0 range session")

    replication_results, replication_results_sha = _read_internal_result(
        replication_protocol["output"])
    _require(replication_results.get("protocol_sha256") == replication_protocol_pin["sha256"],
             "M1 replication results were not produced by the pinned replication protocol")
    _require(replication_results.get("runner_sha256")
             == hashlib.sha256((contract.ROOT / "experiments/magi_hg_round/m1_ibl_mean_replication.py")
                               .read_bytes()).hexdigest(),
             "M1 replication results runner differs from the archived code")
    _require(replication_results.get("panel") == replication_protocol.get("panel"),
             "M1 replication panel differs from its protocol")
    _require(replication_results.get("sources", {}).get("m0_results", {}).get("sha256") == pins["m0"]["sha256"]
             and replication_results.get("sources", {}).get("discovery_results", {}).get("sha256")
             == calibration_pin["sha256"],
             "M1 replication archive does not bind the pinned M0 and calibration results")

    _require(v3_results.get("protocol_sha256") == pins["v3_protocol"]["sha256"],
             "v3 results were not produced by the pinned v3 protocol")
    _require(v3_results.get("split_sha256") == pins["v3_split"]["sha256"],
             "v3 results do not bind the pinned v3 split")
    _require(v3_split.get("protocol_sha256") == pins["v3_protocol"]["sha256"]
             and v3_split.get("complete") is True,
             "v3 split is not the complete pinned split")
    _require(v3_results.get("panel", {}).get("region_order") == list(REGIONS)
             and v3_results.get("panel", {}).get("units_per_region") == UNITS_PER_REGION
             and v3_results.get("panel", {}).get("bin_s") == 1
             and v3_results.get("panel", {}).get("phase_duration_s") == PHASE_SECONDS,
             "v3 result panel differs from the fixed two-region 20-unit scheme")
    screened = v3_split.get("screened", [])
    eligible = {row.get("subject") for row in screened if row.get("disposition") == "eligible"}
    folds = {row.get("subject") for row in v3_results.get("folds", [])}
    _require(len(screened) == 3 and all(row.get("disposition") == "eligible" for row in screened)
             and eligible == folds == {"ZFM-01935", "UCLA006", "MFD_09"}
             and set(v3_results.get("local_fits", {})) == eligible,
             "v3 split does not select exactly the three frozen result folds")
    _require(v3_split.get("transport", {}).get("registry", {}).get("http_gets") == 0,
             "v3 admission did not reuse the pinned registry offline")
    _require(v3_protocol.get("enrollment", {}).get("regions") == list(REGIONS)
             and v3_protocol.get("enrollment", {}).get("units_per_region") == UNITS_PER_REGION
             and v3_protocol.get("enrollment", {}).get("phase_s") == PHASE_SECONDS,
             "v3 protocol enrollment differs from the fixed two-region 20-unit scheme")

    code = {}
    _check_code(m0_results.get("source_sha256", {}), "M0", code)
    _check_code(range_results.get("source_sha256", {}), "M0 range", code)
    _check_code(v3_protocol.get("sources", {}).get("code_sha256", {}), "v3", code)
    _check_code(v3_results.get("runner_sha256", {}), "v3 runner", code)
    _check_code({"experiments/magi_hg_round/m1_ibl_regional_baseline.py":
                 replication_protocol["sources"]["baseline_runner_sha256"],
                 "experiments/magi_hg_round/m1_ibl_temporal.py":
                 replication_protocol["sources"]["temporal_reader_sha256"]}, "M1", code)
    _check_code({"experiments/magi_hg_round/m1_ibl_mean_calibration.py":
                 calibration_results["runner_sha256"],
                 "experiments/magi_hg_round/m1_ibl_mean_replication.py":
                 replication_results["runner_sha256"]}, "M1 archive", code)

    core = protocol["m3"]["core"]
    _require(core["bin_ms"] == [1000, 100] and core["dimensions"] == [2, 8]
             and core["contexts"] == ["C0", "C2"] and core["sensitivity_bin_ms"] == 250
             and core["sensitivity_dimensions_at_100ms"] == [4, 16]
             and core["horizons_s"] == [1, 5, 15, 30] and core["mean_half_life_s"] == 60
             and core["rho_bound"] == 0.995 and core["ridge_relative"] == 0.01,
             "M3 core arm configuration differs from the frozen launch")
    transport = protocol["m3"]["transport"]
    _require(transport["max_remote_gets"] == 60 and transport["max_remote_bytes"] == 268435456
             and transport["socket_timeout_s"] == 18,
             "M3 transport ceilings differ from the frozen launch")
    windows = protocol["m3"]["windows_s_half_open"]
    _require(len(windows) == 6, "The launch must admit exactly six animals")
    for windows_for_animal in windows.values():
        _validate_windows(windows_for_animal)

    return {"protocol": protocol, "input_pins": pins, "code_pins": code,
            "replication_results_sha256": replication_results_sha,
            "m0_results": m0_results, "m0_protocol": m0_protocol,
            "range_protocol": range_protocol, "range_results": range_results,
            "mean_protocol": mean_protocol, "calibration_results": calibration_results,
            "replication_protocol": replication_protocol, "replication_results": replication_results,
            "v3_protocol": v3_protocol, "v3_split": v3_split, "v3_results": v3_results,
            "m0_cache": m0_cache.resolve(), "v3_cache": v3_cache.resolve()}


def _spec_m0(subject: str, windows: list[list[int]], materials: dict) -> dict:
    m0_results, replication = materials["m0_results"], materials["replication_results"]
    rows = [row for row in m0_results["sessions"] if row.get("subject") == subject]
    _require(len(rows) == 1, f"M0 archive must hold exactly one session for {subject}")
    session = rows[0]
    _require(session.get("pass") is True and session.get("clock", {}).get("ap_pass") is True
             and session.get("clock", {}).get("bpod_pass") is True,
             f"{subject} M0 session did not pass the frozen clocks")
    _require(all(key in session for key in ("lab", "date", "eid", "pid", "probe_name")),
             f"{subject} M0 session lacks identity fields")
    panel = _validate_panel([session["selected_panel"][region]["selected_cluster_ids"]
                             for region in REGIONS], f"{subject} M0 panel")

    edges = np.asarray(session["bin_edges_session_s"], dtype=np.float64)
    rates = np.asarray(session["region_rates_hz_per_unit"], dtype=np.float64)
    _require(edges.shape == (301,) and rates.shape == (300, len(REGIONS)),
             f"{subject} M0 rate archive has the wrong shape")
    _require(np.array_equal(edges, np.arange(edges[0], edges[0] + 301, 1)),
             f"{subject} M0 rate grid is not contiguous integer seconds")
    fit = windows[0]
    _require([edges[0], edges[PHASE_SECONDS]] == fit,
             f"{subject} M0 fit window differs from the frozen first 180 s")

    animals = [row for row in replication["animals"] if row.get("subject") == subject]
    _require(len(animals) == 1, f"M1 replication archive must hold exactly one record for {subject}")
    replicated = animals[0]
    _require(replicated.get("panel_cluster_ids_by_region") == panel,
             f"{subject} replication panel differs from the M0 panel")
    _require(replicated.get("local_fit_span_s") == fit,
             f"{subject} replication fit span differs from the M0 fit window")
    _require(replicated.get("pairs", [{}])[0].get("calibration_s") == windows[1]
             and replicated.get("pairs", [{}])[0].get("evaluation_s") == windows[2],
             f"{subject} replication pair differs from the frozen calibration/evaluation windows")
    by_window = {tuple(row["session_s_half_open"]): row for row in replicated.get("windows", [])}
    witness = {"fit": {"counts": _rate_counts(rates, f"{subject} fit"),
                       "source": "m0_ibl_v1_results.sessions.region_rates_hz_per_unit[0:180]"}}
    for name, span in zip(PHASES[1:], windows[1:], strict=True):
        row = by_window.get(tuple(span))
        _require(row is not None and row.get("coverage_pass") is True,
                 f"{subject} replication {name} window is missing or unqualified")
        witness[name] = {"counts": _counts(row["panel_counts_by_bin"], f"{subject} {name}"),
                         "source": f"m1_ibl_mean_replication_v1_results.animals.windows[{span[0]},{span[1]})"}

    protocol_animals = [row for row in materials["replication_protocol"]["animals"]
                        if row.get("subject") == subject]
    protocol_windows = [(pair.get("calibration_s"), pair.get("evaluation_s"))
                        for pair in (protocol_animals[0].get("pairs", []) if protocol_animals else [])]
    result_windows = [(pair.get("calibration_s"), pair.get("evaluation_s"))
                      for pair in replicated.get("pairs", [])]
    _require(len(protocol_animals) == 1 and protocol_windows == result_windows,
             f"{subject} replication protocol pair differs from its result archive")
    flat_windows = [window for pair in protocol_animals[0]["pairs"]
                    for window in (pair["calibration_s"], pair["evaluation_s"])]
    archived_plans = protocol_animals[0]["row_groups_per_window"]
    _require(len(archived_plans) == len(flat_windows),
             f"{subject} replication row-group plan is misaligned with its pairs")
    plan_by_window = {tuple(window): list(plan) for window, plan in zip(flat_windows, archived_plans, strict=True)}
    expected_plans = [None, plan_by_window.get(tuple(windows[1])),
                      plan_by_window.get(tuple(windows[2]))]
    _require(expected_plans[1] is not None and expected_plans[2] is not None,
             f"{subject} replication plan lacks the frozen calibration/evaluation windows")

    candidates = [row for row in m0_results["remote"]["objects"]
                  if row.get("url") and "passingSpikes.table" in row["url"]
                  and f"/Subjects/{subject}/" in row["url"]]
    _require(len(candidates) == 1, f"{subject} must have exactly one archived whole sorted object")
    passing = _passing_object(m0_results["remote"]["objects"], _path_prefix(candidates[0]["url"]))
    _require(passing["url"] == candidates[0]["url"] and passing["bytes"] == int(candidates[0]["bytes"])
             and passing["sha256"] == candidates[0]["sha256"],
             f"{subject} whole sorted object receipt is inconsistent")
    sidecars = _sidecar_pins(m0_results["remote"]["objects"], _path_prefix(passing["url"]))
    _require(materials["m0_protocol"]["sources"]["bucket"], "M0 protocol has no public bucket")

    return {"subject": subject, "kind": "local_m0", "cache": "m0", "windows": windows,
            "panel": panel, "panel_source": "m0_ibl_v1_results.sessions.selected_panel",
            "identity": {key: session[key] for key in ("subject", "eid", "pid", "lab", "date", "probe_name")},
            "windows_source": "m0 fit + m1_ibl_mean_replication first pair",
            "witness": witness, "sidecars": sidecars,
            "object": passing, "expected_local_row_groups": expected_plans,
            "fit_reference": _fit_reference(session["baseline"]["fit_mean_hz"],
                                            session["baseline"]["fit_rho"], None,
                                            "m0_ibl_v1_results.sessions.baseline")}


def _spec_csh(subject: str, windows: list[list[int]], materials: dict) -> dict:
    range_results = materials["range_results"]
    session = range_results["session"]
    _require(session.get("subject") == subject, "M0 range session subject differs from the launch")
    _require(session.get("pass") is True and session.get("clock", {}).get("ap_pass") is True
             and session.get("clock", {}).get("bpod_pass") is True,
             "CSH range session did not pass the frozen clocks")
    panel = _validate_panel([session["selected_panel"][region]["selected_cluster_ids"]
                             for region in REGIONS], "CSH M0 panel")
    edges = np.asarray(session["bin_edges_session_s"], dtype=np.float64)
    rates = np.asarray(session["region_rates_hz_per_unit"], dtype=np.float64)
    _require(edges.shape == (301,) and rates.shape == (300, len(REGIONS)),
             "CSH M0 rate archive has the wrong shape")
    _require([edges[0], edges[PHASE_SECONDS]] == windows[0],
             "CSH fit window differs from the frozen first 180 s")
    pair = materials["mean_protocol"]["windows"]["pairs"][0]
    _require([pair["calibration_s"], pair["evaluation_s"]] == windows[1:],
             "CSH must use the first frozen M1 calibration pair")

    calibration = materials["calibration_results"]
    by_window = {tuple(row["session_s_half_open"]): row for row in calibration["windows"]}
    witness = {"fit": {"counts": _rate_counts(rates, "CSH fit"),
                       "source": "m0_ibl_range_v1_results.session.region_rates_hz_per_unit[0:180]"}}
    for name, span in zip(PHASES[1:], windows[1:], strict=True):
        row = by_window.get(tuple(span))
        _require(row is not None and row.get("coverage_pass") is True,
                 f"CSH calibration {name} window is missing or unqualified")
        witness[name] = {"counts": _counts(row["panel_counts_by_bin"], f"CSH {name}"),
                         "source": f"m1_ibl_mean_calibration_v1_results.windows[{span[0]},{span[1]})"}

    protocol = materials["range_protocol"]
    eligible = [row for row in protocol["metadata_feasibility"]["eligible_in_order"]
                if row.get("pid") == session["pid"]]
    _require(len(eligible) == 1, "CSH sorted object is not uniquely pinned by the M0 range protocol")
    pin = eligible[0]
    _require(pin.get("subject") == subject, "CSH range-protocol asset subject differs")
    bucket = materials["m0_protocol"]["sources"]["bucket"]
    passing = {"url": _asset_url(bucket, pin["passing"]["key"]), "key": pin["passing"]["key"],
               "bytes": int(pin["passing"]["size"]), "listed_etag": pin["passing"]["etag"],
               "sha256": None}
    sidecars = _sidecar_pins(calibration["remote"]["objects"], _path_prefix(passing["url"]))
    priors = _prior_ranges(range_results["remote"]["objects"]) + \
        _prior_ranges(calibration["remote"]["objects"])
    return {"subject": subject, "kind": "range_csh", "cache": "m0", "windows": windows,
            "panel": panel, "panel_source": "m0_ibl_range_v1_results.session.selected_panel",
            "identity": {key: session[key] for key in ("subject", "eid", "pid", "lab", "date", "probe_name")},
            "windows_source": "m0 range fit + first M1 calibration pair",
            "witness": witness, "sidecars": sidecars, "object": passing, "prior_ranges": priors,
            "footer_sha256": pin["footer_sha256"], "upper_bytes": int(pin["upper_bytes"]),
            "range_transport": protocol["transport"],
            "fit_reference": _fit_reference(session["baseline"]["fit_mean_hz"],
                                            session["baseline"]["fit_rho"], None,
                                            "m0_ibl_range_v1_results.session.baseline")}


def _spec_v3(subject: str, windows: list[list[int]], materials: dict) -> dict:
    split, results = materials["v3_split"], materials["v3_results"]
    rows = [row for row in split.get("screened", []) if row.get("subject") == subject]
    _require(len(rows) == 1 and rows[0].get("disposition") == "eligible",
             f"{subject} is not one unique eligible v3 target")
    record = rows[0]
    folds = [row for row in results.get("folds", []) if row.get("subject") == subject]
    _require(len(folds) == 1, f"{subject} must have one v3 result fold")
    fold = folds[0]
    _require(all(record.get(key) == fold.get(key)
                 for key in ("subject", "eid", "pid", "lab", "probe_name")),
             f"{subject} v3 split and result identities differ")
    panel = _validate_panel(fold.get("fixed_panel", []), f"{subject} v3 fixed panel")
    support = fold.get("fit_panel_support", {})
    _require(all(support.get(region, {}).get("selected_cluster_ids") == panel[index]
                 for index, region in enumerate(REGIONS)),
             f"{subject} v3 fixed panel differs from its fit-only support record")
    qualified = record.get("qualified_units", {})
    _require(all(set(panel[index]).issubset(set(qualified.get(region, [])))
                 for index, region in enumerate(REGIONS)),
             f"{subject} v3 fixed panel exceeds the frozen qualified unit pool")

    selected = record.get("selected", {})
    _require(selected.get("windows_s_half_open") == windows,
             f"{subject} v3 selected windows differ from the frozen launch")
    _require(selected.get("eligible") is True and selected.get("ap_anchors_cover") is True,
             f"{subject} v3 split is not an eligible AP-covered choice")
    _require(fold.get("fit_phase", {}).get("session_s_half_open") == windows[0]
             and [row.get("session_s_half_open") for row in fold.get("windows", [])] == windows[1:],
             f"{subject} v3 result phase spans differ from the frozen launch")
    coverage = selected.get("behavior_coverage", [])
    _require(len(coverage) == 3 and len(fold.get("windows", [])) == 2,
             f"{subject} v3 behavior coverage ledger is incomplete")
    phase_rows = [fold["fit_phase"], *fold["windows"]]
    _require(all(all(block[key] == audit[key] for key in ("complete_trials", "wheel_coverage_pass", "task_coverage_pass"))
                 for block, audit in zip(phase_rows, coverage, strict=True)),
             f"{subject} v3 phase behavior gates differ from the split")

    witness = {}
    for name, block in zip(PHASES, phase_rows, strict=True):
        _require(block.get("coverage_pass") is True, f"{subject} v3 {name} phase is not qualified")
        witness[name] = {"counts": _counts(block["panel_counts_by_bin"], f"{subject} v3 {name}"),
                         "source": f"m2_ibl_loao_v3_results.folds.{name}"}

    asset = record["asset"]
    url = _asset_url(materials["m0_protocol"]["sources"]["bucket"], asset["key"])
    priors = [row for row in results["transport"]["ranges"] if row.get("url") == url]
    _require(priors, f"{subject} v3 ranges have no archived prior receipts")
    planned = {(row["row_group"], row["purpose"], tuple(row["byte_range_half_open"]))
               for row in selected["planned_ranges"]}
    available = {(row["row_group"], row["purpose"], tuple(row["byte_range_half_open"]))
                 for row in priors if row["purpose"] in temporal.SORT_FIELDS}
    _require(planned == available, f"{subject} v3 planned ranges differ from archived receipts")
    metadata = {row["purpose"] for row in priors if row["purpose"] in ("header", "trailer", "footer")}
    _require(metadata == {"header", "trailer", "footer"}, f"{subject} v3 metadata receipts are incomplete")

    local_fit = results["local_fits"][subject]
    model_policy = materials["v3_protocol"]["sources"]["model_policy"]
    _require(model_policy.get("sha256") == "f20f44c26d5bcb110df7b341afd11ccb441dbe92ebe8a4db6311ad22ff403d73",
             "v3 model policy is not the pinned M1 protocol")
    rho = np.diag(np.asarray(local_fit["fit_models_in_z"]["diag_ar1_full_q"]["a"], dtype=np.float64))
    return {"subject": subject, "kind": "replay_v3", "cache": "v3", "windows": windows,
            "panel": panel, "panel_source": "m2_ibl_loao_v3_results.folds.fixed_panel",
            "identity": {key: record[key] for key in ("subject", "eid", "pid", "lab", "probe_name")},
            "windows_source": "m2_ibl_loao_v3_results fit/calibration/evaluation phases",
            "witness": witness, "sidecars": record["sidecars"], "v3_record": record,
            "prior_ranges": priors, "footer": record["footer"], "asset": asset,
            "fit_reference": _fit_reference(local_fit["fit_mean_hz_per_unit"], rho,
                                            local_fit["fit_scale_hz_per_unit"],
                                            "m2_ibl_loao_v3_results.local_fits")}


def build_specs(materials: dict) -> list[dict]:
    windows = materials["protocol"]["m3"]["windows_s_half_open"]
    expected = {"ZFM-01936", "DY_010", "CSH_ZAD_019", "ZFM-01935", "UCLA006", "MFD_09"}
    _require(set(windows) == expected, "Launch animal roster differs from the six frozen panels")
    specs = []
    for subject, spans in windows.items():
        _validate_windows(spans)
        if subject in ("ZFM-01936", "DY_010"):
            spec = _spec_m0(subject, spans, materials)
        elif subject == "CSH_ZAD_019":
            spec = _spec_csh(subject, spans, materials)
        else:
            spec = _spec_v3(subject, spans, materials)
        specs.append(spec)
    return specs


def _offline_files(pins: dict[str, dict], client: src.PublicSources) -> tuple[dict[str, Path], list[dict]]:
    files, receipts = {}, []
    for slot in SIDECARS:
        pin = pins[slot]
        path = client.fetch(pin["url"], pin["bytes"], size=pin["bytes"], etag=pin["listed_etag"],
                            sha256=pin["sha256"])
        receipt = client.ledger[-1]
        _require(receipt.get("cached") is True, f"Sidecar {slot} was not reopened from the offline cache")
        _require(receipt["url"] == pin["url"] and receipt["bytes"] == pin["bytes"]
                 and receipt["sha256"] == pin["sha256"] and receipt.get("listed_etag") == pin["listed_etag"],
                 f"Offline client returned a different {slot} object")
        files[slot] = path
        receipts.append(dict(receipt))
    return files, receipts


def _read_behavior(files: dict[str, Path], windows: list[list[int]], gate: dict) -> dict:
    trials = m0._read_trials(files["trial"])
    bpod = m0._bpod_alignment(trials["intervals_0"],
                              np.load(files["bpod"], allow_pickle=False), gate)
    wheel_t = np.load(files["wheel_t"], allow_pickle=False)
    wheel_x = np.load(files["wheel_x"], allow_pickle=False)
    covers = temporal._windows_cover_behavior(trials, wheel_t, wheel_x, windows,
                                              gate["min_scored_window_trials"])
    _require(bpod.get("bpod_pass") is True, "Published Bpod/session trial starts no longer align")
    _require(all(row["task_coverage_pass"] and row["wheel_coverage_pass"]
                 and row["complete_trials"] >= gate["min_scored_window_trials"] for row in covers),
             "A fixed phase lacks complete trial or wheel coverage")
    return {"trials": trials, "bpod": bpod, "wheel_t": wheel_t, "wheel_x": wheel_x, "covers": covers}


def _knots(files: dict[str, Path]) -> tuple[float, np.ndarray]:
    fs = m0._sample_rate(files["ap_meta"].read_text(encoding="utf-8"))
    knots = np.load(files["sync"], allow_pickle=False)
    _require(knots.ndim == 2 and knots.shape[1] == 2 and len(knots) >= 2
             and np.isfinite(knots).all() and (np.diff(knots, axis=0) > 0).all(),
             "Published AP synchronization anchors are malformed")
    return fs, knots


def _clip_checked(groups: list[tuple], span: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times, samples, clusters = temporal._clip_events(groups, span[0], span[1])
    _require(len(times) > 0 and times.ndim == 1 and samples.shape == times.shape
             and clusters.shape == times.shape and np.isfinite(times).all()
             and np.isfinite(samples).all() and np.isfinite(clusters).all(),
             "Clipped phase rows violate the sorted event contract")
    _require(bool(np.all(times >= span[0]) and np.all(times < span[1])),
             "Clipped phase rows escaped the half-open window")
    _require(m0._monotonic(times) and m0._monotonic(samples),
             "Clipped phase times or samples are not ordered")
    return times, samples, clusters


def _phase_ap(times: np.ndarray, samples: np.ndarray, fs: float, knots: np.ndarray,
              span: list[int], gate: dict) -> dict:
    ap = m0._ap_alignment(times, samples, fs, knots, gate)
    _require(ap.get("ap_pass") is True and ap.get("ap_checks") == gate["ap_map_checks"],
             "Fixed phase did not pass the full inherited AP anchor check")
    _require(knots[0, 1] <= span[0] < span[1] <= knots[-1, 1],
             "Fixed phase lies outside the published AP sync anchors")
    return ap


def _local_plan(parquet, windows: list[list[int]]) -> tuple[list[list[int]], list[int], int]:
    """Select only footer row groups that can overlap the locked phases."""
    metadata = parquet.metadata
    schema = parquet.schema_arrow
    columns = {name: schema.get_field_index(name) for name in temporal.SORT_FIELDS}
    _require(all(index >= 0 for index in columns.values()),
             "Local sorted object lacks the required three event columns")
    times_column = columns["times"]
    _require(metadata.num_row_groups > 0 and all(
        metadata.row_group(group).num_rows > 0 for group in range(metadata.num_row_groups)),
        "Local sorted object has an empty row group")
    stats = [metadata.row_group(group).column(times_column).statistics
             for group in range(metadata.num_row_groups)]
    _require(all(stat is not None and stat.has_min_max and stat.null_count == 0
                 and np.isfinite(stat.min) and np.isfinite(stat.max) for stat in stats),
             "Local sorted object lacks complete timestamp statistics")
    _require(all(left.max <= right.min for left, right in zip(stats, stats[1:])),
             "Local row-group timestamp statistics are not ordered")
    _require(all(stats[0].min <= span[0] < span[1] <= stats[-1].max for span in windows),
             "A fixed phase lies outside the local sorted recording support")
    plans = [[group for group, stat in enumerate(stats) if stat.max >= span[0] and stat.min < span[1]]
             for span in windows]
    _require(all(plans), "A fixed phase selects no local row group")
    required = sorted({group for plan in plans for group in plan})
    projected = sum(metadata.row_group(group).column(columns[name]).total_compressed_size
                    for group in required for name in temporal.SORT_FIELDS)
    _require(projected > 0, "Local selected column projection has no bytes")
    return plans, required, int(projected)


def _local_projection(pin: dict, cache: Path, windows: list[list[int]],
                      expected_plans: list[list[int] | None]) -> tuple[list[list[int]], dict, dict]:
    """Read only footer-selected row groups; row-group tails are the only excess."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = cache / _cache_name(pin["url"])
    _require(path.is_file(), f"Whole sorted object is not present in the pinned M0 cache: {path.name}")
    _require(path.stat().st_size == pin["bytes"], "Cached whole sorted object length differs from its pin")
    _require(_sha_file(path) == pin["sha256"], "Cached whole sorted object SHA-256 differs from its pin")
    parquet = pq.ParquetFile(path, pre_buffer=False)
    schema = parquet.schema_arrow
    expected_types = {"times": pa.float64(), "samples": pa.uint64(), "clusters": pa.uint16()}
    _require(all(name in schema.names and schema.field(name).type == kind
                 for name, kind in expected_types.items()),
             "Local sorted object schema differs from the pinned IBL release")
    plans, required, projected = _local_plan(parquet, windows)
    _require(len(expected_plans) == len(windows), "Local plan expectation is misaligned with the phases")
    for span, plan, expected in zip(windows, plans, expected_plans, strict=True):
        if expected is not None:
            _require(plan == list(expected),
                     f"Local row-group plan for {span} differs from the archived projection")
    loaded, previous = {}, None
    for group in required:
        table = parquet.read_row_group(group, columns=list(temporal.SORT_FIELDS), use_threads=False)
        rows = parquet.metadata.row_group(group).num_rows
        _require(len(table) == rows and not any(table[name].null_count for name in temporal.SORT_FIELDS),
                 "Local selected row group has a different row count or null event fields")
        times, samples, clusters = (table[name].to_numpy() for name in temporal.SORT_FIELDS)
        _require(m0._monotonic(times) and m0._monotonic(samples) and np.isfinite(clusters).all()
                 and int(clusters.min()) >= 0,
                 "Local selected row group is not finite and ordered")
        if previous is not None:
            _require(times[0] >= previous[0] and samples[0] >= previous[1],
                     "Local selected row groups are not globally ordered")
        previous = (times[-1], samples[-1])
        loaded[group] = (times, samples, clusters)
    audit = {"row_groups": required, "projected_column_bytes": projected,
             "row_groups_in_object": parquet.metadata.num_row_groups,
             "rows_in_object": parquet.metadata.num_rows}
    return plans, loaded, audit


def _plan_windows(view: ranges.SpikeProjection, windows: list[list[int]], limit: int) -> tuple[list[list[int]], int]:
    column = view.metadata.schema.to_arrow_schema().get_field_index("times")
    stats = [view.metadata.row_group(group).column(column).statistics
             for group in range(len(view.groups))]
    _require(stats and all(stat is not None and stat.has_min_max and stat.null_count == 0 for stat in stats)
             and all(left.max <= right.min for left, right in zip(stats, stats[1:])),
             "Sorted timestamp index is missing unordered footer statistics")
    _require(all(stats[0].min <= span[0] < span[1] <= stats[-1].max for span in windows),
             "A fixed phase lies outside the sorted recording support")
    plans = [[group for group, stat in enumerate(stats) if stat.max >= span[0] and stat.min < span[1]]
             for span in windows]
    _require(all(plans), "A fixed phase selects no sorted row group")
    required = sorted({group for plan in plans for group in plan})
    payload = sum(end - start for group in required for start, end in view.groups[group].values())
    projected = view.received + payload
    _require(projected <= limit, "Fixed phase projection exceeds the archived byte ceiling")
    return plans, projected


def _prior_map(priors: list[dict]) -> dict[tuple, dict]:
    table = {}
    for row in priors:
        key = (row["url"], row.get("purpose"), row.get("row_group"),
               tuple(row["byte_range_half_open"]))
        if key in table:
            _require(table[key]["sha256"] == row["sha256"]
                     and table[key]["bytes"] == row["bytes"],
                     "Archived prior receipts disagree on the same range")
        table[key] = row
    return table


def _verify_prior(ledger: list[dict], priors: list[dict]) -> int:
    table = _prior_map(priors)
    for row in ledger:
        key = (row["url"], row.get("purpose"), row.get("row_group"),
               tuple(row["byte_range_half_open"]))
        want = table.get(key)
        _require(want is not None, "A fetched range has no archived prior receipt")
        _require(row.get("listed_etag") == want.get("listed_etag")
                 and row["bytes"] == want["bytes"] and row["sha256"] == want["sha256"],
                 "Fetched range identity differs from its archived receipt")
        row["matches_prior_receipt"] = True
    return len(ledger)


def _remote_csh(spec: dict, materials: dict, client: src.PublicSources) -> tuple[list[dict], dict]:
    transport = spec["range_transport"]
    policy = {"max_sorted_range_bytes": transport["max_sorted_range_bytes"],
              "max_footer_bytes": transport["max_footer_bytes"]}
    passing = spec["object"]
    asset = src.Asset(key=passing["key"], size=passing["bytes"], etag=passing["listed_etag"])
    _require(passing["url"] == _asset_url(materials["m0_protocol"]["sources"]["bucket"], asset.key),
             "CSH sorted object URL is inconsistent with its pinned key")
    begin_ledger, begin_gets, begin_bytes = len(client.ledger), client.request_count, client.bytes_received
    phases = []
    with TemporaryFile() as spool:
        view = ranges.SpikeProjection(client, asset, spool, policy, spec["footer_sha256"],
                                      spec["upper_bytes"])
        plans, projected = _plan_windows(view, spec["windows"], policy["max_sorted_range_bytes"])
        _require(projected <= spec["upper_bytes"] <= policy["max_sorted_range_bytes"],
                 "CSH sorted projection exceeds the pinned upper bound")
        required = sorted({group for plan in plans for group in plan})
        for group in required:
            for name in temporal.SORT_FIELDS:
                view._fetch(*view.groups[group][name], purpose=name, group=group)
        received_ledger = client.ledger[begin_ledger:]
        _verify_prior(received_ledger, spec["prior_ranges"])
        loaded = _load_events(view, plans)
        for span, plan in zip(spec["windows"], plans, strict=True):
            times, samples, clusters = _clip_checked([loaded[group] for group in plan], span)
            phases.append({"span": span, "row_groups": list(plan), "sorted_rows": len(times),
                           "times": times, "samples": samples, "clusters": clusters})
    gets, received = client.request_count - begin_gets, client.bytes_received - begin_bytes
    _require(received == projected,
             "CSH transport did not receive exactly the bounded projection")
    return phases, {"asset": {"key": asset.key, "size": asset.size, "etag": asset.etag},
                    "row_groups_per_window": plans, "projected_bytes": projected,
                    "http_gets": gets, "bytes": received, "ranges": received_ledger}


def _load_events(view: ranges.SpikeProjection, plans: list[list[int]]) -> dict[int, tuple]:
    from . import m2_ibl_v3_replay as replay
    return replay._load_events(view, plans)


def _remote_v3(spec: dict, materials: dict, client: src.PublicSources,
               offline: src.PublicSources) -> tuple[list[dict], dict, dict, dict]:
    from . import m2_ibl_v3_replay as replay

    record, base, cfg = spec["v3_record"], materials["m0_protocol"], materials["v3_protocol"]
    transport, selected, footer = cfg["transport"], record["selected"], spec["footer"]
    policy = {"max_sorted_range_bytes": transport["max_sort_logical_object_bytes"],
              "max_footer_bytes": transport["max_footer_bytes"]}
    followup = {"row_groups_per_window": selected["row_groups_per_window"],
                "sorted_projected_bytes": selected["projected_bytes"],
                "max_sorted_projected_bytes": transport["max_projected_bytes_per_target"]}
    files = replay._sidecar_files(record, offline)
    bpod = replay._clock_recheck(record, cfg, base, files)
    fs, knots = _knots(files)
    asset = src.Asset(**record["asset"])
    begin_ledger, begin_gets, begin_bytes = len(client.ledger), client.request_count, client.bytes_received
    phases = []
    with TemporaryFile() as spool:
        view = ranges.SpikeProjection(client, asset, spool, policy, footer["sha256"],
                                      footer["upper_bytes"])
        plans = temporal._plan_groups(view, spec["windows"], followup)
        _require(plans == selected["row_groups_per_window"],
                 "v3 footer plan differs from the frozen selected row groups")
        expected = replay._check_ranges(view, footer, plans, selected, transport, asset)
        replay._fetch_ranges(view, client, expected, asset)
        received_ledger = client.ledger[begin_ledger:]
        _verify_prior(received_ledger, spec["prior_ranges"])
        loaded = replay._load_events(view, plans)
        for span, plan in zip(spec["windows"], plans, strict=True):
            times, samples, clusters, ap = replay._clip_phase(loaded, plan, span,
                                                              base["clock_gate"], fs, knots,
                                                              record["ap_anchor_span_s"])
            phases.append({"span": span, "row_groups": list(plan), "sorted_rows": len(times),
                           "times": times, "samples": samples, "clusters": clusters, "ap": ap})
    gets, received = client.request_count - begin_gets, client.bytes_received - begin_bytes
    _require(received == selected["projected_bytes"],
             "v3 transport did not receive exactly the frozen projection")
    behavior = {"trials": m0._read_trials(files["trial"]), "bpod": bpod,
                "wheel_t": np.load(files["wheel_t"], allow_pickle=False),
                "wheel_x": np.load(files["wheel_x"], allow_pickle=False),
                "covers": selected["behavior_coverage"]}
    transport_record = {"asset": {"key": asset.key, "size": asset.size, "etag": asset.etag},
                        "row_groups_per_window": plans, "planned_bytes": selected["projected_bytes"],
                        "projected_bytes": selected["projected_bytes"],
                        "http_gets": gets, "bytes": received, "ranges": received_ledger}
    return phases, transport_record, behavior, files


def admit(spec: dict, materials: dict, range_client: src.PublicSources,
          offline_clients: dict[str, src.PublicSources]) -> dict:
    """Materialise one animal or return a preserved failure without replacement."""
    from pyarrow import ArrowInvalid
    try:
        offline = offline_clients[spec["cache"]]
        gate = materials["m0_protocol"]["clock_gate"]
        if spec["kind"] == "local_m0":
            files, sidecar_receipts = _offline_files(spec["sidecars"], offline)
            behavior = _read_behavior(files, spec["windows"], gate)
            fs, knots = _knots(files)
            plans, loaded, projection = _local_projection(
                spec["object"], materials["m0_cache"], spec["windows"],
                spec["expected_local_row_groups"])
            phases = []
            for span, plan in zip(spec["windows"], plans, strict=True):
                times, samples, clusters = _clip_checked([loaded[group] for group in plan], span)
                phases.append({"span": span, "row_groups": list(plan), "sorted_rows": len(times),
                               "times": times, "samples": samples, "clusters": clusters})
            transport = {"asset": {"key": "cached whole sorted Parquet", "size": spec["object"]["bytes"],
                                   "etag": spec["object"]["listed_etag"],
                                   "url": spec["object"]["url"]},
                         "row_groups_per_window": plans,
                         "projected_column_bytes": projection["projected_column_bytes"],
                         "row_groups_in_object": projection["row_groups_in_object"],
                         "rows_in_object": projection["rows_in_object"],
                         "http_gets": 0, "bytes": 0, "ranges": []}
        elif spec["kind"] == "range_csh":
            files, sidecar_receipts = _offline_files(spec["sidecars"], offline)
            behavior = _read_behavior(files, spec["windows"], gate)
            fs, knots = _knots(files)
            phases, transport = _remote_csh(spec, materials, range_client)
        elif spec["kind"] == "replay_v3":
            phases, transport, behavior, files = _remote_v3(spec, materials, range_client, offline)
            sidecar_receipts = [dict(row) for row in offline.ledger[-len(SIDECARS):]]
            fs, knots = _knots(files)
        else:
            raise IntakeError(f"Unknown animal source kind: {spec['kind']}")
        for phase in phases:
            phase["ap"] = _phase_ap(phase["times"], phase["samples"], fs, knots, phase["span"], gate)
        return {"ok": True, "subject": spec["subject"], "phases": phases,
                "behavior": behavior, "sidecars": sidecar_receipts,
                "transport": transport, "files": files}
    except (IntakeError, ArrowInvalid, OSError, TimeoutError, URLError) as exc:
        return {"ok": False, "subject": spec["subject"], "issue": str(exc)}


def summarize(spec: dict, admitted: dict) -> dict:
    phases = [{"phase": name, "session_s_half_open": phase["span"],
               "row_groups": phase["row_groups"], "sorted_window_rows": phase["sorted_rows"],
               "ap_clock": phase["ap"], "coverage_pass": True}
              for name, phase in zip(PHASES, admitted["phases"], strict=True)]
    for block, cover in zip(phases, admitted["behavior"]["covers"], strict=True):
        block.update({key: cover[key] for key in ("complete_trials", "wheel_coverage_pass",
                                                   "task_coverage_pass")})
    return {"subject": spec["subject"], "identity": spec["identity"],
            "windows_s_half_open": spec["windows"], "panel_cluster_ids_by_region": spec["panel"],
            "panel_source": spec["panel_source"], "windows_source": spec["windows_source"],
            "phases": phases, "bpod": admitted["behavior"]["bpod"],
            "sidecars": admitted["sidecars"], "transport": admitted["transport"]}
