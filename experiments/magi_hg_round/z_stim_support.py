"""Archive-only support audit for Z-Stim trial, timing and response-kernel claims.

Reads only the frozen Z-map release metadata: HDF5 object names/shapes/dtypes,
link types, file-level attributes and the one-dimensional ``timesteps`` vector.
It never reads fluorescence, ROI labels, behavior arrays or the unadmitted
stimulus-sequence file, and it never downloads anything.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import md5, sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/z_stim_support_v1_protocol.json"
PROTOCOL_SHA256 = "15ead838d8e91f01233e955e288e68a8fd756590f173384663fbe8b26d8cad6e"
RESULT_SCHEMA = "magi_hg.z_stim.support_audit.results.v1"
FISH = tuple(f"fish{i}" for i in range(1, 23))
DIGEST_CHUNK = 8 * 1024**2


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_protocol() -> dict:
    raw = (ROOT / PROTOCOL_PATH).read_bytes()
    require(sha256(raw).hexdigest() == PROTOCOL_SHA256,
            "Z-Stim protocol differs from the frozen pre-audit version")
    return json.loads(raw)


def file_digests(path: Path) -> tuple[str, str]:
    """Stream one file once and return MD5 and SHA-256 without retaining bytes."""
    m, s = md5(), sha256()
    with path.open("rb") as stream:
        while block := stream.read(DIGEST_CHUNK):
            m.update(block)
            s.update(block)
    return m.hexdigest(), s.hexdigest()


def _finite(value: object, label: str) -> float:
    require(isinstance(value, (int, float)) and not isinstance(value, bool),
            f"{label} must be numeric")
    value = float(value)
    require(math.isfinite(value), f"{label} must be finite")
    return value


def _manifest(cache: Path, protocol: dict) -> tuple[dict, list[dict]]:
    pin = protocol["parents"]["archive_manifest"]
    path = cache / pin["cache_path"]
    require(path.is_file(), "Pinned Dataverse discovery manifest is absent")
    require(_sha256(path) == pin["sha256"], "Dataverse discovery manifest differs from the pin")
    doc = json.loads(path.read_text(encoding="utf-8"))
    version = doc["data"]["latestVersion"]
    require(version["versionState"] == "RELEASED", "Archive manifest is not a released version")
    entries = []
    for item in version["files"]:
        data = item["dataFile"]
        entries.append({
            "id": int(data["id"]),
            "name": data["filename"],
            "directory": item.get("directoryLabel", ""),
            "bytes": int(data["filesize"]),
            "md5": data["md5"],
            "restricted": bool(item.get("restricted", False)),
        })
    return doc, entries


def _subject_pins(entries: list[dict]) -> dict[str, dict]:
    pins = {}
    for entry in entries:
        if entry["directory"].startswith("Subjects/fish") and entry["name"] == "data.hdf5":
            fish = entry["directory"].split("/", 1)[1]
            require(fish not in pins, f"Duplicate data.hdf5 manifest entry for {fish}")
            pins[fish] = entry
    require(set(pins) == set(FISH), "Manifest does not contain exactly fish1..fish22 data.hdf5")
    for fish in FISH:
        require(pins[fish]["bytes"] > 0 and len(pins[fish]["md5"]) == 32,
                f"Invalid manifest pin for {fish}")
        require(not pins[fish]["restricted"], f"Restricted subject file in manifest: {fish}")
    return pins


def _named_entries(entries: list[dict], name: str) -> list[dict]:
    return [entry for entry in entries if entry["name"] == name and entry["directory"].startswith("Subjects/fish")]


def _behavior_map(entries: list[dict], name: str) -> dict[str, dict]:
    out = {}
    for entry in _named_entries(entries, name):
        fish = entry["directory"].split("/", 1)[1]
        require(fish not in out, f"Duplicate {name} for {fish}")
        out[fish] = entry
    return out


def _notebook_lines(path: Path) -> list[str]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    lines: list[str] = []
    for cell in doc.get("cells", []):
        source = cell.get("source", [])
        if isinstance(source, str):
            source = [source]
        for chunk in source:
            lines.extend(str(chunk).splitlines() or [""])
    return lines


def _evidence_lines(lines: list[str], needles: tuple[str, ...]) -> list[dict]:
    found = []
    for number, line in enumerate(lines, 1):
        for needle in needles:
            if needle in line:
                found.append({"line": number, "needle": needle, "text": line.strip()[:300]})
                break
    return found


def _inspect_hdf5(path: Path, declared: list[str], tokens: list[str]) -> tuple[dict, np.ndarray]:
    import h5py

    require(path.is_file(), f"Missing local HDF5: {path.name}")
    objects: list[dict] = []
    links: list[dict] = []
    with h5py.File(path, "r") as handle:
        def visit(name: str, obj: object) -> None:
            link = handle.get(name, getlink=True)
            kind = ("group" if isinstance(obj, h5py.Group)
                    else "dataset" if isinstance(obj, h5py.Dataset)
                    else "other")
            record = {"name": name, "kind": kind, "link": type(link).__name__}
            if isinstance(obj, h5py.Dataset):
                record.update({
                    "shape": [int(value) for value in obj.shape],
                    "dtype": str(obj.dtype),
                    "compression": obj.compression,
                    "chunks": None if obj.chunks is None else [int(value) for value in obj.chunks],
                    "virtual": bool(getattr(obj, "is_virtual", False)),
                })
            objects.append(record)
            if not isinstance(link, h5py.HardLink):
                links.append({"name": name, "link": type(link).__name__})

        handle.visititems(visit)
        attrs = {str(key): str(value)[:200] for key, value in handle.attrs.items()}
        require("timesteps" in handle and isinstance(handle["timesteps"], h5py.Dataset),
                "Missing timesteps dataset")
        times_dataset = handle["timesteps"]
        require(times_dataset.ndim == 1 and len(times_dataset) >= 2,
                "timesteps must be a one-dimensional vector")
        require(times_dataset.dtype.kind in "fiu", "timesteps must be numeric")
        times = np.asarray(times_dataset[:], dtype=np.float64)
        require(np.isfinite(times).all(), "timesteps contains non-finite values")
        timeseries_shape = None
        if "timeseries" in handle and isinstance(handle["timeseries"], h5py.Dataset):
            timeseries_shape = [int(value) for value in handle["timeseries"].shape]
            require(timeseries_shape[1] == len(times), "timeseries and timesteps lengths disagree")

    names = [item["name"] for item in objects]
    declared_present = [name for name in declared if name in names]
    missing_declared = [name for name in declared if name not in names]
    undeclared = [name for name in names if name not in declared]
    lowered = " ".join(names + list(attrs)).lower()
    hits = [token for token in tokens if token in lowered]
    inventory = {
        "objects": objects,
        "top_level_names": [item["name"] for item in objects if "/" not in item["name"]],
        "declared_present": declared_present,
        "missing_declared": missing_declared,
        "undeclared": undeclared,
        "attributes": attrs,
        "external_or_soft_links": links,
        "stimulus_like_tokens_hit": hits,
        "timeseries_shape": timeseries_shape,
        "timesteps_length": int(len(times)),
        "readable": True,
    }
    return inventory, times


def timing_metrics(times: np.ndarray, clock: dict) -> dict:
    times = np.asarray(times, dtype=np.float64)
    require(times.ndim == 1 and len(times) >= 2, "Invalid timesteps vector")
    require(np.isfinite(times).all(), "Non-finite timesteps")
    relative = times - times[0]
    steps = np.diff(relative)
    require(np.all(steps > 0), "Timestamps must strictly increase")
    median_step = float(np.median(steps))
    minimum_step = float(steps.min())
    maximum_step = float(steps.max())
    slope = float(np.polyfit(np.arange(len(relative), dtype=np.float64), relative, 1)[0])
    residual = relative - (slope * np.arange(len(relative), dtype=np.float64) + relative[0])
    tolerance = max(abs(median_step), 1.0) * 1e-9

    def bracket(target: float) -> dict:
        before = int(np.searchsorted(relative, target, side="right") - 1)
        require(before >= 0, f"No frame at or before {target} s")
        after = min(before + 1, len(relative) - 1)
        return {
            "target_s": float(target),
            "before_s": float(relative[before]),
            "after_s": float(relative[after]),
            "width_s": float(relative[after] - relative[before]),
            "before_index": before,
            "after_index": after,
            "width_frames": float((relative[after] - relative[before]) / median_step),
        }

    first, last = float(relative[0]), float(relative[-1])
    b600, b780 = bracket(600.0), bracket(780.0)
    grid = np.arange(0, int(clock["nominal_interval_s"][1]), dtype=np.float64)
    indices = np.searchsorted(relative, grid, side="right") - 1
    ages = grid - relative[indices]
    valid = ages <= clock["max_grid_age_s"]
    stop = int(np.flatnonzero(~valid)[0]) if not valid.all() else len(grid)
    grid_max_age = float(ages[:stop].max()) if stop else None
    clock_pass = (
        clock["median_step_bounds_s"][0] <= median_step <= clock["median_step_bounds_s"][1]
        and maximum_step <= clock["max_gap_s"]
    )
    coverage = first <= 600.0 and last >= 780.0
    post_block_s = last - 780.0
    return {
        "frames": int(len(relative)),
        "first_timestamp_s": float(times[0]),
        "relative_first_s": first,
        "relative_last_s": last,
        "duration_s": float(last - first),
        "median_step_s": median_step,
        "minimum_step_s": minimum_step,
        "maximum_step_s": maximum_step,
        "step_range_s": float(maximum_step - minimum_step),
        "uniform_within_1e-9": bool((maximum_step - minimum_step) <= tolerance),
        "drift_slope_s_per_frame": slope,
        "maximum_detrended_residual_s": float(np.max(np.abs(residual))),
        "strictly_increasing": True,
        "clock_pass": bool(clock_pass),
        "nominal_block_covered": bool(coverage),
        "pre_window_s": float(600.0 - first),
        "post_window_s": float(post_block_s),
        "frames_before_600": int(np.count_nonzero(relative < 600.0)),
        "frames_during_600_780": int(np.count_nonzero((relative >= 600.0) & (relative < 780.0))),
        "frames_after_780": int(np.count_nonzero(relative >= 780.0)),
        "bracket_600": b600,
        "bracket_780": b780,
        "causal_grid_frames": int(stop),
        "causal_grid_expected_frames": int(len(grid)),
        "causal_grid_max_age_s": grid_max_age,
        "causal_grid_covers_nominal_interval": bool(stop == len(grid)),
        "unavailable_interval_s": None if stop == len(grid) else [int(stop), 780],
        "frame_level_event_uncertainty_s": median_step,
        "absolute_event_onset_uncertainty_s": None,
        "absolute_alignment_documented": False,
    }


def _fir_design(events: list[int], n: int, taps: int) -> tuple[np.ndarray, np.ndarray]:
    """Return [intercept, lag columns] and per-tap nonzero counts."""
    columns = [np.ones(n, dtype=np.float64)]
    counts = []
    for lag in range(taps):
        column = np.zeros(n, dtype=np.float64)
        nonzero = 0
        for event in events:
            index = int(event) + lag
            if 0 <= index < n:
                column[index] = 1.0
                nonzero += 1
        columns.append(column)
        counts.append(nonzero)
    return np.column_stack(columns), np.asarray(counts, dtype=np.int64)


def _design_metrics(matrix: np.ndarray) -> dict:
    rank = int(np.linalg.matrix_rank(matrix))
    normalized = matrix / np.maximum(np.linalg.norm(matrix, axis=0), 1e-15)
    singular = np.linalg.svd(normalized, compute_uv=False)
    smallest = float(singular[-1])
    condition = float(singular[0] / smallest) if smallest > 1e-12 else None
    return {
        "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "rank": rank,
        "nullity": int(matrix.shape[1] - rank),
        "condition_number_normalized": condition,
        "condition_number_infinite": condition is None,
        "smallest_normalized_singular_value": smallest,
    }


def _kernel_case(taps: int, events: list[int], n: int) -> dict:
    matrix, counts = _fir_design(events, n, taps)
    metrics = _design_metrics(matrix)
    metrics.update({
        "events": [int(event) for event in events],
        "event_count": len(events),
        "per_tap_observations": counts.tolist(),
        "minimum_observations_per_tap": int(counts.min()) if len(counts) else 0,
        "maximum_observations_per_tap": int(counts.max()) if len(counts) else 0,
        "full_rank_with_intercept": bool(metrics["rank"] == taps + 1),
        "observations_per_tap_sufficient": bool(counts.min() >= 10) if len(counts) else False,
    })
    return metrics


def _synthetic_checks(protocol: dict) -> dict:
    cfg = protocol["synthetic_validation"]
    rng = np.random.default_rng(int(cfg["seed"]))
    n = 200
    checks: dict[str, object] = {}

    # One isolated event: full FIR rank is possible, but only one sample per tap.
    one = _kernel_case(10, [100], n)
    checks["one_event"] = {
        **one,
        "pass": bool(one["rank"] == 11 and one["nullity"] == 0
                     and one["minimum_observations_per_tap"] == 1
                     and one["maximum_observations_per_tap"] == 1),
    }

    # Repeated isolated events provide the same rank with real per-tap replication.
    events = [20 + 20 * index for index in range(10)]
    repeated = _kernel_case(10, events, 240)
    checks["ten_events"] = {
        **repeated,
        "pass": bool(repeated["rank"] == 11 and repeated["minimum_observations_per_tap"] == 10),
    }

    # A nominal onset + offset block gives at most two samples per tap, not trials.
    block = _kernel_case(10, [100, 190], 200)
    checks["nominal_block"] = {
        **block,
        "trial_replications": 1,
        "pass": bool(block["rank"] == 11 and block["maximum_observations_per_tap"] <= 2
                     and block["minimum_observations_per_tap"] >= 1),
    }

    # Shared kernel + a free common drift is confounded at zero onset jitter and
    # separated once onset phases differ across fish.
    fish, small_n, taps, onset = 8, 200, 6, 100
    kernel = np.exp(-np.arange(taps) / 2.0)
    kernel /= np.linalg.norm(kernel)
    drift = 0.3 * np.sin(2 * np.pi * np.arange(small_n) / 70.0) + 0.1

    def shared_design(phases: list[float]) -> tuple[np.ndarray, list[str]]:
        columns, labels = [], []
        for time in range(small_n):
            column = np.zeros((fish, small_n))
            column[:, time] = 1.0
            columns.append(column.ravel())
            labels.append("common")
        for index in range(fish):
            column = np.zeros((fish, small_n))
            column[index, :] = 1.0
            columns.append(column.ravel())
            labels.append("baseline")
        for lag in range(taps):
            column = np.zeros((fish, small_n))
            for index, phase in enumerate(phases):
                position = phase + lag
                lower = int(np.floor(position))
                fraction = position - lower
                if 0 <= lower < small_n:
                    column[index, lower] += 1.0 - fraction
                if 0 <= lower + 1 < small_n:
                    column[index, lower + 1] += fraction
            columns.append(column.ravel())
            labels.append("kernel")
        return np.column_stack(columns), labels

    def shared_fit(phases: list[float]) -> dict:
        design, labels = shared_design(phases)
        response = np.zeros((fish, small_n))
        for index, phase in enumerate(phases):
            for lag in range(taps):
                position = phase + lag
                lower = int(np.floor(position))
                fraction = position - lower
                if 0 <= lower < small_n:
                    response[index, lower] += kernel[lag] * (1.0 - fraction)
                if 0 <= lower + 1 < small_n:
                    response[index, lower + 1] += kernel[lag] * fraction
            response[index] += drift + 0.05 * index
        coefficients, *_ = np.linalg.lstsq(design, response.ravel(), rcond=None)
        fitted = coefficients[[i for i, label in enumerate(labels) if label == "kernel"]]
        return {
            "rank": int(np.linalg.matrix_rank(design)),
            "columns": int(design.shape[1]),
            "nullity": int(design.shape[1] - np.linalg.matrix_rank(design)),
            "kernel_error": float(np.linalg.norm(fitted - kernel)),
        }

    zero_jitter = shared_fit([float(onset)] * fish)
    jittered = shared_fit([float(onset) + (index % 3) * 1.0 for index in range(fish)])
    checks["common_drift"] = {
        "zero_jitter": zero_jitter,
        "jittered": jittered,
        "pass": bool(zero_jitter["nullity"] > jittered["nullity"]
                     and zero_jitter["kernel_error"] > 0.1
                     and jittered["kernel_error"] < 1e-9),
    }

    # Fractional event timing on an integer grid biases the fitted kernel.
    design, _ = _fir_design([100], n, 10)
    truth = np.exp(-np.arange(10) / 2.0)
    truth /= np.linalg.norm(truth)
    timing = {}
    for shift in cfg["jitter_frames"]:
        response = np.zeros(n)
        for lag in range(10):
            position = 100.0 + float(shift) + lag
            lower = int(np.floor(position))
            fraction = position - lower
            if 0 <= lower < n:
                response[lower] += truth[lag] * (1.0 - fraction)
            if 0 <= lower + 1 < n:
                response[lower + 1] += truth[lag] * fraction
        coefficients, *_ = np.linalg.lstsq(design, response, rcond=None)
        fitted = coefficients[1:]
        timing[str(shift)] = float(np.linalg.norm(fitted - truth))
    checks["timing_shift"] = {
        "kernel_error_by_frame_shift": timing,
        "pass": bool(timing["0.0"] < 1e-9 and timing["1.0"] > timing["0.0"]),
    }

    # A single-event fit can look informative on smooth null noise. Use a
    # per-draw placebo permutation, not a threshold borrowed from another draw.
    design, _ = _fir_design([100], n, 10)
    placebo_positions = list(range(20, 180, 4))
    placebo_designs = [(position, _fir_design([position], n, 10)[0])
                       for position in placebo_positions]

    def r2(y: np.ndarray, matrix: np.ndarray) -> float:
        coefficients, *_ = np.linalg.lstsq(matrix, y, rcond=None)
        fitted = matrix @ coefficients
        total = float(np.sum((y - y.mean()) ** 2))
        return float(1.0 - np.sum((y - fitted) ** 2) / total)

    p_values, true_r2, placebo_q95 = [], [], []
    for _ in range(int(cfg["placebo_draws"])):
        noise = np.zeros(n)
        innovation = rng.normal(scale=1.0, size=n)
        for index in range(1, n):
            noise[index] = 0.98 * noise[index - 1] + innovation[index]
        observed = r2(noise, design)
        placebo = np.asarray([r2(noise, matrix) for _, matrix in placebo_designs])
        p_values.append(float((1 + np.count_nonzero(placebo >= observed)) / (1 + len(placebo))))
        true_r2.append(observed)
        placebo_q95.append(float(np.quantile(placebo, 1.0 - float(cfg["alpha"]))))
    p_values = np.asarray(p_values)
    false_positive = float(np.mean(p_values <= float(cfg["alpha"])))
    checks["placebo"] = {
        "draws": int(cfg["placebo_draws"]),
        "alpha": float(cfg["alpha"]),
        "placebo_positions": len(placebo_positions),
        "true_event_r2_q50": float(np.quantile(np.asarray(true_r2), 0.5)),
        "true_event_r2_q95": float(np.quantile(np.asarray(true_r2), 0.95)),
        "placebo_r2_q95_median": float(np.median(np.asarray(placebo_q95))),
        "p_value_q50": float(np.quantile(p_values, 0.5)),
        "false_positive_rate": false_positive,
        "pass": bool(0.01 <= false_positive <= 0.12),
    }

    return {"seed": int(cfg["seed"]), "checks": checks,
            "pass": bool(all(value["pass"] for value in checks.values()))}


def _cohort(values: list[float]) -> dict:
    array = np.asarray([value for value in values if value is not None], dtype=np.float64)
    require(len(array) > 0, "Empty cohort summary")
    return {"n": int(len(array)), "minimum": float(array.min()), "median": float(np.median(array)),
            "maximum": float(array.max()), "mean": float(array.mean())}


def _missing_inputs(sequence_entry: dict | None, swim: dict[str, dict],
                    tail: dict[str, dict], cache: Path) -> list[dict]:
    def local_status(entry: dict | None) -> tuple[str, bool]:
        if entry is None:
            return "absent_from_manifest", False
        path = cache / entry["directory"] / entry["name"]
        if path.is_file() and path.stat().st_size == entry["bytes"]:
            return "present_local_size_match_content_not_read", True
        if path.is_file():
            return "present_local_size_mismatch", False
        return "manifest_only_not_local", False

    seq_status, seq_local = local_status(sequence_entry)
    swim_local = sum(local_status(entry)[1] for entry in swim.values())
    tail_local = sum(local_status(entry)[1] for entry in tail.values())
    missing_behavior = [fish for fish in FISH if fish not in swim or fish not in tail]
    return [
        {
            "input": "release-level stimulus sequence",
            "manifest_path": None if sequence_entry is None else f"{sequence_entry['directory']}/{sequence_entry['name']}",
            "file_id": None if sequence_entry is None else sequence_entry["id"],
            "bytes": None if sequence_entry is None else sequence_entry["bytes"],
            "md5": None if sequence_entry is None else sequence_entry["md5"],
            "status": seq_status,
            "local_admitted": seq_local,
            "why_needed": "Documented nominal sequence and transition timing; content and schema are unverified.",
            "minimum_acceptance": "Separate authorization, local read, shape/dtype/transition validation, and a per-fish acquisition-start mapping.",
        },
        {
            "input": "notebook-referenced stimulus sequence",
            "manifest_path": "Data/sequence_15mins_light_darkflash.npy",
            "file_id": None,
            "bytes": None,
            "md5": None,
            "status": "not_in_manifest",
            "local_admitted": False,
            "why_needed": "Figure5 notebook loads this exact path; it must not be assumed equivalent to Files/sequence_stimuli.npy.",
            "minimum_acceptance": "Author-issued file identity or notebook-to-release mapping.",
        },
        {
            "input": "per-fish explicit stimulus event table",
            "manifest_path": None,
            "file_id": None,
            "bytes": None,
            "md5": None,
            "status": "absent_from_release_and_local",
            "local_admitted": False,
            "why_needed": "Typed onsets/offsets are required for trial-level support and per-fish kernels.",
            "minimum_acceptance": "22/22 tables with event time, type, frame index and source.",
        },
        {
            "input": "photodiode/TTL or stimulus-controller log",
            "manifest_path": None,
            "file_id": None,
            "bytes": None,
            "md5": None,
            "status": "absent_from_release_and_local",
            "local_admitted": False,
            "why_needed": "Independent verification of delivery and absolute alignment to the recording clock.",
            "minimum_acceptance": "22/22 traces or logs with <=1 frame onset uncertainty.",
        },
        {
            "input": "per-fish acquisition-start to stimulus-start offset",
            "manifest_path": None,
            "file_id": None,
            "bytes": None,
            "md5": None,
            "status": "absent_from_release_and_local",
            "local_admitted": False,
            "why_needed": "A nominal 600 s schedule is not a per-fish event time.",
            "minimum_acceptance": "Documented offset for each fish, or a frame-aligned marker.",
        },
        {
            "input": "swim_events.npy behavior covariate",
            "manifest_path": "Subjects/fish*/swim_events.npy",
            "file_id": None,
            "bytes": None,
            "md5": None,
            "status": f"{len(swim)}/22 manifest; {swim_local}/22 local; missing {','.join(missing_behavior) or 'none'}",
            "local_admitted": False,
            "why_needed": "Motor/behavior confound sensitivity; it is not a stimulus event.",
            "minimum_acceptance": "19/22 published files admitted locally with a per-fish frame mapping; do not convert to stimulus.",
        },
        {
            "input": "tail_angles.npy behavior covariate",
            "manifest_path": "Subjects/fish*/tail_angles.npy",
            "file_id": None,
            "bytes": None,
            "md5": None,
            "status": f"{len(tail)}/22 manifest; {tail_local}/22 local; missing {','.join(missing_behavior) or 'none'}",
            "local_admitted": False,
            "why_needed": "Independent motor covariate and behavior QC; it is not a stimulus event.",
            "minimum_acceptance": "19/22 published files admitted locally with a per-fish frame mapping.",
        },
        {
            "input": "documented onset jitter or randomized event schedule",
            "manifest_path": None,
            "file_id": None,
            "bytes": None,
            "md5": None,
            "status": "absent_from_release_and_local",
            "local_admitted": False,
            "why_needed": "Separates a shared kernel from a common time-locked drift when pooling fish.",
            "minimum_acceptance": "At least two documented onset phases across fish and >=3 distinct ITIs per fish.",
        },
    ]


def audit(cache: Path, protocol: dict) -> dict:
    started = datetime.now(timezone.utc)
    cache = cache.resolve(strict=True)
    manifest, entries = _manifest(cache, protocol)
    subject_pins = _subject_pins(entries)
    sequence_entries = [entry for entry in entries
                        if entry["directory"] == "Files" and entry["name"] == "sequence_stimuli.npy"]
    require(len(sequence_entries) == 1, "Expected exactly one Files/sequence_stimuli.npy")
    sequence_entry = sequence_entries[0]
    swim, tail = _behavior_map(entries, "swim_events.npy"), _behavior_map(entries, "tail_angles.npy")
    declared = protocol["archive"]["readme_declared_hdf5_keys"]
    tokens = protocol["archive"]["stimulus_like_tokens"]
    clock = protocol["timing_support"]

    def local_entry(entry: dict | None) -> bool:
        if entry is None:
            return False
        path = cache / entry["directory"] / entry["name"]
        return path.is_file() and path.stat().st_size == entry["bytes"]

    admission_files, inventories, timings = {}, {}, {}
    for fish in FISH:
        pin = subject_pins[fish]
        path = cache / pin["directory"] / pin["name"]
        require(path.is_file(), f"Missing local subject file: {fish}")
        local_bytes = int(path.stat().st_size)
        require(local_bytes == pin["bytes"], f"Local size differs from manifest for {fish}")
        local_md5, local_sha256 = file_digests(path)
        require(local_md5 == pin["md5"], f"Local MD5 differs from manifest for {fish}")
        inventory, times = _inspect_hdf5(path, declared, tokens)
        inventories[fish] = inventory
        timings[fish] = timing_metrics(times, clock)
        admission_files[fish] = {
            "manifest_id": pin["id"],
            "manifest_path": f"{pin['directory']}/{pin['name']}",
            "manifest_bytes": pin["bytes"],
            "manifest_md5": pin["md5"],
            "local_bytes": local_bytes,
            "md5": local_md5,
            "sha256": local_sha256,
            "size_match": True,
            "md5_match": True,
            "hdf5_readable": True,
            "external_or_soft_links": inventory["external_or_soft_links"],
        }

    # Cross-check the freshly admitted files against the frozen Z-map receipts
    # without reusing them as the primary admission source.
    zmap_pin = protocol["parents"]["zmap_results"]
    zmap_path = ROOT / zmap_pin["path"]
    require(_sha256(zmap_path) == zmap_pin["sha256"], "Z-map results differ from the parent pin")
    require(_sha256(ROOT / protocol["parents"]["zmap_protocol"]["path"])
            == protocol["parents"]["zmap_protocol"]["sha256"],
            "Z-map protocol differs from the parent pin")
    zmap_archive = json.loads(zmap_path.read_text(encoding="utf-8"))
    zmap_cross = {}
    for fish in FISH:
        relative = f"Subjects/{fish}/data.hdf5"
        receipt = zmap_archive["evidence"]["pinned_inputs"][relative]
        clock_receipt = zmap_archive["evidence"]["fish"][fish]["clock"]
        ours = admission_files[fish]
        zmap_cross[fish] = {
            "receipt_path": relative,
            "sha256_match": receipt["sha256"] == ours["sha256"],
            "md5_match": receipt["md5"] == ours["md5"],
            "frames_match": clock_receipt["source_frames"] == timings[fish]["frames"],
            "duration_match": abs(clock_receipt["duration_s"] - timings[fish]["duration_s"]) <= 1e-9,
            "grid_frames_match": clock_receipt["grid_frames"] == timings[fish]["causal_grid_frames"],
        }
    zmap_cross_all = all(all(value for key, value in row.items() if key != "receipt_path")
                         for row in zmap_cross.values())

    # Documentary evidence only; never read the unadmitted sequence or behavior values.
    readme_path = cache / protocol["parents"]["archive_readme"]["cache_path"]
    require(_sha256(readme_path) == protocol["parents"]["archive_readme"]["sha256"],
            "Archive README differs from the pin")
    readme_text = readme_path.read_text(encoding="utf-8")
    readme_hits = [token for token in ("stimul", "sequence", "dark", "light", "flash")
                   if token in readme_text.lower()]
    fig1_path = cache / protocol["parents"]["figure1_source"]["cache_path"]
    fig5_path = cache / protocol["parents"]["figure5_source"]["cache_path"]
    require(_sha256(fig1_path) == protocol["parents"]["figure1_source"]["sha256"],
            "Figure1 source differs from the pin")
    require(_sha256(fig5_path) == protocol["parents"]["figure5_source"]["sha256"],
            "Figure5 source differs from the pin")
    fig1_lines, fig5_lines = _notebook_lines(fig1_path), _notebook_lines(fig5_path)
    fig5_evidence = _evidence_lines(fig5_lines, (
        "sequence_15mins_light_darkflash.npy",
        "Regressors(sequence[600:]",
        "fps=1",
        "create_regressor('dark'",
        "create_regressor('light'",
    ))
    fig1_evidence = _evidence_lines(fig1_lines, (
        "first 600 time steps",
        "exclude visual stimulation",
    ))

    trial_fish, kernel_by_length = {}, {length: {} for length in protocol["kernel_support"]["kernel_lengths_s"]}
    for fish in FISH:
        timing = timings[fish]
        nominal_blocks = 1 if timing["nominal_block_covered"] else 0
        trial_fish[fish] = {
            "explicit_event_sources": 0,
            "explicit_onsets": 0,
            "explicit_offsets": 0,
            "explicit_event_types": [],
            "itis_s": [],
            "nominal_blocks": nominal_blocks,
            "nominal_transitions": 2 * nominal_blocks,
            "nominal_trial_type": "dark_period" if nominal_blocks else None,
            "explicit_trials": 0,
            "nominal_trials": nominal_blocks,
            "verified_event_time": False,
            "absolute_alignment_documented": False,
            "support_level": "S1" if nominal_blocks else "S0",
            "pre_window_s": timing["pre_window_s"],
            "post_window_s": timing["post_window_s"],
            "swim_events_manifest": fish in swim,
            "tail_angles_manifest": fish in tail,
            "behavior_local_admitted": bool(local_entry(swim.get(fish)) and local_entry(tail.get(fish))),
        }
        for length in protocol["kernel_support"]["kernel_lengths_s"]:
            one = _kernel_case(int(length), [600], 781)
            two = _kernel_case(int(length), [600, 780], 781)
            kernel_by_length[length][fish] = {
                "one_nominal_onset": one,
                "two_nominal_transitions": two,
                "per_fish_supported": bool(
                    one["full_rank_with_intercept"]
                    and one["minimum_observations_per_tap"] >= 10
                    and one["observations_per_tap_sufficient"]
                    and two["full_rank_with_intercept"]
                ),
                "nominal_only": True,
                "causal_interpretation": False,
            }

    # Cohort summaries.
    admission_pass = (len(admission_files) == 22
                      and all(row["size_match"] and row["md5_match"] and row["hdf5_readable"]
                              and not row["external_or_soft_links"] for row in admission_files.values()))
    timing_coverage_pass = all(
        row["clock_pass"] and row["nominal_block_covered"]
        and row["causal_grid_covers_nominal_interval"]
        and row["post_window_s"] >= protocol["timing_support"]["minimum_post_block_s"]
        for row in timings.values()
    )
    explicit_trial_events_pass = all(
        row["explicit_event_sources"] >= 1 and row["explicit_onsets"] >= 10
        and len(row["itis_s"]) >= 3 for row in trial_fish.values()
    )
    timing_verification_pass = all(
        row["verified_event_time"] and row["absolute_alignment_documented"]
        for row in trial_fish.values()
    )
    length10 = kernel_by_length[10]
    kernel_identifiability_pass = all(row["per_fish_supported"] for row in length10.values())

    behavior_local_count = sum(
        fish in swim and fish in tail and local_entry(swim[fish]) and local_entry(tail[fish])
        for fish in FISH
    )
    behavior_covariate_pass = behavior_local_count >= 0.9 * 22
    notebook_name = "sequence_15mins_light_darkflash.npy"
    notebook_present = any(entry["name"] == notebook_name for entry in entries)

    synthetic = _synthetic_checks(protocol)
    descriptive_supported = admission_pass and timing_coverage_pass and all(
        row["nominal_blocks"] == 1 for row in trial_fish.values())
    trial_level_supported = bool(explicit_trial_events_pass and timing_verification_pass
                                 and kernel_identifiability_pass)
    kernel_supported = bool(trial_level_supported and behavior_covariate_pass and synthetic["pass"])

    inventory_cohort = {
        "fish": 22,
        "all_readable": all(row["readable"] for row in inventories.values()),
        "declared_key_set": declared,
        "undeclared_datasets": {fish: row["undeclared"] for fish, row in inventories.items()
                                if row["undeclared"]},
        "fish_with_stimulus_like_token_hits": [fish for fish, row in inventories.items()
                                               if row["stimulus_like_tokens_hit"]],
        "external_or_soft_links": [fish for fish, row in inventories.items()
                                   if row["external_or_soft_links"]],
        "timesteps_lengths": sorted({row["timesteps_length"] for row in inventories.values()}),
        "timeseries_shapes": sorted({tuple(row["timeseries_shape"]) for row in inventories.values()}),
    }

    trials_cohort = {
        "fish": 22,
        "explicit_event_sources": sum(row["explicit_event_sources"] for row in trial_fish.values()),
        "fish_with_explicit_event_source": sum(row["explicit_event_sources"] > 0 for row in trial_fish.values()),
        "explicit_onsets": sum(row["explicit_onsets"] for row in trial_fish.values()),
        "fish_with_ge10_onsets": sum(row["explicit_onsets"] >= 10 for row in trial_fish.values()),
        "fish_with_ge3_itis": sum(len(row["itis_s"]) >= 3 for row in trial_fish.values()),
        "fish_with_verified_event_time": sum(row["verified_event_time"] for row in trial_fish.values()),
        "nominal_blocks": sum(row["nominal_blocks"] for row in trial_fish.values()),
        "nominal_transitions": sum(row["nominal_transitions"] for row in trial_fish.values()),
        "explicit_trials": sum(row["explicit_trials"] for row in trial_fish.values()),
        "nominal_trials": sum(row["nominal_trials"] for row in trial_fish.values()),
        "support_level_counts": {level: sum(row["support_level"] == level for row in trial_fish.values())
                                 for level in ("S0", "S1", "S2", "S3", "S4")},
        "swim_events_manifest": sorted(swim),
        "tail_angles_manifest": sorted(tail),
        "behavior_missing_from_manifest": [fish for fish in FISH if fish not in swim or fish not in tail],
        "behavior_local_admitted": int(behavior_local_count),
    }

    timing_cohort = {
        "fish": 22,
        "clock_pass": sum(row["clock_pass"] for row in timings.values()),
        "nominal_block_covered": sum(row["nominal_block_covered"] for row in timings.values()),
        "causal_grid_covered": sum(row["causal_grid_covers_nominal_interval"] for row in timings.values()),
        "frames": sorted({row["frames"] for row in timings.values()}),
        "duration_s": _cohort([row["duration_s"] for row in timings.values()]),
        "median_step_s": _cohort([row["median_step_s"] for row in timings.values()]),
        "minimum_step_s": _cohort([row["minimum_step_s"] for row in timings.values()]),
        "maximum_step_s": _cohort([row["maximum_step_s"] for row in timings.values()]),
        "post_window_s": _cohort([row["post_window_s"] for row in timings.values()]),
        "maximum_bracket_width_s": max(row["bracket_600"]["width_s"] for row in timings.values()),
        "maximum_bracket_width_frames": max(row["bracket_600"]["width_frames"] for row in timings.values()),
        "maximum_causal_grid_age_s": max(row["causal_grid_max_age_s"] for row in timings.values()
                                         if row["causal_grid_max_age_s"] is not None),
        "absolute_alignment_documented": 0,
    }

    kernel_cohort = {}
    for length, rows in kernel_by_length.items():
        one = [row["one_nominal_onset"] for row in rows.values()]
        two = [row["two_nominal_transitions"] for row in rows.values()]
        kernel_cohort[str(length)] = {
            "fish": 22,
            "one_nominal_onset_full_rank": sum(row["full_rank_with_intercept"] for row in one),
            "two_nominal_transitions_full_rank": sum(row["full_rank_with_intercept"] for row in two),
            "minimum_observations_per_tap": min(row["minimum_observations_per_tap"] for row in one),
            "maximum_observations_per_tap": max(row["maximum_observations_per_tap"] for row in two),
            "per_fish_supported": sum(row["per_fish_supported"] for row in rows.values()),
            "condition_number_normalized_min": min(
                row["condition_number_normalized"] for row in one
                if row["condition_number_normalized"] is not None),
            "condition_number_normalized_max": max(
                row["condition_number_normalized"] for row in one
                if row["condition_number_normalized"] is not None),
        }

    missing = _missing_inputs(sequence_entry, swim, tail, cache)

    gates = {
        "admission_pass": bool(admission_pass),
        "timing_coverage_pass": bool(timing_coverage_pass),
        "explicit_trial_events_pass": bool(explicit_trial_events_pass),
        "timing_verification_pass": bool(timing_verification_pass),
        "kernel_identifiability_pass": bool(kernel_identifiability_pass),
        "behavior_covariate_pass": bool(behavior_covariate_pass),
        "synthetic_pass": bool(synthetic["pass"]),
        "descriptive_nominal_block_contrast_supported": bool(descriptive_supported),
        "trial_level_scoring_supported": bool(trial_level_supported),
        "kernel_scoring_supported": bool(kernel_supported),
        "intervention_claim_supported": False,
        "scored": False,
        "promotion": "none",
    }
    verdict = {
        "support_level": "S1_nominal_block_only",
        "explicit_trial_support": "none",
        "nominal_timing_support": "22/22 recordings cover [600,780) s on a uniform ~1.01 s frame clock",
        "kernel_support": "not supported: one nominal onset per fish, one observation per tap, no trial repetition, no documented onset jitter, no independent event verification",
        "descriptive_use": "A nominal dark-vs-pre block contrast is at most descriptive and confounded; it is not a response kernel and not an intervention claim.",
        "blocker": "The release manifest lists Files/sequence_stimuli.npy and 19/22 behavior pairs, but none are locally admitted; no per-fish event table, photodiode/TTL or acquisition-start offset is present. Current scope forbids downloading or reading unadmitted content.",
    }

    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    return {
        "schema": RESULT_SCHEMA,
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "runner_sha256": _sha256(Path(__file__).resolve()),
        "report_path": protocol["artifacts"]["report"],
        "generated_at_utc": started.isoformat(),
        "elapsed_s": float(elapsed),
        "scored": False,
        "promotion": "none",
        "dataset": {
            "doi": protocol["parents"]["archive_manifest"]["dataset_doi"],
            "version": protocol["parents"]["archive_manifest"]["dataset_version"],
            "release_time_utc": protocol["parents"]["archive_manifest"]["release_time_utc"],
            "manifest_sha256": protocol["parents"]["archive_manifest"]["sha256"],
            "cache_root_token": "$HOME/Library/Caches/magi-hg/zmap-iivgob",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "h5py": version("h5py"),
            "platform": platform.platform(),
        },
        "admission": {
            "manifest_file_count": len(entries),
            "subject_files": admission_files,
            "all_subject_files_match": bool(admission_pass),
            "zmap_receipt_cross_check": {
                "all_match": bool(zmap_cross_all),
                "fish": zmap_cross,
            },
        },
        "documentary_evidence": {
            "readme_sha256": protocol["parents"]["archive_readme"]["sha256"],
            "readme_stimulus_tokens_hit": readme_hits,
            "figure1_sha256": protocol["parents"]["figure1_source"]["sha256"],
            "figure5_sha256": protocol["parents"]["figure5_source"]["sha256"],
            "figure1_evidence": fig1_evidence,
            "figure5_evidence": fig5_evidence,
            "notebook_sequence_path": "Data/sequence_15mins_light_darkflash.npy",
            "release_sequence_path": "Files/sequence_stimuli.npy",
            "notebook_path_present_in_manifest": bool(notebook_present),
            "release_sequence_pin": sequence_entry,
            "nominal_600_boundary": "Figure5 uses sequence[600:] with fps=1; Figure1 calls the first 600 steps spontaneous.",
            "nominal_780_boundary": "Inherited from the parent Z-map protocol dark_flash_test_s=[600,780]; not independently verified in the released notebook.",
        },
        "inventory": {
            "fish": inventories,
            "cohort": inventory_cohort,
        },
        "timing": {
            "fish": timings,
            "cohort": timing_cohort,
        },
        "trial_support": {
            "definitions": protocol["stimulus"],
            "fish": trial_fish,
            "cohort": trials_cohort,
        },
        "kernel_support": {
            "definitions": protocol["kernel_support"],
            "by_length": kernel_cohort,
            "per_fish": {str(length): kernel_by_length[length] for length in kernel_by_length},
            "cohort_identifiability": {
                "nominal_schedule_phases": 1,
                "documented_onset_phase_spread_frames": 0,
                "documented_jitter": False,
                "per_fish_observations_per_tap": 1,
                "cohort_fish": 22,
                "pooled_observations_per_tap_if_shared": 22,
                "common_time_locked_drift_separable": False,
                "shared_kernel_supported": False,
                "reason": "All fish use the same nominal 600 s onset; pooling supplies fish replicates, not independent onset phases, so a common drift is not separated from a shared kernel.",
            },
        },
        "missing_inputs": missing,
        "gates": gates,
        "verdict": verdict,
        "synthetic_validation": synthetic,
        "uncertainty": [
            "The release manifest is evidence of publication, not local admission, content or semantics.",
            "The notebook sequence path Data/sequence_15mins_light_darkflash.npy is absent from the manifest; Files/sequence_stimuli.npy must not be assumed equivalent without validation.",
            "No per-fish photodiode, TTL, event table or acquisition-start offset is available in the admitted files.",
            "The 600-780 s dark period is a nominal study period inherited from the parent protocol; the notebook directly supports the 600 s boundary, not a per-fish 780 s event.",
            "One isolated event can produce full FIR rank because each tap has a distinct sample, but it has one observation per tap and no trial-level replication. Rank is not statistical or causal support.",
            "Identical nominal onsets leave a shared kernel and a common time-locked drift confounded even when the pooled design is full rank.",
            "The 1 Hz volume clock and calcium indicator low-pass dynamics limit kernel resolution; sub-frame taps are not identifiable.",
            "HDF5 token absence proves only that the released HDF5 files have no named stimulus channel; it does not prove the raw acquisition lacked one.",
            "Behavior arrays are 19/22 in the manifest, 0/22 locally admitted, and are confound covariates, not stimulus events.",
            "No score, promotion, intervention or leaderboard claim is made.",
        ],
        "recommended_next_steps": [
            "Authorize a separate, local-only read of Files/sequence_stimuli.npy (id 900370, 18,128 bytes, MD5 40c397df5ccd74ed2a22302c0970bbca) and validate its shape, dtype and transition sequence before using it.",
            "Do not equate the release sequence with the notebook path unless an author-issued mapping is provided.",
            "Request per-fish event tables or photodiode/TTL logs with frame indices; a nominal schedule is not a per-fish event source.",
            "If only nominal block timing is available, restrict analysis to a descriptive dark-vs-pre contrast with explicit common-drift and adaptation caveats.",
            "Before a kernel fit, require >=10 isolated events per fish (>=2L recommended), >=3 distinct ITIs, documented onset jitter, >=L pre/post samples, and a placebo/permutation test.",
            "Admit behavior covariates for >=90% of fish and include them as confound sensitivity, never as stimulus events.",
        ],
    }


def write_result(protocol: dict, payload: dict) -> Path:
    output = ROOT / protocol["artifacts"]["result"]
    encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("audit")
    run.add_argument("--cache", type=Path, required=True)
    sub.add_parser("synthetic")
    args = parser.parse_args()
    protocol = read_protocol()
    if args.command == "synthetic":
        result = _synthetic_checks(protocol)
        print(json.dumps(result, indent=2, allow_nan=False))
        raise SystemExit(0 if result["pass"] else 1)
    payload = audit(args.cache, protocol)
    path = write_result(protocol, payload)
    print(json.dumps({
        "result": str(path.relative_to(ROOT)),
        "support_level": payload["verdict"]["support_level"],
        "trial_level_scoring_supported": payload["gates"]["trial_level_scoring_supported"],
        "kernel_scoring_supported": payload["gates"]["kernel_scoring_supported"],
        "synthetic_pass": payload["gates"]["synthetic_pass"],
    }, indent=2))


if __name__ == "__main__":
    main()
