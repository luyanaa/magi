"""Frozen data manifest and split helpers for MAGI-D Batch 3 (D5.4 / D6-pre).

The module is deliberately the only place that knows how a Batch 3 record is
identified, loaded, cleaned and sliced.  It does not write ``protocol_lock.json``;
the orchestrator calls :func:`build_manifest`, hashes the returned plain-JSON
object and stores it at lock time.  No test prediction or held-out score is
consulted here.

Tracks
------
``standard``
    Toyoshima uses verified stimulus-cycle edges from the frozen salt manifest
    (the same formula as ``h6_late_path_replication_card.load_verified_record``).
    HF and RawRandi use the existing 60 s block edges
    (``offset = nominal_60s + H``, ``n_blocks = (T - offset) // nominal_60s``).
    Split units are stimulus cycles / 60 s blocks.

``compact``
    Every source keeps its native frame grid.  Splits are boundaries on a
    physical ``H = round(5 * rate_hz)`` grid; a fit/cal/test block therefore
    contains native frames between two adjacent H multiples.  Toyoshima and HF
    channels are selected only from the earliest fit window ``[H, 12H)`` so the
    same columns are used at every fold.  Nonfinite samples after the fit window
    are filled causally (last observation carried forward) and reported.

Coordinates
-----------
* ``H_step`` is always physical, ``round(5 * rate_hz)``.  The old Toyoshima
  ``H=29`` constant is *not* transferred to records sampled at other rates.
* ``cycle_frames`` is track-specific: the first stimulus-cycle length for
  standard Toyoshima, the 60 s block length for standard HF/RawRandi, and
  ``H`` for compact.  ``d2_orthogonal_coupled_residual._prepare_record`` reads
  this field for its causal Huber decomposition.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _path in (REPO_ROOT, H6_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import h6_core  # noqa: E402
import h6_c11b_surprise_prior_blind_card as h6_c11b  # noqa: E402
import h6_c15_long_cohort_batch1_card as h6_c15  # noqa: E402
import h6_late_path_replication_card as h6_late  # noqa: E402

DRIVE_ROOT = REPO_ROOT.parent
SALT_ROOT = DRIVE_ROOT / "data_ladder" / "c_elegans_salt"
HF_ROOT = DRIVE_ROOT / "data_ladder" / "c_elegans_hf"
RANDI_ROOT = DRIVE_ROOT / "data_ladder" / "c_elegans_randi"
EXPORTED_ROOT = DRIVE_ROOT / "exported_data"

SCHEMA = "magi_d.batch3_data_manifest.v1"
FOLDS = (0, 1, 2)
SEEDS = (20261206, 20261207, 20261208)
SHORT_FREE_RUN_H = {"standard": 10, "compact": 7}
W46_OFFSETS_H = (4, 5, 6)
W46_MAX_ORIGINS = 8
FULL_TRUTH_SECONDS = 180.0
MIN_CHANNELS = 5
MIN_COMPACT_UNITS = 46

DEV_TOY_IDS = ("2", "4", "5", "6", "7")
DEV_VENKAT_ORIGIN = "Venkatachalam2024"
DEV_RANDI_COHORT = "RawRandi_clean14"

# C15 ``c15_batch1_raw_randi_clean14_none.json`` per_unit keys.  Reading the
# archived selection (rather than re-running the retrospective screen) preserves
# the previous clean14 membership exactly.
FROZEN_RANDI_CLEAN14 = (
    "0", "6", "10", "12", "18", "26", "49", "63", "64",
    "94", "98", "99", "104", "112",
)

# C13/C14 exposed external Toyoshima records (7 awake animals + 8 anesthesia).
# These are the 15 Toyoshima records that support the standard three folds.
EXTERNAL_TOY_LONG = tuple(h6_c11b.BLIND_AWAKE_RECORDS) + tuple(h6_c11b.BLIND_ANESTHESIA_RECORDS)

EXTERNAL_HF_ORIGINS = ("Kato2015", "Nichols2017", "Skora2018", "Yemini2021")
EXTERNAL_HF_COMPACT_COUNTS = {"Kato2015": 12, "Nichols2017": 44, "Skora2018": 12, "Yemini2021": 49}
EXTERNAL_HF_LONG_COUNTS = {"Kato2015": 5, "Nichols2017": 44, "Skora2018": 12, "Yemini2021": 0}
EXTERNAL_HF_OBSERVED_180_COUNTS = {"Kato2015": 5, "Nichols2017": 44, "Skora2018": 12, "Yemini2021": 0}
EXPECTED_EXTERNAL_TOY_LONG = frozenset(EXTERNAL_TOY_LONG)
EXPECTED_EXTERNAL_TOY_OBSERVED_180 = frozenset(("1", "10", "11", "12"))
EXPECTED_KATO_LONG = frozenset(("Kato2015__worm7", "Kato2015__worm8", "Kato2015__worm9", "Kato2015__worm10", "Kato2015__worm11"))

COHORT_BY_ORIGIN = {
    "cleandata_smoothened2": "Toyoshima_external",
    "Venkatachalam2024": "HF_Venkatachalam2024",
    "Kato2015": "HF_Kato2015",
    "Nichols2017": "HF_Nichols2017",
    "Skora2018": "HF_Skora2018",
    "Yemini2021": "HF_Yemini2021",
}

EXPECTED_COUNTS = {
    "records": 177,
    "development": 41,
    "external": 136,
    "external_long": 76,
    "external_compact": 136,
    "standard": 117,
    "compact": 163,
    "observed_180": 106,
    "observed_180_external": 65,
    "development_compact": 27,
    "external_toy_compact": 19,
    "external_toy_long": 15,
    "external_toy_observed_180": 4,
}

_HASH_CACHE: dict[tuple[str, int, int], str] = {}
_MANIFEST_STRUCTURAL_KEYS = (
    "record_key", "sample_id", "cohort", "tier", "cluster_id", "source_group",
    "source_accession", "source_origin", "standard", "compact", "observed_180",
)


class ManifestError(RuntimeError):
    """Base error for manifest, identity or split support failures."""


class ManifestSupportError(ManifestError):
    """Frozen support does not match the design (fail loudly, never drop rows)."""


class ManifestIdentityError(ManifestError):
    """A source file hash/size/identity does not match the frozen manifest."""


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------
def _physical_step(rate_hz: float) -> int:
    """Physical 5 s macro step in frames, rounded exactly as the protocol says."""
    return int(round(5.0 * float(rate_hz)))


def _nominal_block_frames(rate_hz: float) -> int:
    return int(math.floor(60.0 * float(rate_hz) + 0.5))


def _uniform_block_edges(n_frames: int, rate_hz: float) -> tuple[int, int, np.ndarray]:
    """Exact reimplementation of ``h6_c15.build_uniform_block_edges`` support math."""
    step = _physical_step(rate_hz)
    block = _nominal_block_frames(rate_hz)
    offset = int(block) + int(step)
    n_blocks = (int(n_frames) - offset) // int(block)
    if n_blocks < 0:
        n_blocks = 0
    edges = offset + np.arange(0, (n_blocks + 1) * int(block), int(block), dtype=np.int64)
    return step, block, edges


def _compact_edges(n_frames: int, rate_hz: float) -> tuple[int, int, np.ndarray]:
    step = _physical_step(rate_hz)
    n_steps = int(n_frames) // int(step)
    edges = np.arange(0, n_steps + 1, dtype=np.int64) * int(step)
    return step, n_steps, edges


def _toy_cycle_edges(row: Mapping[str, str]) -> tuple[int, np.ndarray]:
    """Verified stimulus-cycle edges, identical to ``h6_late.load_verified_record``."""
    n_frames = int(float(row["frames"]))
    first = float(row["stimulus_first_frame"])
    half_period = float(row["stimulus_period_frames"])
    if not np.isfinite(first) or not np.isfinite(half_period) or half_period <= 0:
        raise ManifestSupportError(f"invalid Toyoshima stimulus geometry: {dict(row)}")
    n_cycles = int(math.floor((float(n_frames) - first) / (2.0 * half_period)))
    if n_cycles < 0:
        raise ManifestSupportError(f"negative Toyoshima cycle count for sample {row.get('sample_id')}")
    edges = np.asarray(
        [math.floor(first + k * 2.0 * half_period) for k in range(n_cycles + 1)],
        dtype=np.int64,
    )
    if edges.size < 2 or edges[0] < 0 or edges[-1] > n_frames:
        raise ManifestSupportError(f"invalid Toyoshima cycle edges for sample {row.get('sample_id')}")
    return n_cycles, edges


def _standard_fold_spec(fold: int, n_units: int) -> dict[str, Any]:
    f = int(fold)
    if f not in FOLDS:
        raise ValueError(f"Unsupported fold: {fold}")
    fit_end = 6 + 2 * f
    cal_end = 8 + 2 * f
    test_end = (10 + 2 * f if f < 2 else int(n_units))
    spec = {
        "track": "standard",
        "fold": f,
        "unit": "stimulus_cycle_or_60s_block",
        "n_units": int(n_units),
        "final": {
            "fit_cycles": [0, int(fit_end)],
            "calibration_cycles": [int(fit_end), int(cal_end)],
            "test_cycles": [int(cal_end), int(test_end)],
        },
    }
    if int(n_units) < int(cal_end):
        raise ManifestSupportError(f"standard fold {f} requires >= {cal_end} units, got {n_units}")
    spec.update({
        "short_free_run_H": SHORT_FREE_RUN_H["standard"],
        "w46_offsets_H": list(W46_OFFSETS_H),
        "w46_max_origins": W46_MAX_ORIGINS,
    })
    return spec


def _compact_fold_spec(fold: int, n_units: int) -> dict[str, Any]:
    f = int(fold)
    if f not in FOLDS:
        raise ValueError(f"Unsupported fold: {fold}")
    fit_end = 12 + 8 * f
    cal_end = 22 + 8 * f
    test_end = 30 + 8 * f
    spec = {
        "track": "compact",
        "fold": f,
        "unit": "physical_H",
        "n_units": int(n_units),
        "final": {
            "fit_cycles": [1, int(fit_end)],
            "calibration_cycles": [int(fit_end), int(cal_end)],
            "test_cycles": [int(cal_end), int(test_end)],
        },
    }
    if int(n_units) < int(test_end):
        raise ManifestSupportError(f"compact fold {f} requires >= {test_end} H units, got {n_units}")
    spec.update({
        "short_free_run_H": SHORT_FREE_RUN_H["compact"],
        "w46_offsets_H": list(W46_OFFSETS_H),
        "w46_max_origins": W46_MAX_ORIGINS,
    })
    return spec


def _unsupported_fold(reason: str) -> dict[str, Any]:
    return {
        "supported": False,
        "reason": str(reason),
        "fit_start": None, "fit_end": None, "cal_start": None, "cal_end": None,
        "test_start": None, "test_end": None, "test_frames": 0,
        "fit_frames": 0, "cal_frames": 0,
        "w46_origins": 0, "w46_first_origin": None,
        "short_free_run_supported": False, "short_free_run_frames": 0,
        "observed_180_required_frames": None,
        "observed_180_eligible": False, "observed_180_free_run_supported": False,
    }


def _fold_support(edges: Sequence[int], spec: Mapping[str, Any], step_frames: int, rate_hz: float) -> dict[str, Any]:
    """Support of one final split, including the Batch 3 free-run/W46 checks."""
    final = spec["final"]
    idx = (
        int(final["fit_cycles"][0]), int(final["fit_cycles"][1]),
        int(final["calibration_cycles"][0]), int(final["calibration_cycles"][1]),
        int(final["test_cycles"][0]), int(final["test_cycles"][1]),
    )
    edge_array = np.asarray(edges, dtype=np.int64)
    if max(idx) > edge_array.size - 1:
        return _unsupported_fold("edge index outside source support")
    fit_start, fit_end, cal_start, cal_end, test_start, test_end = (int(edge_array[i]) for i in idx)
    test_frames = int(test_end - test_start)
    short_h = int(spec["short_free_run_H"])
    first_origin = int(max(test_start, step_frames))
    w46_candidates = np.arange(first_origin, int(test_end) - 6 * int(step_frames), int(step_frames), dtype=np.int64)
    short_ok = bool(first_origin + short_h * int(step_frames) < int(test_end))
    observed_required = int(math.ceil(FULL_TRUTH_SECONDS * float(rate_hz))) + 1
    observed_eligible = bool(test_frames >= observed_required)
    long_ok = bool(first_origin + int(math.ceil(FULL_TRUTH_SECONDS * float(rate_hz))) < int(test_end))
    return {
        "supported": bool(w46_candidates.size >= 2 and short_ok and fit_end > fit_start and cal_end > cal_start and test_end > test_start),
        "reason": None,
        "fit_start": fit_start, "fit_end": fit_end,
        "cal_start": cal_start, "cal_end": cal_end,
        "test_start": test_start, "test_end": test_end,
        "test_frames": test_frames,
        "fit_frames": int(fit_end - fit_start),
        "cal_frames": int(cal_end - cal_start),
        "w46_origins": int(w46_candidates.size),
        "w46_first_origin": int(first_origin),
        "short_free_run_supported": short_ok,
        "short_free_run_frames": int(short_h * int(step_frames)),
        "observed_180_required_frames": observed_required,
        "observed_180_eligible": observed_eligible,
        "observed_180_free_run_supported": long_ok,
    }


def _edges_sha256(edges: Sequence[int]) -> str:
    payload = {"edges": [int(v) for v in np.asarray(edges, dtype=np.int64).tolist()]}
    return h6_core.canonical_sha256(payload)


def _rel_source_id(path: Path) -> str:
    try:
        return path.resolve().relative_to(DRIVE_ROOT.resolve()).as_posix()
    except ValueError:
        raise ManifestError(f"source file is outside the frozen drive root: {path}") from None


def _source_path(source_id: str) -> Path:
    return (DRIVE_ROOT / source_id).resolve()


def _sha256_cached(path: Path) -> str:
    stat = path.stat()
    key = (str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))
    cached = _HASH_CACHE.get(key)
    if cached is None:
        cached = h6_core.sha256_file(path)
        _HASH_CACHE[key] = cached
    return cached


def _source_file(path: Path, kind: str, *, include_hashes: bool) -> dict[str, Any]:
    if not path.is_file():
        raise ManifestSupportError(f"missing source file: {path}")
    out: dict[str, Any] = {
        "kind": str(kind),
        "source_id": _rel_source_id(path),
        "bytes": int(path.stat().st_size),
    }
    if include_hashes:
        out["sha256"] = _sha256_cached(path)
    return out


def _source_identity(sample_id: str, source_group: str, source_files: Sequence[Mapping[str, Any]]) -> str | None:
    if any("sha256" not in item for item in source_files):
        return None
    payload = {
        "sample_id": str(sample_id),
        "source_group": str(source_group),
        "source_files": [
            [str(item["kind"]), str(item["source_id"]), str(item["sha256"])]
            for item in sorted(source_files, key=lambda item: (str(item["kind"]), str(item["source_id"])))
        ],
    }
    return h6_core.canonical_sha256(payload)


def _source_tables(include_hashes: bool) -> list[dict[str, Any]]:
    paths = (
        ("salt_manifest", SALT_ROOT / "manifest.csv"),
        ("hf_manifest", HF_ROOT / "manifest.csv"),
        ("randi_manifest", RANDI_ROOT / "manifest.csv"),
        ("b1_model_protocol", REPO_ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json"),
        ("c15_clean14_archive", H6_DIR / "c15_batch1_raw_randi_clean14_none.json"),
    )
    return [_source_file(path, kind, include_hashes=include_hashes) for kind, path in paths]


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_ready(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# ---------------------------------------------------------------------------
# Cached source tables
# ---------------------------------------------------------------------------
def _read_csv_table(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise ManifestSupportError(f"missing source manifest: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {str(row["sample_id"]): dict(row) for row in rows}


def _salt_manifest() -> dict[str, dict[str, str]]:
    return _read_csv_table(SALT_ROOT / "manifest.csv")


def _hf_manifest() -> dict[str, dict[str, str]]:
    return _read_csv_table(HF_ROOT / "manifest.csv")


def _randi_manifest() -> dict[str, dict[str, str]]:
    return _read_csv_table(RANDI_ROOT / "manifest.csv")


def _b1_protocol() -> dict[str, Any]:
    return h6_core.strict_json_load(
        REPO_ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json"
    )


def _clean14_ids() -> tuple[str, ...]:
    """Read the archived C15 clean14 membership, with an explicit frozen fallback."""
    result_path = H6_DIR / "c15_batch1_raw_randi_clean14_none.json"
    ids: tuple[str, ...] | None = None
    if result_path.is_file():
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            per_unit = payload.get("summary", {}).get("per_unit", {})
            if per_unit:
                ids = tuple(sorted((str(k) for k in per_unit), key=int))
        except (OSError, ValueError, TypeError):
            ids = None
    if ids is None:
        ids = FROZEN_RANDI_CLEAN14
    if tuple(sorted(ids, key=int)) != tuple(sorted(FROZEN_RANDI_CLEAN14, key=int)):
        raise ManifestSupportError(
            f"archived RawRandi clean14 membership changed: archived={ids} frozen={FROZEN_RANDI_CLEAN14}"
        )
    return ids


def _validate_toy_edges(sample_id: str, edges: np.ndarray, b1_protocol: Mapping[str, Any]) -> None:
    records = b1_protocol.get("records", {})
    if str(sample_id) not in records:
        return
    expected = np.asarray(records[str(sample_id)]["cycle_edges_frame"], dtype=np.int64)
    if not np.array_equal(np.asarray(edges, dtype=np.int64), expected):
        raise ManifestSupportError(
            f"Toyoshima record {sample_id} stimulus-cycle edges do not match the frozen B1 protocol"
        )


def _hf_container(origin: str, source_series: str, sample_id: str) -> str:
    """Stable source-container ID shared by records from the same HF file/container."""
    series = str(source_series).strip()
    if series:
        return f"hf_activity::{series}"
    return f"hf_activity::{origin}::{sample_id}"


# ---------------------------------------------------------------------------
# Channel selection / causal cleaning
# ---------------------------------------------------------------------------
def _compact_keep_mask(arr_ct: np.ndarray, step: int, mask_ct: np.ndarray | None = None) -> np.ndarray:
    """Earliest fit-only finite/nonconstant columns on the ``[H, 12H)`` window."""
    start = int(step)
    stop = 12 * int(step)
    if arr_ct.shape[1] < stop:
        raise ManifestSupportError(f"record has {arr_ct.shape[1]} frames, compact fit window needs {stop}")
    window = np.asarray(arr_ct[:, start:stop], dtype=np.float64)
    finite = np.isfinite(window).all(axis=1)
    sd = np.std(window, axis=1)
    keep = finite & (sd > 1e-6)
    if mask_ct is not None:
        if mask_ct.shape != arr_ct.shape:
            raise ManifestSupportError("calcium mask shape does not match calcium array")
        keep &= np.asarray(mask_ct[:, start:stop], dtype=bool).all(axis=1)
    return np.asarray(keep, dtype=bool)


def _standard_hf_keep_mask(arr_ct: np.ndarray, screen_end: int, mask_ct: np.ndarray | None = None) -> np.ndarray:
    """C15-compatible first-six-block finite/nonconstant channel screen."""
    prefix = np.asarray(arr_ct[:, : int(screen_end)], dtype=np.float64).T  # (frames, channels)
    finite = np.isfinite(prefix).all(axis=0)
    sd = np.std(prefix, axis=0)
    keep = finite & (sd > 1e-6)
    if mask_ct is not None:
        if mask_ct.shape != arr_ct.shape:
            raise ManifestSupportError("calcium mask shape does not match calcium array")
        keep &= np.asarray(mask_ct[:, : int(screen_end)], dtype=bool).all(axis=0)
    return np.asarray(keep, dtype=bool)


def _causal_compact_matrix(y: np.ndarray, keep: np.ndarray, step: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Select compact columns, then LOCF-fill nonfinite samples strictly causally."""
    if int(np.count_nonzero(keep)) < MIN_CHANNELS:
        raise ManifestSupportError(f"only {int(np.count_nonzero(keep))} compact channels survive the fit-only screen")
    sub = np.asarray(y[:, keep], dtype=np.float64).copy()
    frames, channels = sub.shape
    finite = np.isfinite(sub)
    nonfinite_total = int(frames * channels - np.count_nonzero(finite))
    post = finite[int(step):]
    nonfinite_post = int(post.size - np.count_nonzero(post))
    locf_filled = 0
    fallback_zero = 0
    if nonfinite_total:
        idx = np.arange(frames, dtype=np.int64)
        for channel in range(channels):
            col = sub[:, channel]
            valid = finite[:, channel]
            if valid.all():
                continue
            locf_filled += int(np.count_nonzero(~valid))
            last = np.where(valid, idx, 0)
            np.maximum.accumulate(last, out=last)
            col[:] = col[last]
            if not np.isfinite(col[0]):
                col[0] = 0.0
                fallback_zero += 1
    report = {
        "channels_selected": int(channels),
        "frames": int(frames),
        "step_frames": int(step),
        "fit_window_frames": [int(step), int(12 * step)],
        "nonfinite_total_selected": int(nonfinite_total),
        "nonfinite_post_fit_selected": int(nonfinite_post),
        "locf_filled": int(locf_filled),
        "fallback_zero_channels": int(fallback_zero),
        "all_finite_after_fill": bool(np.isfinite(sub).all()),
    }
    return sub, report


def _post_fit_nonfinite(arr_ct: np.ndarray, keep: np.ndarray, step: int) -> int:
    if not np.any(keep):
        return 0
    post = np.asarray(arr_ct[keep, int(step):], dtype=np.float64)
    return int(post.size - np.count_nonzero(np.isfinite(post)))


# ---------------------------------------------------------------------------
# Manifest row builders
# ---------------------------------------------------------------------------
def _toy_row(
    sample_id: str,
    *,
    development: bool,
    salt_rows: Mapping[str, Mapping[str, str]],
    b1_protocol: Mapping[str, Any],
    include_hashes: bool,
) -> dict[str, Any]:
    sid = str(sample_id)
    if sid not in salt_rows:
        raise ManifestSupportError(f"Toyoshima sample {sid} missing from salt manifest")
    source_row = salt_rows[sid]
    n_frames = int(float(source_row["frames"]))
    rate_hz = float(source_row["rate_hz"])
    step = _physical_step(rate_hz)
    n_cycles, standard_edges = _toy_cycle_edges(source_row)
    _validate_toy_edges(sid, standard_edges, b1_protocol)
    compact_step, compact_units, compact_edges = _compact_edges(n_frames, rate_hz)

    standard_folds = {
        str(fold): (
            _fold_support(standard_edges, _standard_fold_spec(fold, n_cycles), step, rate_hz)
            if n_cycles >= 8 + 2 * fold
            else _unsupported_fold("too few stimulus cycles for this fold")
        )
        for fold in FOLDS
    }
    compact_folds = {
        str(fold): (
            _fold_support(compact_edges, _compact_fold_spec(fold, compact_units), step, rate_hz)
            if compact_units >= 30 + 8 * fold
            else _unsupported_fold("too few H units for this fold")
        )
        for fold in FOLDS
    }
    standard_supported = bool(n_cycles > 12 and all(v["supported"] for v in standard_folds.values()))
    compact_supported = bool(compact_units >= MIN_COMPACT_UNITS and all(v["supported"] for v in compact_folds.values()))
    if development and not standard_supported:
        raise ManifestSupportError(f"development Toyoshima record {sid} fails standard support")
    if standard_supported != (not development and sid in EXPECTED_EXTERNAL_TOY_LONG) and not development:
        # The 15 exposed C13/C14 records are the frozen external standard set.
        raise ManifestSupportError(f"unexpected external Toyoshima standard support for {sid}: {standard_supported}")
    if not compact_supported:
        raise ManifestSupportError(f"Toyoshima record {sid} fails compact support ({compact_units} H units)")

    calcium_path = SALT_ROOT / "calcium" / f"{sid}.npy"
    stimulus_path = SALT_ROOT / "stimulus" / f"{sid}.npy"
    arr_ct = np.load(calcium_path, mmap_mode="r", allow_pickle=False)
    if arr_ct.ndim != 2 or arr_ct.shape[1] != n_frames:
        raise ManifestSupportError(f"Toyoshima calcium shape mismatch for {sid}: {arr_ct.shape} vs T={n_frames}")
    raw_channels = int(arr_ct.shape[0])
    compact_keep = _compact_keep_mask(arr_ct, compact_step)
    compact_channels = int(np.count_nonzero(compact_keep))
    if compact_channels < MIN_CHANNELS:
        raise ManifestSupportError(f"Toyoshima record {sid} has only {compact_channels} compact channels")
    compact_post_nonfinite = _post_fit_nonfinite(arr_ct, compact_keep, compact_step)

    animal = str(source_row.get("animal", "")).strip()
    cluster_id = f"toyoshima_salt::animal::{animal}" if animal else f"toyoshima_salt::record::{sid}"
    source_files = [
        _source_file(calcium_path, "calcium", include_hashes=include_hashes),
        _source_file(stimulus_path, "stimulus", include_hashes=include_hashes),
    ]
    source_group = "toyoshima_salt::cleandata_smoothened2"
    row = {
        "record_key": f"toyoshima_salt::{sid}",
        "sample_id": sid,
        "cohort": "Toyoshima_Benchmark5" if development else "Toyoshima_external",
        "tier": "development" if development else "external",
        "cluster_id": cluster_id,
        "source_group": source_group,
        "source_accession": "toyoshima_salt",
        "source_origin": "cleandata_smoothened2",
        "source_dataset": "toyoshima",
        "source_files": source_files,
        "source_sha256": _source_identity(sid, source_group, source_files),
        "source_metadata": {
            "sample_name": str(source_row.get("sample_name", "")),
            "animal_id": animal,
            "anesthesia": int(source_row.get("anesthesia", "0") or 0),
            "condition": str(source_row.get("condition", "")),
            "rate_hz": rate_hz,
            "frames": n_frames,
            "raw_channels": raw_channels,
            "duration_s": float(source_row.get("duration_s", n_frames / rate_hz)) if source_row.get("duration_s") else float(n_frames / rate_hz),
            "stimulus_first_frame": float(source_row["stimulus_first_frame"]),
            "stimulus_period_frames": float(source_row["stimulus_period_frames"]),
        },
        "standard": bool(standard_supported),
        "compact": bool(compact_supported),
        "observed_180": bool(standard_supported and standard_folds["2"]["observed_180_eligible"]),
        "H_step": int(step),
        "cycle_frames_standard": int(standard_edges[1] - standard_edges[0]),
        "cycle_frames_compact": int(standard_edges[1] - standard_edges[0]),
        "standard_n_units": int(n_cycles),
        "compact_n_units": int(compact_units),
        "standard_edges_sha256": _edges_sha256(standard_edges),
        "compact_edges_sha256": _edges_sha256(compact_edges),
        "standard_channels": int(raw_channels),
        "compact_channels": int(compact_channels),
        "compact_post_fit_nonfinite": int(compact_post_nonfinite),
        "support": {
            "standard": {
                "supported": bool(standard_supported),
                "n_units": int(n_cycles),
                "H_step": int(step),
                "cycle_frames": int(standard_edges[1] - standard_edges[0]),
                "edge_start": int(standard_edges[0]),
                "edge_end": int(standard_edges[-1]),
                "folds": standard_folds,
            },
            "compact": {
                "supported": bool(compact_supported),
                "n_units": int(compact_units),
                "H_step": int(compact_step),
                "split_step_frames": int(compact_step),
                "cycle_frames": int(standard_edges[1] - standard_edges[0]),
                "edge_start": int(compact_edges[0]),
                "edge_end": int(compact_edges[-1]),
                "folds": compact_folds,
            },
        },
        "caveats": [
            "verified_stimulus_cycle_edges",
            "toyoshima_upstream_smoothing_causality_unknown",
            "animal_level_cluster",
        ],
        "independent": not development,
        "independent_basis": "development_cohort" if development else "outside_D1_D5_selection",
        "zero_shot": False,
    }
    return _json_ready(row)


def _hf_row(
    sample_id: str,
    *,
    development: bool,
    hf_rows: Mapping[str, Mapping[str, str]],
    include_hashes: bool,
) -> dict[str, Any]:
    sid = str(sample_id)
    if sid not in hf_rows:
        raise ManifestSupportError(f"HF sample {sid} missing from HF manifest")
    source_row = hf_rows[sid]
    origin = str(source_row["origin"])
    rate_hz = float(source_row["rate_hz"])
    calcium_path = HF_ROOT / "calcium" / f"{sid}.npy"
    if not calcium_path.is_file():
        raise ManifestSupportError(f"missing HF calcium file {calcium_path}")
    arr_ct = np.load(calcium_path, mmap_mode="r", allow_pickle=False)
    if arr_ct.ndim != 2:
        raise ManifestSupportError(f"HF calcium must be 2D for {sid}: {arr_ct.shape}")
    raw_channels, n_frames = int(arr_ct.shape[0]), int(arr_ct.shape[1])
    step = _physical_step(rate_hz)
    _, block_frames, standard_edges = _uniform_block_edges(n_frames, rate_hz)
    standard_units = int(standard_edges.size - 1)
    _, compact_units, compact_edges = _compact_edges(n_frames, rate_hz)

    mask_path = HF_ROOT / "calcium_mask" / f"{sid}.npy"
    mask_ct = np.load(mask_path, allow_pickle=False) if mask_path.is_file() else None
    if mask_ct is not None and mask_ct.shape != arr_ct.shape:
        raise ManifestSupportError(f"HF calcium mask shape mismatch for {sid}")

    standard_folds: dict[str, Any] = {
        str(fold): (
            _fold_support(standard_edges, _standard_fold_spec(fold, standard_units), step, rate_hz)
            if standard_units >= 8 + 2 * fold
            else _unsupported_fold("too few 60s blocks for this fold")
        )
        for fold in FOLDS
    }
    standard_supported = bool(standard_units > 12 and standard_folds and all(v["supported"] for v in standard_folds.values()))
    compact_folds = {
        str(fold): (
            _fold_support(compact_edges, _compact_fold_spec(fold, compact_units), step, rate_hz)
            if compact_units >= 30 + 8 * fold
            else _unsupported_fold("too few H units for this fold")
        )
        for fold in FOLDS
    }
    compact_supported = bool(compact_units >= MIN_COMPACT_UNITS and all(v["supported"] for v in compact_folds.values()))
    if not compact_supported:
        raise ManifestSupportError(f"HF record {sid} fails compact support ({compact_units} H units)")

    standard_channels: int | None = None
    standard_nonfinite_kept = 0
    standard_keep: np.ndarray | None = None
    if standard_supported:
        screen_end = int(standard_edges[6])
        standard_keep = _standard_hf_keep_mask(arr_ct, screen_end, mask_ct)
        standard_channels = int(np.count_nonzero(standard_keep))
        if standard_channels < MIN_CHANNELS:
            raise ManifestSupportError(f"HF record {sid} has only {standard_channels} standard channels")
        kept = np.asarray(arr_ct[standard_keep, :], dtype=np.float64)
        standard_nonfinite_kept = int(kept.size - np.count_nonzero(np.isfinite(kept)))
        if standard_nonfinite_kept:
            raise ManifestSupportError(
                f"HF record {sid} has {standard_nonfinite_kept} nonfinite values in kept standard channels"
            )

    compact_keep = _compact_keep_mask(arr_ct, step, mask_ct)
    compact_channels = int(np.count_nonzero(compact_keep))
    if compact_channels < MIN_CHANNELS:
        raise ManifestSupportError(f"HF record {sid} has only {compact_channels} compact channels")
    compact_post_nonfinite = _post_fit_nonfinite(arr_ct, compact_keep, step)

    cohort = COHORT_BY_ORIGIN.get(origin)
    if cohort is None:
        raise ManifestSupportError(f"unexpected HF origin {origin} for sample {sid}")
    source_group = _hf_container(origin, str(source_row.get("source_series", "")), sid)
    cluster_id = f"hf_activity::{sid}"
    source_files = [_source_file(calcium_path, "calcium", include_hashes=include_hashes)]
    if mask_path.is_file():
        source_files.append(_source_file(mask_path, "mask", include_hashes=include_hashes))
    standard_fold2 = standard_folds.get("2", {})
    row = {
        "record_key": f"hf_activity::{sid}",
        "sample_id": sid,
        "cohort": cohort,
        "tier": "development" if development else "external",
        "cluster_id": cluster_id,
        "source_group": source_group,
        "source_accession": "c_elegans_hf",
        "source_origin": origin,
        "source_dataset": "huggingface",
        "source_files": source_files,
        "source_sha256": _source_identity(sid, source_group, source_files),
        "source_metadata": {
            "subject": str(source_row.get("subject", "")),
            "origin": origin,
            "condition": str(source_row.get("condition", "")),
            "source_series": str(source_row.get("source_series", "")),
            "labeled_only": str(source_row.get("labeled_only", "")),
            "rate_hz": rate_hz,
            "frames": n_frames,
            "raw_channels": raw_channels,
            "duration_s": float(n_frames / rate_hz),
        },
        "standard": bool(standard_supported),
        "compact": bool(compact_supported),
        "observed_180": bool(standard_supported and bool(standard_fold2.get("observed_180_eligible", False))),
        "H_step": int(step),
        "cycle_frames_standard": int(block_frames),
        "cycle_frames_compact": int(block_frames),
        "standard_n_units": int(standard_units),
        "compact_n_units": int(compact_units),
        "standard_edges_sha256": _edges_sha256(standard_edges) if standard_supported else None,
        "compact_edges_sha256": _edges_sha256(compact_edges),
        "standard_channels": standard_channels,
        "compact_channels": int(compact_channels),
        "standard_nonfinite_kept": int(standard_nonfinite_kept),
        "compact_post_fit_nonfinite": int(compact_post_nonfinite),
        "support": {
            "standard": {
                "supported": bool(standard_supported),
                "n_units": int(standard_units),
                "H_step": int(step),
                "cycle_frames": int(block_frames),
                "edge_start": int(standard_edges[0]),
                "edge_end": int(standard_edges[-1]),
                "folds": standard_folds,
            },
            "compact": {
                "supported": bool(compact_supported),
                "n_units": int(compact_units),
                "H_step": int(step),
                "split_step_frames": int(step),
                "cycle_frames": int(block_frames),
                "edge_start": int(compact_edges[0]),
                "edge_end": int(compact_edges[-1]),
                "folds": compact_folds,
            },
        },
        "caveats": [
            "upstream_huggingface_global_zscore_and_0.333s_resampling",
            "source_file_container_cluster_for_sensitivity",
            "record_level_statistical_unit",
        ],
        "independent": not development,
        "independent_basis": "development_cohort" if development else "outside_D1_D5_selection",
        "zero_shot": False,
    }
    return _json_ready(row)


def _randi_row(
    sample_id: str,
    *,
    randi_rows: Mapping[str, Mapping[str, str]],
    include_hashes: bool,
) -> dict[str, Any]:
    sid = str(sample_id)
    if sid not in randi_rows:
        raise ManifestSupportError(f"RawRandi sample {sid} missing from manifest")
    source_row = randi_rows[sid]
    n_frames = int(source_row["frame_count"])
    rate_hz = float(source_row["rate_hz"])
    duration_s = float(n_frames) / float(rate_hz)
    if duration_s < 1800.0:
        raise ManifestSupportError(f"RawRandi clean14 record {sid} is only {duration_s:.1f}s")
    step, block_frames, edges = _uniform_block_edges(n_frames, rate_hz)
    n_units = int(edges.size - 1)
    if n_units <= 12:
        raise ManifestSupportError(f"RawRandi clean14 record {sid} has only {n_units} 60s blocks")
    standard_folds = {
        str(fold): _fold_support(edges, _standard_fold_spec(fold, n_units), step, rate_hz)
        for fold in FOLDS
    }
    if not all(v["supported"] for v in standard_folds.values()):
        raise ManifestSupportError(f"RawRandi clean14 record {sid} fails one or more standard folds")
    observed_180 = bool(standard_folds["2"]["observed_180_eligible"])

    gcamp = EXPORTED_ROOT / f"{sid}_gcamp.txt"
    stim_targets = EXPORTED_ROOT / f"{sid}_stim_neurons.txt"
    stim_starts = EXPORTED_ROOT / f"{sid}_stim_volume_i.txt"
    if not gcamp.is_file():
        raise ManifestSupportError(f"missing exported RawRandi gcamp file {gcamp}")
    source_files = [_source_file(gcamp, "gcamp", include_hashes=include_hashes)]
    if stim_targets.is_file():
        source_files.append(_source_file(stim_targets, "stimulus_targets", include_hashes=include_hashes))
    if stim_starts.is_file():
        source_files.append(_source_file(stim_starts, "stimulus_starts", include_hashes=include_hashes))
    source_group = "randi_pumpprobe"
    row = {
        "record_key": f"randi_pumpprobe::{sid}",
        "sample_id": sid,
        "cohort": DEV_RANDI_COHORT,
        "tier": "development",
        "cluster_id": f"randi_pumpprobe::record::{sid}",
        "source_group": source_group,
        "source_accession": "c_elegans_randi",
        "source_origin": "Randi et al. (2023) PumpProbe",
        "source_dataset": "randi",
        "source_files": source_files,
        "source_sha256": _source_identity(sid, source_group, source_files),
        "source_metadata": {
            "subject": str(source_row.get("subject", "")),
            "source_recording_id": str(source_row.get("source_recording_id", sid)),
            "original_source_path": str(source_row.get("source_path", "")),
            "rate_hz": rate_hz,
            "frames": n_frames,
            "raw_channels": int(source_row["channel_count"]),
            "duration_s": duration_s,
            "opto_mode": "none",
            "selection": "archived_c15_clean14_retrospective",
        },
        "standard": True,
        "compact": False,
        "observed_180": observed_180,
        "H_step": int(step),
        "cycle_frames_standard": int(block_frames),
        "cycle_frames_compact": None,
        "standard_n_units": int(n_units),
        "compact_n_units": 0,
        "standard_edges_sha256": _edges_sha256(edges),
        "compact_edges_sha256": None,
        "standard_channels": None,
        "compact_channels": None,
        "standard_nonfinite_kept": None,
        "compact_post_fit_nonfinite": None,
        "support": {
            "standard": {
                "supported": True,
                "n_units": int(n_units),
                "H_step": int(step),
                "cycle_frames": int(block_frames),
                "edge_start": int(edges[0]),
                "edge_end": int(edges[-1]),
                "folds": standard_folds,
            },
            "compact": {
                "supported": False,
                "n_units": 0,
                "H_step": None,
                "cycle_frames": None,
                "edge_start": None,
                "edge_end": None,
                "folds": {},
            },
        },
        "caveats": [
            "raw_exported_gcamp_text",
            "retrospective_clean14_membership",
            "development_only_no_compact_track",
            "record_level_cluster",
        ],
        "independent": False,
        "independent_basis": "development_cohort",
        "zero_shot": False,
    }
    return _json_ready(row)


# ---------------------------------------------------------------------------
# Groups / census / expected support
# ---------------------------------------------------------------------------
def _sorted_keys(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    return sorted(str(row["record_key"]) for row in rows)


def _build_groups(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    dev = [r for r in rows if r["tier"] == "development"]
    ext = [r for r in rows if r["tier"] == "external"]
    return {
        "development": _sorted_keys(dev),
        "development_standard": _sorted_keys([r for r in dev if r["standard"]]),
        "development_compact": _sorted_keys([r for r in dev if r["compact"]]),
        "external": _sorted_keys(ext),
        "external_long": _sorted_keys([r for r in ext if r["standard"]]),
        "external_compact": _sorted_keys([r for r in ext if r["compact"]]),
        "standard": _sorted_keys([r for r in rows if r["standard"]]),
        "compact": _sorted_keys([r for r in rows if r["compact"]]),
        "observed_180": _sorted_keys([r for r in rows if r["observed_180"]]),
        "observed_180_external": _sorted_keys([r for r in ext if r["observed_180"]]),
    }


def _counts_by_cohort(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows:
        cohort = str(row["cohort"])
        out[cohort] = out.get(cohort, 0) + 1
    return dict(sorted(out.items()))


def _support_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    dev = [r for r in rows if r["tier"] == "development"]
    ext = [r for r in rows if r["tier"] == "external"]
    standard = [r for r in rows if r["standard"]]
    compact = [r for r in rows if r["compact"]]
    observed = [r for r in rows if r["observed_180"]]
    return {
        "records": len(rows),
        "tier": {"development": len(dev), "external": len(ext)},
        "cohort": _counts_by_cohort(rows),
        "standard": {
            "total": len(standard),
            "development": sum(r["tier"] == "development" for r in standard),
            "external": sum(r["tier"] == "external" for r in standard),
            "external_by_cohort": _counts_by_cohort([r for r in standard if r["tier"] == "external"]),
        },
        "compact": {
            "total": len(compact),
            "development": sum(r["tier"] == "development" for r in compact),
            "external": sum(r["tier"] == "external" for r in compact),
            "external_by_cohort": _counts_by_cohort([r for r in compact if r["tier"] == "external"]),
        },
        "observed_180": {
            "total": len(observed),
            "development": sum(r["tier"] == "development" for r in observed),
            "external": sum(r["tier"] == "external" for r in observed),
            "external_by_cohort": _counts_by_cohort([r for r in observed if r["tier"] == "external"]),
        },
        "clusters": {
            "development": len({r["cluster_id"] for r in dev}),
            "external": len({r["cluster_id"] for r in ext}),
        },
        "source_groups": {
            "development": len({r["source_group"] for r in dev}),
            "external": len({r["source_group"] for r in ext}),
        },
    }


def _expected_payload() -> dict[str, Any]:
    return {
        "counts": dict(EXPECTED_COUNTS),
        "development_cohorts": {"Toyoshima_Benchmark5": 5, "HF_Venkatachalam2024": 22, "RawRandi_clean14": 14},
        "external_cohorts": {
            "Toyoshima_external": 19, "HF_Kato2015": 12, "HF_Nichols2017": 44,
            "HF_Yemini2021": 49, "HF_Skora2018": 12,
        },
        "external_long_by_cohort": {
            "Toyoshima_external": 15, "HF_Kato2015": 5, "HF_Nichols2017": 44, "HF_Skora2018": 12,
        },
        "external_compact_by_cohort": {
            "Toyoshima_external": 19, "HF_Kato2015": 12, "HF_Nichols2017": 44,
            "HF_Yemini2021": 49, "HF_Skora2018": 12,
        },
        "observed_180_external_by_cohort": {
            "Toyoshima_external": 4, "HF_Kato2015": 5, "HF_Nichols2017": 44, "HF_Skora2018": 12,
        },
        "external_toy_long_ids": sorted(EXPECTED_EXTERNAL_TOY_LONG, key=int),
        "external_toy_observed_180_ids": sorted(EXPECTED_EXTERNAL_TOY_OBSERVED_180, key=int),
        "kato_long_ids": sorted(EXPECTED_KATO_LONG),
        "clean14_randi_ids": list(FROZEN_RANDI_CLEAN14),
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ManifestSupportError(message)


def _assert_manifest_support(rows: Sequence[Mapping[str, Any]], counts: Mapping[str, Any]) -> None:
    by_key = {str(r["record_key"]): r for r in rows}
    _require(len(by_key) == len(rows), "duplicate record_key in manifest")
    for row in rows:
        for key in _MANIFEST_STRUCTURAL_KEYS:
            _require(key in row, f"manifest row missing {key}: {row.get('record_key')}")
        _require("::" in str(row["record_key"]), f"record_key is not namespaced: {row['record_key']}")
        _require("::" in str(row["cluster_id"]), f"cluster_id is not namespaced: {row['cluster_id']}")
        _require(row["tier"] in ("development", "external"), f"bad tier: {row['tier']}")
        for key in ("standard", "compact", "observed_180"):
            _require(isinstance(row[key], bool), f"{key} must be boolean for {row['record_key']}")

    dev = [r for r in rows if r["tier"] == "development"]
    ext = [r for r in rows if r["tier"] == "external"]
    _require(counts["records"] == EXPECTED_COUNTS["records"], f"record count changed: {counts['records']}")
    _require(len(dev) == EXPECTED_COUNTS["development"], f"development count changed: {len(dev)}")
    _require(len(ext) == EXPECTED_COUNTS["external"], f"external count changed: {len(ext)}")
    _require(counts["standard"]["total"] == EXPECTED_COUNTS["standard"], f"standard count changed: {counts['standard']}")
    _require(counts["compact"]["total"] == EXPECTED_COUNTS["compact"], f"compact count changed: {counts['compact']}")
    _require(counts["observed_180"]["total"] == EXPECTED_COUNTS["observed_180"], f"observed_180 count changed: {counts['observed_180']}")
    _require(counts["compact"]["development"] == EXPECTED_COUNTS["development_compact"], "development compact count changed")
    _require(counts["observed_180"]["external"] == EXPECTED_COUNTS["observed_180_external"], "external observed_180 count changed")

    _require(all(r["standard"] for r in dev), "every development row must have standard=True")
    _require(all(r["compact"] for r in ext), "every external row must have compact=True")
    _require(counts["standard"]["external"] == EXPECTED_COUNTS["external_long"], f"external standard count changed: {counts['standard']['external']}")

    expected_dev = {"Toyoshima_Benchmark5": 5, "HF_Venkatachalam2024": 22, "RawRandi_clean14": 14}
    _require(counts["cohort"] == {**expected_dev, **{
        "Toyoshima_external": 19, "HF_Kato2015": 12, "HF_Nichols2017": 44,
        "HF_Yemini2021": 49, "HF_Skora2018": 12,
    }}, f"cohort census changed: {counts['cohort']}")
    _require(counts["standard"]["external_by_cohort"] == {
        "Toyoshima_external": 15, "HF_Kato2015": 5, "HF_Nichols2017": 44, "HF_Skora2018": 12,
    }, f"external long census changed: {counts['standard']['external_by_cohort']}")
    _require(counts["compact"]["external_by_cohort"] == {
        "Toyoshima_external": 19, "HF_Kato2015": 12, "HF_Nichols2017": 44,
        "HF_Yemini2021": 49, "HF_Skora2018": 12,
    }, f"external compact census changed: {counts['compact']['external_by_cohort']}")
    _require(counts["observed_180"]["external_by_cohort"] == {
        "Toyoshima_external": 4, "HF_Kato2015": 5, "HF_Nichols2017": 44, "HF_Skora2018": 12,
    }, f"external observed_180 census changed: {counts['observed_180']['external_by_cohort']}")

    dev_toy = [r for r in dev if r["cohort"] == "Toyoshima_Benchmark5"]
    _require({r["sample_id"] for r in dev_toy} == set(DEV_TOY_IDS), "development Toyoshima IDs changed")
    dev_randi = [r for r in dev if r["cohort"] == "RawRandi_clean14"]
    _require({r["sample_id"] for r in dev_randi} == set(FROZEN_RANDI_CLEAN14), "RawRandi clean14 IDs changed")
    dev_venkat = [r for r in dev if r["cohort"] == "HF_Venkatachalam2024"]
    _require(len(dev_venkat) == 22 and all(r["source_origin"] == DEV_VENKAT_ORIGIN for r in dev_venkat),
             "HF Venkatachalam2024 development cohort changed")

    ext_toy = [r for r in ext if r["cohort"] == "Toyoshima_external"]
    _require({r["sample_id"] for r in ext_toy} == {str(i) for i in range(1, 25) if str(i) not in DEV_TOY_IDS},
             "external Toyoshima 19-record set changed")
    _require({r["sample_id"] for r in ext_toy if r["standard"]} == set(EXPECTED_EXTERNAL_TOY_LONG),
             "external Toyoshima standard 15-record set changed")
    _require({r["sample_id"] for r in ext_toy if r["observed_180"]} == set(EXPECTED_EXTERNAL_TOY_OBSERVED_180),
             "external Toyoshima observed-180 set changed")
    ext_kato = [r for r in ext if r["cohort"] == "HF_Kato2015"]
    _require({r["sample_id"] for r in ext_kato if r["standard"]} == set(EXPECTED_KATO_LONG),
             "Kato2015 standard 5-record set changed")

    # The executor schedules standard folds 0/1/2 for every standard row, compact
    # folds 0/1/2 for every external row, and standard Fold 2 for observed-180 rows.
    failures: list[str] = []
    for row in rows:
        if row["standard"]:
            for fold in FOLDS:
                info = row["support"]["standard"]["folds"].get(str(fold), {})
                if not info.get("supported"):
                    failures.append(f"{row['record_key']} standard/{fold}")
        if row["tier"] == "external":
            if not row["compact"]:
                failures.append(f"{row['record_key']} external row lacks compact support")
            for fold in FOLDS:
                info = row["support"]["compact"]["folds"].get(str(fold), {})
                if not info.get("supported"):
                    failures.append(f"{row['record_key']} compact/{fold}")
        if row["observed_180"]:
            info = row["support"]["standard"]["folds"].get("2", {})
            if not info.get("observed_180_free_run_supported"):
                failures.append(f"{row['record_key']} observed-180 free run")
    if failures:
        raise ManifestSupportError("frozen split/free-run support failures: " + ", ".join(failures[:12]))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def build_manifest(*, include_hashes: bool = True) -> dict[str, Any]:
    """Build the deterministic Batch 3 data manifest.

    Parameters
    ----------
    include_hashes:
        Default ``True``: every source file carries its SHA-256 and row-level
        identity hash, as required by ``protocol_lock.json``.  ``False`` is a
        test/fast path that keeps stable source IDs and sizes but omits hashes.
    """
    salt_rows = _salt_manifest()
    hf_rows = _hf_manifest()
    randi_rows = _randi_manifest()
    b1_protocol = _b1_protocol()

    records: list[dict[str, Any]] = []
    # Development cohort, in the same order used by D1/D2 summaries.
    for sid in sorted(DEV_TOY_IDS, key=int):
        records.append(_toy_row(sid, development=True, salt_rows=salt_rows,
                                b1_protocol=b1_protocol, include_hashes=include_hashes))
    for sid in sorted((s for s, r in hf_rows.items() if r["origin"] == DEV_VENKAT_ORIGIN),
                      key=lambda s: (int(s.split("__worm")[-1]) if "__worm" in s and s.split("__worm")[-1].isdigit() else 9999, s)):
        records.append(_hf_row(sid, development=True, hf_rows=hf_rows, include_hashes=include_hashes))
    for sid in sorted(_clean14_ids(), key=int):
        records.append(_randi_row(sid, randi_rows=randi_rows, include_hashes=include_hashes))

    # External cohort: remaining 19 Toyoshima, then four HF origins.
    for sid in sorted((s for s in salt_rows if s not in DEV_TOY_IDS), key=int):
        records.append(_toy_row(sid, development=False, salt_rows=salt_rows,
                                b1_protocol=b1_protocol, include_hashes=include_hashes))
    for origin in EXTERNAL_HF_ORIGINS:
        ids = [s for s, r in hf_rows.items() if r["origin"] == origin]
        ids.sort(key=lambda s: (int(s.split("__worm")[-1]) if "__worm" in s and s.split("__worm")[-1].isdigit() else 9999, s))
        if len(ids) != EXTERNAL_HF_COMPACT_COUNTS[origin]:
            raise ManifestSupportError(f"unexpected {origin} record count: {len(ids)}")
        for sid in ids:
            records.append(_hf_row(sid, development=False, hf_rows=hf_rows, include_hashes=include_hashes))

    groups = _build_groups(records)
    counts = _support_counts(records)
    _assert_manifest_support(records, counts)
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "tracks": ["standard", "compact"],
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "records": records,
        "source_tables": _source_tables(include_hashes),
        "groups": groups,
        "support_counts": counts,
        "expected": _expected_payload(),
        "protocol_constants": {
            "H_rule": "round(5 * rate_hz)",
            "standard_split_unit": "stimulus cycle (Toyoshima) or nominal 60s block (HF/RawRandi)",
            "standard_final_splits_units": {
                "0": [[0, 6], [6, 8], [8, 10]],
                "1": [[0, 8], [8, 10], [10, 12]],
                "2": [[0, 10], [10, 12], [12, "n"]],
            },
            "compact_final_splits_H": {
                "0": [[1, 12], [12, 22], [22, 30]],
                "1": [[1, 20], [20, 30], [30, 38]],
                "2": [[1, 28], [28, 38], [38, 46]],
            },
            "short_free_run_H": dict(SHORT_FREE_RUN_H),
            "w46_offsets_H": list(W46_OFFSETS_H),
            "w46_max_origins": W46_MAX_ORIGINS,
            "observed_180_rule": "standard Fold 2 test spans >= ceil(180 * rate_hz) + 1 frames",
            "compact_channel_rule": "finite and nonconstant on earliest fit-only [H, 12H) window",
            "standard_hf_channel_rule": "C15 first-six-block finite/nonconstant screen",
        },
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    return _json_ready(manifest)


def canonical_manifest_payload(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Stable manifest payload without the self-referential fingerprint."""
    return {str(k): _json_ready(v) for k, v in manifest.items() if k != "manifest_sha256"}


def canonical_sha256(manifest: Mapping[str, Any]) -> str:
    """Canonical SHA-256 used by the protocol lock (sorted, compact JSON)."""
    return h6_core.canonical_sha256(canonical_manifest_payload(manifest))


def verify_manifest(manifest: Mapping[str, Any], *, raise_on_error: bool = True) -> dict[str, Any]:
    """Verify structural invariants and, when present, every source-file hash.

    A single shared cache means repeated verification (freeze followed by
    ``load_record`` in the same process) hashes each physical file only once.
    """
    errors: list[str] = []
    rows = list(manifest.get("records", []))
    if not rows:
        errors.append("manifest has no records")
    keys = [str(row.get("record_key")) for row in rows]
    if len(set(keys)) != len(keys):
        errors.append("duplicate record_key in manifest")
    hashes_present = False
    hash_checked = 0
    size_checked = 0
    records_checked = 0
    for row in rows:
        key = str(row.get("record_key"))
        for field in _MANIFEST_STRUCTURAL_KEYS:
            if field not in row:
                errors.append(f"{key}: missing {field}")
        if "::" not in key:
            errors.append(f"{key}: record_key is not namespaced")
        if "::" not in str(row.get("cluster_id", "")):
            errors.append(f"{key}: cluster_id is not namespaced")
        files = list(row.get("source_files", []))
        if not files:
            errors.append(f"{key}: no source files")
        actual: list[dict[str, Any]] = []
        for item in files:
            source_id = str(item.get("source_id", ""))
            path = _source_path(source_id)
            if not path.is_file():
                errors.append(f"{key}: missing source {source_id}")
                continue
            size_checked += 1
            if int(path.stat().st_size) != int(item.get("bytes", -1)):
                errors.append(f"{key}: size mismatch for {source_id}")
            if "sha256" in item:
                hashes_present = True
                actual_hash = _sha256_cached(path)
                if actual_hash != str(item["sha256"]):
                    errors.append(f"{key}: sha256 mismatch for {source_id}")
                actual.append({"kind": str(item.get("kind", "")), "source_id": source_id, "sha256": actual_hash})
                hash_checked += 1
        if actual and len(actual) == len(files):
            expected_identity = row.get("source_sha256")
            computed_identity = _source_identity(str(row.get("sample_id", "")), str(row.get("source_group", "")), actual)
            if expected_identity and expected_identity != computed_identity:
                errors.append(f"{key}: source identity mismatch")
        records_checked += 1
    groups = manifest.get("groups", {})
    if groups:
        known = set(keys)
        for group_name, members in groups.items():
            members = list(members)
            unknown = [member for member in members if member not in known]
            if unknown:
                errors.append(f"group {group_name}: unknown record keys {unknown[:3]}")
            if len(set(members)) != len(members):
                errors.append(f"group {group_name}: duplicate members")
    for item in manifest.get("source_tables", []):
        source_id = str(item.get("source_id", ""))
        path = _source_path(source_id)
        if not path.is_file():
            errors.append(f"source table missing: {source_id}")
            continue
        size_checked += 1
        if int(path.stat().st_size) != int(item.get("bytes", -1)):
            errors.append(f"source table size mismatch: {source_id}")
        if "sha256" in item:
            hashes_present = True
            if _sha256_cached(path) != str(item["sha256"]):
                errors.append(f"source table sha256 mismatch: {source_id}")
            hash_checked += 1
    report = {
        "ok": not errors,
        "errors": errors,
        "records_checked": records_checked,
        "files_size_checked": size_checked,
        "files_hash_checked": hash_checked,
        "hashes_present": hashes_present,
    }
    if errors and raise_on_error:
        raise ManifestIdentityError("; ".join(errors[:8]))
    return report


def _verify_row_files(row: Mapping[str, Any], *, verify: bool) -> dict[str, str]:
    actual: dict[str, str] = {}
    for item in row.get("source_files", []):
        path = _source_path(str(item["source_id"]))
        if not path.is_file():
            raise ManifestIdentityError(f"{row['record_key']}: missing source {item['source_id']}")
        if int(path.stat().st_size) != int(item["bytes"]):
            raise ManifestIdentityError(f"{row['record_key']}: source size changed for {item['source_id']}")
        if verify and "sha256" in item:
            digest = _sha256_cached(path)
            if digest != str(item["sha256"]):
                raise ManifestIdentityError(f"{row['record_key']}: source sha256 changed for {item['source_id']}")
            actual[str(item["kind"])] = digest
    return actual


def _source_hashes_from_row(row: Mapping[str, Any]) -> dict[str, str]:
    return {str(item["kind"]): str(item["sha256"]) for item in row.get("source_files", []) if "sha256" in item}


def _validate_loaded_edges(row: Mapping[str, Any], edges: np.ndarray, *, track: str) -> None:
    expected = row.get(f"{track}_edges_sha256")
    if expected and _edges_sha256(edges) != str(expected):
        raise ManifestIdentityError(f"{row['record_key']}: {track} edges changed")


def _toy_record(row: Mapping[str, Any], *, verify: bool) -> dict[str, Any]:
    sid = str(row["sample_id"])
    manifest_rows = h6_late.load_manifest_records()
    if sid not in manifest_rows:
        raise ManifestIdentityError(f"{row['record_key']}: missing from salt manifest")
    raw = h6_late.load_verified_record(sid, manifest_rows[sid], _b1_protocol())
    if int(raw["frames"]) != int(row["source_metadata"]["frames"]):
        raise ManifestIdentityError(f"{row['record_key']}: Toyoshima frame count changed")
    _validate_loaded_edges(row, raw["edges"], track="standard")

    y = np.asarray(raw["y"], dtype=np.float64)
    frames, raw_channels = y.shape
    rate_hz = float(raw["rate_hz"])
    step = _physical_step(rate_hz)
    compact_step, compact_units, compact_edges = _compact_edges(frames, rate_hz)
    expected_hashes = _source_hashes_from_row(row)
    if verify and expected_hashes:
        if raw["signal_sha256"] != expected_hashes.get("calcium"):
            raise ManifestIdentityError(f"{row['record_key']}: Toyoshima calcium sha256 changed")
        if raw["stimulus_sha256"] != expected_hashes.get("stimulus"):
            raise ManifestIdentityError(f"{row['record_key']}: Toyoshima stimulus sha256 changed")

    compact_keep = _compact_keep_mask(y.T, compact_step)
    y_compact, compact_report = _causal_compact_matrix(y, compact_keep, compact_step)
    standard_keep = np.ones(raw_channels, dtype=bool)
    y_standard = y if bool(row["standard"]) else None
    if bool(row["standard"]):
        if int(raw["n_cycles"]) != int(row["standard_n_units"]):
            raise ManifestIdentityError(f"{row['record_key']}: Toyoshima cycle count changed")
    if bool(row["compact"]) and int(compact_units) != int(row["compact_n_units"]):
        raise ManifestIdentityError(f"{row['record_key']}: Toyoshima compact unit count changed")

    standard_edges = np.asarray(raw["edges"], dtype=np.int64)
    cycle_standard = int(standard_edges[1] - standard_edges[0])
    default_track = "standard" if row["standard"] else "compact"
    default_y = y_standard if default_track == "standard" else y_compact
    default_edges = standard_edges if default_track == "standard" else compact_edges
    default_cycle = cycle_standard
    rec = {
        "record_id": str(row["record_key"]),
        "record_key": str(row["record_key"]),
        "sample_id": sid,
        "cohort": str(row["cohort"]),
        "tier": str(row["tier"]),
        "cluster_id": str(row["cluster_id"]),
        "source_group": str(row["source_group"]),
        "source_accession": str(row["source_accession"]),
        "source_origin": str(row["source_origin"]),
        "source_files": list(row["source_files"]),
        "source_paths_abs": {str(item["kind"]): str(_source_path(str(item["source_id"]))) for item in row["source_files"]},
        "rate_hz": rate_hz,
        "dt": 1.0 / rate_hz,
        "H_step": int(step),
        "step_seconds": float(step / rate_hz),
        "first_frame": float(raw["first_frame"]),
        "half_period": float(raw["half_period"]),
        "half_period_frames": float(raw["half_period"]),
        "periodic_driver": True,
        "u_nom": np.asarray(raw["u_nom"], dtype=np.float64),
        "sample_name": str(raw.get("sample_name", "")),
        "standard": bool(row["standard"]),
        "compact": bool(row["compact"]),
        "observed_180": bool(row["observed_180"]),
        "standard_n_units": int(raw["n_cycles"]),
        "compact_n_units": int(compact_units),
        "channels_standard": int(y_standard.shape[1]) if y_standard is not None else None,
        "channels_compact": int(y_compact.shape[1]),
        "y_standard": y_standard,
        "y_compact": y_compact,
        "edges_standard": standard_edges,
        "edges_compact": compact_edges,
        "cycle_frames_standard": cycle_standard,
        "cycle_frames_compact": cycle_standard,
        "channel_mask_standard": standard_keep,
        "channel_mask_compact": compact_keep,
        "compact_nonfinite_report": compact_report,
        "source_hashes_verified": bool(verify and expected_hashes),
        "support": row.get("support"),
        "y": default_y,
        "edges": default_edges,
        "cycle_frames": int(default_cycle),
        "channels": int(default_y.shape[1]),
        "n_cycles": int(len(default_edges) - 1),
        "default_track": default_track,
    }
    return rec


def _hf_record(row: Mapping[str, Any], *, verify: bool) -> dict[str, Any]:
    sid = str(row["sample_id"])
    paths = {str(item["kind"]): _source_path(str(item["source_id"])) for item in row["source_files"]}
    if "calcium" not in paths:
        raise ManifestIdentityError(f"{row['record_key']}: missing calcium source")
    arr_ct = np.load(paths["calcium"], allow_pickle=False)
    if arr_ct.ndim != 2:
        raise ManifestIdentityError(f"{row['record_key']}: calcium is not 2D")
    raw_channels, frames = int(arr_ct.shape[0]), int(arr_ct.shape[1])
    rate_hz = float(row["source_metadata"]["rate_hz"])
    step = _physical_step(rate_hz)
    _, block_frames, standard_edges = _uniform_block_edges(frames, rate_hz)
    _, compact_units, compact_edges = _compact_edges(frames, rate_hz)
    mask_ct = np.load(paths["mask"], allow_pickle=False) if "mask" in paths else None

    y = np.asarray(arr_ct.T, dtype=np.float64)
    y_standard = None
    standard_keep = None
    if bool(row["standard"]):
        if int(standard_edges.size - 1) != int(row["standard_n_units"]):
            raise ManifestIdentityError(f"{row['record_key']}: standard block count changed")
        _validate_loaded_edges(row, standard_edges, track="standard")
        screen_end = int(standard_edges[6])
        standard_keep = _standard_hf_keep_mask(np.asarray(arr_ct), screen_end, mask_ct)
        if int(np.count_nonzero(standard_keep)) < MIN_CHANNELS:
            raise ManifestIdentityError(f"{row['record_key']}: too few standard channels")
        y_standard = np.asarray(y[:, standard_keep], dtype=np.float64)
        if not np.isfinite(y_standard).all():
            raise ManifestIdentityError(f"{row['record_key']}: nonfinite values in kept standard channels")
        expected_channels = row.get("standard_channels")
        if expected_channels is not None and int(expected_channels) != int(y_standard.shape[1]):
            raise ManifestIdentityError(f"{row['record_key']}: standard channel count changed")
    if bool(row["compact"]):
        if int(compact_units) != int(row["compact_n_units"]):
            raise ManifestIdentityError(f"{row['record_key']}: compact unit count changed")
        _validate_loaded_edges(row, compact_edges, track="compact")
        compact_keep = _compact_keep_mask(np.asarray(arr_ct), step, mask_ct)
        expected_channels = row.get("compact_channels")
        if expected_channels is not None and int(expected_channels) != int(np.count_nonzero(compact_keep)):
            raise ManifestIdentityError(f"{row['record_key']}: compact channel count changed")
        y_compact, compact_report = _causal_compact_matrix(y, compact_keep, step)
    else:
        raise ManifestIdentityError(f"{row['record_key']}: HF row must support compact")

    default_track = "standard" if row["standard"] else "compact"
    default_y = y_standard if default_track == "standard" else y_compact
    default_edges = standard_edges if default_track == "standard" else compact_edges
    default_cycle = int(block_frames)
    rec = {
        "record_id": str(row["record_key"]),
        "record_key": str(row["record_key"]),
        "sample_id": sid,
        "cohort": str(row["cohort"]),
        "tier": str(row["tier"]),
        "cluster_id": str(row["cluster_id"]),
        "source_group": str(row["source_group"]),
        "source_accession": str(row["source_accession"]),
        "source_origin": str(row["source_origin"]),
        "source_files": list(row["source_files"]),
        "source_paths_abs": {kind: str(path) for kind, path in paths.items()},
        "rate_hz": rate_hz,
        "dt": 1.0 / rate_hz,
        "H_step": int(step),
        "step_seconds": float(step / rate_hz),
        "first_frame": 0.0,
        "half_period": math.inf,
        "half_period_frames": None,
        "periodic_driver": False,
        "u_nom": np.zeros(frames, dtype=np.float64),
        "standard": bool(row["standard"]),
        "compact": bool(row["compact"]),
        "observed_180": bool(row["observed_180"]),
        "standard_n_units": int(standard_edges.size - 1),
        "compact_n_units": int(compact_units),
        "channels_standard": int(y_standard.shape[1]) if y_standard is not None else None,
        "channels_compact": int(y_compact.shape[1]),
        "y_standard": y_standard,
        "y_compact": y_compact,
        "edges_standard": standard_edges,
        "edges_compact": compact_edges,
        "cycle_frames_standard": int(block_frames),
        "cycle_frames_compact": int(block_frames),
        "channel_mask_standard": standard_keep,
        "channel_mask_compact": compact_keep,
        "compact_nonfinite_report": compact_report,
        "raw_channels": raw_channels,
        "source_hashes_verified": bool(verify and any("sha256" in item for item in row["source_files"])),
        "support": row.get("support"),
        "y": default_y,
        "edges": default_edges,
        "cycle_frames": int(default_cycle),
        "channels": int(default_y.shape[1]),
        "n_cycles": int(len(default_edges) - 1),
        "default_track": default_track,
    }
    return rec


def _randi_record(row: Mapping[str, Any], *, verify: bool) -> dict[str, Any]:
    sid = str(row["sample_id"])
    paths = {str(item["kind"]): _source_path(str(item["source_id"])) for item in row["source_files"]}
    if "gcamp" not in paths:
        raise ManifestIdentityError(f"{row['record_key']}: missing gcamp source")
    entry = {
        "sample_id": sid,
        "gcamp_path": paths["gcamp"],
        "stim_neurons_path": paths.get("stimulus_targets", EXPORTED_ROOT / f"{sid}_stim_neurons.txt"),
        "stim_starts_path": paths.get("stimulus_starts", EXPORTED_ROOT / f"{sid}_stim_volume_i.txt"),
        "rate_hz": float(row["source_metadata"]["rate_hz"]),
    }
    raw = h6_c15.load_raw_randi_record_from_entry(entry, opto_mode="none")
    y = np.asarray(raw["y"], dtype=np.float64)
    edges = np.asarray(raw["edges"], dtype=np.int64)
    if int(y.shape[0]) != int(row["source_metadata"]["frames"]):
        raise ManifestIdentityError(f"{row['record_key']}: RawRandi frame count changed")
    if int(edges.size - 1) != int(row["standard_n_units"]):
        raise ManifestIdentityError(f"{row['record_key']}: RawRandi block count changed")
    _validate_loaded_edges(row, edges, track="standard")
    rate_hz = float(raw["rate_hz"])
    step = _physical_step(rate_hz)
    block_frames = int(raw["cycle_frames"])
    rec = {
        "record_id": str(row["record_key"]),
        "record_key": str(row["record_key"]),
        "sample_id": sid,
        "cohort": str(row["cohort"]),
        "tier": str(row["tier"]),
        "cluster_id": str(row["cluster_id"]),
        "source_group": str(row["source_group"]),
        "source_accession": str(row["source_accession"]),
        "source_origin": str(row["source_origin"]),
        "source_files": list(row["source_files"]),
        "source_paths_abs": {kind: str(path) for kind, path in paths.items()},
        "rate_hz": rate_hz,
        "dt": 1.0 / rate_hz,
        "H_step": int(step),
        "step_seconds": float(step / rate_hz),
        "first_frame": float(raw["first_frame"]),
        "half_period": float(raw["half_period"]),
        "half_period_frames": None,
        "periodic_driver": False,
        "u_nom": np.asarray(raw["u_nom"], dtype=np.float64),
        "standard": True,
        "compact": False,
        "observed_180": bool(row["observed_180"]),
        "standard_n_units": int(edges.size - 1),
        "compact_n_units": 0,
        "channels_standard": int(y.shape[1]),
        "channels_compact": None,
        "y_standard": y,
        "y_compact": None,
        "edges_standard": edges,
        "edges_compact": None,
        "cycle_frames_standard": block_frames,
        "cycle_frames_compact": None,
        "channel_mask_standard": np.asarray(raw["kept_channel_mask"], dtype=bool),
        "channel_mask_compact": None,
        "compact_nonfinite_report": None,
        "raw_channels": int(raw["raw_channels"]),
        "cohort_meta": raw.get("cohort_meta", {}),
        "source_hashes_verified": bool(verify and any("sha256" in item for item in row["source_files"])),
        "support": row.get("support"),
        "y": y,
        "edges": edges,
        "cycle_frames": block_frames,
        "channels": int(y.shape[1]),
        "n_cycles": int(edges.size - 1),
        "default_track": "standard",
    }
    return rec


def load_record(row: Mapping[str, Any], *, verify: bool = True) -> dict[str, Any]:
    """Load one manifest row into a D2-style native-frame record.

    Both the standard and compact views are prepared for rows that support them;
    :func:`fold_record` selects one without reloading the source.  When hashes
    are present they are verified against the frozen row identity.
    """
    if not isinstance(row, Mapping):
        raise TypeError("row must be a mapping from build_manifest()['records']")
    for field in _MANIFEST_STRUCTURAL_KEYS:
        if field not in row:
            raise ManifestIdentityError(f"record row missing {field}")
    actual = _verify_row_files(row, verify=verify)
    if verify:
        expected_identity = row.get("source_sha256")
        if expected_identity:
            if len(actual) != len(row.get("source_files", [])):
                raise ManifestIdentityError(f"{row['record_key']}: cannot verify complete source identity")
            computed = _source_identity(str(row["sample_id"]), str(row["source_group"]), [
                {"kind": kind, "source_id": next(str(i["source_id"]) for i in row["source_files"] if str(i["kind"]) == kind),
                 "sha256": digest}
                for kind, digest in sorted(actual.items())
            ])
            if computed != str(expected_identity):
                raise ManifestIdentityError(f"{row['record_key']}: frozen source identity mismatch")

    group = str(row["source_group"])
    accession = str(row.get("source_accession", ""))
    if accession == "toyoshima_salt" or group.startswith("toyoshima_salt::"):
        rec = _toy_record(row, verify=verify)
    elif accession == "c_elegans_hf" or group.startswith("hf_activity::"):
        rec = _hf_record(row, verify=verify)
    elif accession == "c_elegans_randi" or group.startswith("randi_pumpprobe"):
        rec = _randi_record(row, verify=verify)
    else:
        raise ManifestIdentityError(f"unknown source_group/accession: {group}/{accession}")
    rec["source_hash_verified"] = bool(verify and bool(actual))
    return rec


def fold_record(rec: Mapping[str, Any], track: str, fold: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return one D2-ready record view and its frozen final split specification."""
    track = str(track)
    if track not in ("standard", "compact"):
        raise ValueError(f"Unsupported track: {track}")
    f = int(fold)
    if f not in FOLDS:
        raise ValueError(f"Unsupported fold: {fold}")
    if track == "standard":
        if not bool(rec.get("standard")):
            raise ManifestSupportError(f"{rec.get('record_key')}: standard track is not frozen")
        y = rec.get("y_standard")
        edges = rec.get("edges_standard")
        if y is None or edges is None:
            raise ManifestSupportError(f"{rec.get('record_key')}: standard view missing")
        n_units = int(rec["standard_n_units"])
        spec = _standard_fold_spec(f, n_units)
        cycle_frames = int(rec["cycle_frames_standard"])
    else:
        if not bool(rec.get("compact")):
            raise ManifestSupportError(f"{rec.get('record_key')}: compact track is not frozen")
        y = rec.get("y_compact")
        edges = rec.get("edges_compact")
        if y is None or edges is None:
            raise ManifestSupportError(f"{rec.get('record_key')}: compact view missing")
        n_units = int(rec["compact_n_units"])
        spec = _compact_fold_spec(f, n_units)
        cycle_frames = int(rec["cycle_frames_compact"])
    edges_array = np.asarray(edges, dtype=np.int64)
    support = rec.get("support", {}).get(track, {}).get("folds", {}).get(str(f), {}) if rec.get("support") else None
    if support is not None and not support.get("supported", False):
        raise ManifestSupportError(f"{rec.get('record_key')}: {track} fold {f} support is false")
    final = spec["final"]
    if int(final["test_cycles"][1]) > int(edges_array.size - 1):
        raise ManifestSupportError(f"{rec.get('record_key')}: fold {f} test end outside edges")
    out = dict(rec)
    out["y"] = y
    out["edges"] = edges_array
    out["cycle_frames"] = int(cycle_frames)
    out["H_step"] = int(rec["H_step"])
    out["n_cycles"] = int(edges_array.size - 1)
    out["channels"] = int(np.asarray(y).shape[1])
    out["track"] = track
    out["fold"] = f
    out["fold_spec"] = spec
    out["fold_observed_180"] = bool(track == "standard" and f == 2 and rec.get("observed_180"))
    return out, spec


__all__ = [
    "ManifestError",
    "ManifestSupportError",
    "ManifestIdentityError",
    "build_manifest",
    "load_record",
    "fold_record",
    "verify_manifest",
    "canonical_manifest_payload",
    "canonical_sha256",
    "FOLDS",
    "SEEDS",
    "SHORT_FREE_RUN_H",
    "W46_OFFSETS_H",
    "W46_MAX_ORIGINS",
]
