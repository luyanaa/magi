#!/usr/bin/env python3
"""INDEPENDENT real-data audit of the sealed Toyoshima gain-kernel run.

Written from the frozen protocol + the sealed archives only.  It does NOT
import gain_experiment.py, pure_core.py, the postprocessor
reports/derived_stratified_summary.py, or any main fit/moment helper.  The one
reused local helper is ``independent/verify_core.augmented_ridge_solve`` (an
independently written augmented-lstsq estimator).

What is checked, mechanically, from the ACTUAL sealed bytes:

  1. evidence_v2.tar / inputs_v2.tar hashes, the 138-member SHA index, the
     completion manifest, run_state, and every seal binding (freeze/run/input
    /implementation/protocol/pure_core).  Structural completion of 44 cases.
  2. Every case: target truth and frame masks rebuilt from the snapshot calcium
     with the cached prefix mean/scale, all 17 known features rebuilt from the
     protocol clock/filter definitions, every secondary (origin,target,history,
     truth,common,valid) rebuilt, then every declared MSE/MAE, coverage, group
     membership, matched-channel set, recency pairing and ASEL/ASER extract
     recomputed in NumPy and compared to the archive.
  3. Donor membership for EVERY channel of EVERY case from the actual dataset +
     cache snapshots: scenario cohort, same anesthesia, different target
     ANIMAL (string compare), literal neuron present, h10 count >= 140,
     >= 3 distinct donor animals, and record-inside-animal-then-animal
     hierarchy (R_a computed from actual contributing records).
  4. Seven independently selected neuron cases (C1a,C1b,C2a,C2b,C3,C4,S1): the
     donor rows are reconstructed row-by-row from the dataset snapshot and
     solved with an augmented least-squares ridge (alpha .001), for the three
     source families (input6 / phase7 / joint12).  Target calibrations (six
     primary arms, both calibrations; three secondary arms) are refitted on the
     actual target residual and compared parameter-by-parameter and
     prediction-by-prediction against the archive.
  5. Animal-level roll-up derived from the recomputed per-channel losses:
     mean within record/group, then mean repeated records within animal, then
     ratios with all eligible denominators.  Compared to the canonical
     corrected roll-up reports/animal_level_summary_by_anesthesia.json (64
     cells = primary20 48 + all24 16; the raw sealed summary is known to have
     kept only the anesthesia-1 stratum for 28 non-recency cells).

No new scientific hypothesis, threshold, cohort or model is introduced.  All
negative / null / unestimable results are retained; unsupported all-NaN
predictions are counted, never zero-filled.  Nonfinite predictions on a
declared valid fitted support are treated as failures.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import io
import json
import math
import os
import sys
import tarfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import verify_core  # noqa: E402  (independent helper, augmented solver only)

# --------------------------------------------------------------------- constants
EVIDENCE = ROOT / "evidence_v2.tar"
INPUTS = ROOT / "inputs_v2.tar"
PLAN_PATH = HERE / "audit_case_plan.json"
CANONICAL_PATH = ROOT / "reports" / "animal_level_summary_by_anesthesia.json"
OUT_PATH = HERE / "real_data_audit.json"
AUDIT_HISTORY = HERE / "audit_history"
MDIFF_RECEIPT = AUDIT_HISTORY / "regression_mdiff.json"

EXPECTED_EVIDENCE_SHA = "9b77fbc23e6a22290a3d0981ac52f09d96ba68ec4f0d265b77482e38cef7a031"
EXPECTED_EVIDENCE_BYTES = 753070080
MEMBERS = 138

ALPHA = 0.001
MIN_SOURCE = 140
MIN_CAL = 100
MIN_ASSESS = 100
FILTER_TAUS = (1.0, 3.0, 10.0, 30.0)
HISTORY_LAGS_S = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0)
SECONDARY_HORIZON_S = 10.0
PREFIX_MAX_S = 60.0
PREFIX_END_BEFORE_FIRST = 1
MIN_PREFIX_FRAMES = 30
MIN_PREFIX_STD = 1e-8

PRIMARY_ARMS = ("shared_input_only", "offset_only", "input_gain_primary",
                "drift_nuisance_control", "phase_template_control",
                "five_coefficient_flexibility_reference")
SECONDARY_ARMS = ("shared_AR_level", "offset_only", "input_block_gain")
GROUPS = ("all_named", "prespecified_sensory", "ASEL_only", "ASER_only")
SENSORY = ("ASEL", "ASER", "BAGL", "BAGR")
RECENCY_ARMS = ("offset_only", "input_gain_primary", "drift_nuisance_control",
                "phase_template_control", "five_coefficient_flexibility_reference")

# Tolerances.  They are absolute/relative maxima, reported per check with the
# ACTUAL maximum difference; they are not tuned per outcome.
TOL_TRUTH = 1e-12
TOL_KNOWN = 1e-12
TOL_PREFIX = 1e-12
TOL_SEGMENT = 1e-12
TOL_METRIC_ABS = 1e-9
TOL_PARAM_ABS = 1e-8
TOL_PRED_ABS = 1e-8
TOL_ROLLUP_ABS = 1e-9

FAILURES: list[dict] = []
NOTES: list[dict] = []
COUNTERS: dict[str, int] = {}


def bump(name: str, n: int = 1) -> None:
    COUNTERS[name] = COUNTERS.get(name, 0) + n


def fail(check: str, detail: str, **extra) -> None:
    FAILURES.append({"check": check, "detail": detail, **extra})


def note(check: str, detail: str, **extra) -> None:
    NOTES.append({"check": check, "detail": detail, **extra})


def utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


# --------------------------------------------------------------------- features
def cycle_boundary(row: dict, cycle: int) -> int:
    return int(np.floor(float(row["first_frame"])
                        + cycle * 2.0 * float(row["half_period_frames"])))


def complete_cycles(row: dict) -> int:
    return int(np.floor((float(row["frames"]) - float(row["first_frame"]))
                        / (2.0 * float(row["half_period_frames"]))))


def cycle_windows(row: dict, n_cycles: int, primary: bool) -> dict:
    """Half-open frame windows in cycles; N<10 supports only early/guard/far."""
    blocks = {"early_calibration": (0, 2), "guard_1": (2, 3)}
    if primary:
        blocks.update({"near_assessment": (3, 5),
                       "recent_calibration": (n_cycles - 5, n_cycles - 3),
                       "guard_2": (n_cycles - 3, n_cycles - 2)})
    blocks["far_assessment"] = (n_cycles - 2, n_cycles)
    return {name: [cycle_boundary(row, lo), cycle_boundary(row, hi)]
            for name, (lo, hi) in blocks.items()}


def _causal(drive: np.ndarray, pole: float) -> np.ndarray:
    out = np.empty_like(drive)
    state = 0.0
    gain = 1.0 - pole
    for i in range(drive.size):
        state = pole * state + gain * drive[i]
        out[i] = state
    return out


def known_series(row: dict, taus=FILTER_TAUS) -> np.ndarray:
    """The frozen 17 common features: drift | level,f_tau | shaped,f_tau | clock."""
    frames = int(row["frames"])
    fps = float(row["fps"])
    ff = float(row["first_frame"])
    hp = float(row["half_period_frames"])
    frame = np.arange(frames, dtype=np.float64)
    phase = (frame + 1.0 - ff) / hp * np.pi
    shaped = np.sign(np.sin(phase)) * np.abs(np.sin(phase)) ** 0.25
    first = int(np.floor(ff))
    shaped[:first] = 0.0
    level = np.zeros(frames)
    n_half = int(np.ceil((frames - ff) / hp)) + 1
    bounds = [int(np.floor(ff + k * hp)) for k in range(n_half)]
    for half, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        if half % 2 == 0:
            level[max(0, lo):min(frames, hi)] = -1.0
    columns = [(frame + 1.0 - ff) / fps / 60.0]
    for drive in (level, shaped):
        columns.append(drive)
        for tau in taus:
            columns.append(_causal(drive, math.exp(-1.0 / (fps * tau))))
    clock = []
    for harmonic in (1, 3, 5):
        for function in (np.sin, np.cos):
            values = function(harmonic * phase)
            values[:first] = 0.0
            clock.append(values)
    columns.extend(clock)
    return np.column_stack(columns)


def prefix_normalization(calcium: np.ndarray, row: dict) -> tuple[np.ndarray, np.ndarray]:
    stop = min(int(np.floor(float(row["first_frame"]))) - PREFIX_END_BEFORE_FIRST,
               int(np.floor(PREFIX_MAX_S * float(row["fps"]))))
    means = np.full(calcium.shape[1], np.nan)
    scales = np.full(calcium.shape[1], np.nan)
    if stop <= 0:
        return means, scales
    for channel in range(calcium.shape[1]):
        prefix = calcium[:stop, channel]
        prefix = prefix[np.isfinite(prefix)]
        if prefix.size >= MIN_PREFIX_FRAMES:
            mean = float(prefix.mean())
            scale = float(prefix.std())
            if scale > MIN_PREFIX_STD:
                means[channel] = mean
                scales[channel] = scale
    return means, scales


def normalize(calcium: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    out = np.full(calcium.shape, np.nan)
    ok = np.isfinite(mean) & np.isfinite(scale) & (scale > 0)
    out[:, ok] = (calcium[:, ok] - mean[ok]) / scale[ok]
    return out


def segment_examples(normalized: np.ndarray, known: np.ndarray, row: dict,
                     bounds: tuple[int, int], horizon_s: float,
                     lags_s=HISTORY_LAGS_S) -> dict:
    lo, hi = int(bounds[0]), int(bounds[1])
    fps = float(row["fps"])
    lags = np.rint(np.asarray(lags_s, dtype=np.float64) * fps).astype(np.int64)
    ahead = max(1, int(np.rint(horizon_s * fps)))
    origins = np.arange(lo + int(lags.max()), hi - ahead, dtype=np.int64)
    targets = origins + ahead
    history = normalized[origins[:, None] - lags[None, :]].transpose(0, 2, 1)
    return {"origins": origins, "targets": targets, "history": history,
            "truth": normalized[targets], "common": known[targets],
            "valid": (np.isfinite(normalized[targets])
                      & np.isfinite(history).all(axis=2)
                      & np.isfinite(known[targets]).all(axis=1)[:, None]),
            "realized_horizon_seconds": ahead / fps,
            "lags": lags, "ahead": ahead}


# --------------------------------------------------------------------- estimator
def weighted_lstsq(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    """Augmented weighted ridge (standardized penalty, unpenalized intercept)."""
    p = X.shape[1]
    return verify_core.augmented_ridge_solve(X, y, w, np.eye(p), ALPHA)


def calibration_solve(residual: np.ndarray, columns: list[np.ndarray]) -> dict:
    """Ridge on standardized zero-prior corrections with a free raw intercept.

        r = c + X_raw @ beta,  penalty alpha * ||beta * sd_cal(X)||^2
    """
    r = np.asarray(residual, dtype=np.float64).ravel()
    if not columns:
        value = float(np.mean(r))
        return {"status": "fitted", "intercept_centered": value, "intercept_original": value,
                "coefficients": np.zeros(0), "theta_standardized": np.zeros(0),
                "mean_x": np.zeros(0), "sd_x": np.zeros(0), "rank": 1}
    X = np.column_stack([np.asarray(c, dtype=np.float64).ravel() for c in columns])
    n = r.size
    mean_x = X.mean(axis=0)
    mean_r = float(r.mean())
    centered = X - mean_x
    sd = np.sqrt((centered * centered).mean(axis=0))
    threshold = 1e-12 * np.maximum(1.0, np.max(np.abs(X), axis=0))
    rank = int(np.linalg.matrix_rank(np.column_stack((np.ones(n), centered))))
    out = {"mean_x": mean_x, "sd_x": sd, "threshold": threshold, "rank": rank,
           "n_calibration": n}
    if np.any(~np.isfinite(sd)) or np.any(sd <= threshold):
        out.update({"status": "unestimable",
                    "reason": "centered_component_population_sd_at_or_below_numeric_threshold",
                    "intercept_centered": mean_r, "intercept_original": None,
                    "coefficients": np.full(X.shape[1], np.nan),
                    "theta_standardized": np.full(X.shape[1], np.nan)})
        return out
    Z = centered / sd
    sw = math.sqrt(1.0 / n)
    lhs = np.vstack([Z * sw, math.sqrt(ALPHA) * np.eye(Z.shape[1])])
    rhs = np.concatenate([(r - mean_r) * sw, np.zeros(Z.shape[1])])
    delta, _res, lstsq_rank, sv = np.linalg.lstsq(lhs, rhs, rcond=None)
    beta = delta / sd
    intercept_raw = float(mean_r - mean_x @ beta)
    out.update({"status": "fitted", "reason": "", "intercept_centered": mean_r,
                "intercept_original": intercept_raw, "coefficients": beta,
                "theta_standardized": delta, "lstsq_rank": int(lstsq_rank),
                "singular_values": sv})
    return out


def apply_correction(base: np.ndarray, columns: list[np.ndarray], fit: dict) -> np.ndarray:
    if fit.get("status") != "fitted":
        return np.full(np.shape(base), np.nan)
    out = np.asarray(base, dtype=np.float64) + float(fit["intercept_original"])
    if columns:
        X = np.column_stack([np.asarray(c, dtype=np.float64).ravel() for c in columns])
        out = out + X @ np.asarray(fit["coefficients"], dtype=np.float64)
    return out


# --------------------------------------------------------------------- archives
class Archive:
    def __init__(self, path: Path):
        self.path = path
        self.tar = tarfile.open(path, "r:")
        self.names = [m.name for m in self.tar.getmembers()]
        self._members = {m.name: m for m in self.tar.getmembers()}
        self._cache: dict[str, dict] = {}

    def has(self, name: str) -> bool:
        return name in self._members

    def raw(self, name: str) -> bytes:
        return self.tar.extractfile(self._members[name]).read()

    def json(self, name: str):
        return json.loads(self.raw(name))

    def npz(self, name: str) -> dict:
        with np.load(io.BytesIO(self.raw(name)), allow_pickle=False) as handle:
            return {key: handle[key] for key in handle.files}

    # inputs archive helpers
    def dataset(self, sample_id: str) -> dict:
        return self.npz(f"source/dataset/record_{sample_id}.npz")

    def cache(self, sample_id: str) -> dict:
        if sample_id not in self._cache:
            self._cache[sample_id] = self.npz(f"source/training_cache/record_{sample_id}.npz")
        return self._cache[sample_id]

    def close(self) -> None:
        self.tar.close()


def row_from_manifest(manifest: dict, sample_id: str) -> dict:
    for row in manifest["records"]:
        if str(row["sample_id"]) == str(sample_id):
            return row
    raise KeyError(f"sample {sample_id} absent from dataset manifest")


# --------------------------------------------------------------------- integrity
def audit_integrity(ev: Archive, inp: Archive) -> dict:
    out: dict = {"checks": [], "member_hashes": {}}
    evidence_sha = sha256_file(EVIDENCE)
    evidence_bytes = EVIDENCE.stat().st_size
    ok = (evidence_sha == EXPECTED_EVIDENCE_SHA and evidence_bytes == EXPECTED_EVIDENCE_BYTES)
    out["evidence"] = {"sha256": evidence_sha, "bytes": evidence_bytes,
                       "expected_sha256": EXPECTED_EVIDENCE_SHA,
                       "expected_bytes": EXPECTED_EVIDENCE_BYTES, "ok": ok}
    if not ok:
        fail("integrity.evidence", "sealed evidence archive hash/size mismatch")
    run = json.loads((ROOT / "run_manifest.json").read_text())
    freeze = json.loads((ROOT / "freeze_manifest_v2.json").read_text())
    input_index = json.loads((ROOT / "input_archive_manifest_v2.json").read_text())

    run_sha = sha256_file(ROOT / "run_manifest.json")
    freeze_sha = sha256_file(ROOT / "freeze_manifest_v2.json")
    input_sha = sha256_file(INPUTS)
    impl_sha = sha256_file(ROOT / "gain_experiment.py")
    core_sha = sha256_file(ROOT / "pure_core.py")
    protocol_sha = sha256_file(ROOT / "protocol.json")
    index_sha = sha256_file(ROOT / "input_archive_manifest_v2.json")
    archived_impl_sha = sha256_bytes(inp.raw("code/gain_experiment.py"))
    archived_core_sha = sha256_bytes(inp.raw("code/pure_core.py"))
    archived_protocol_sha = sha256_bytes(inp.raw("design/protocol.json"))
    out["binding"] = {
        "run_manifest_sha256": run_sha,
        "freeze_manifest_v2_sha256": freeze_sha,
        "inputs_v2_sha256": input_sha,
        "gain_experiment_sha256": impl_sha,
        "pure_core_sha256": core_sha,
        "protocol_sha256": protocol_sha,
        "input_archive_index_sha256": index_sha,
        "archived_gain_experiment_sha256": archived_impl_sha,
        "archived_pure_core_sha256": archived_core_sha,
        "archived_protocol_sha256": archived_protocol_sha,
        "run_manifest_records": {
            "freeze_manifest_sha256": run.get("freeze_manifest_sha256"),
            "implementation_sha256": run.get("implementation_sha256"),
            "input_archive_sha256": run.get("input_archive_sha256"),
            "input_archive_index_sha256": run.get("input_archive_index_sha256"),
            "protocol_sha256": run.get("protocol_sha256"),
            "pure_core_sha256": run.get("pure_core_sha256"),
        },
        "freeze_manifest_records": {
            "implementation_sha256": freeze.get("implementation_sha256"),
            "input_archive_sha256": freeze.get("input_archive_sha256"),
            "input_archive_index_sha256": freeze.get("input_archive_index_sha256"),
            "protocol_sha256": freeze.get("protocol_sha256"),
            "pure_core_sha256": freeze.get("pure_core_sha256"),
            "state": freeze.get("state"),
        },
    }
    bind_ok = {
        "run.freeze == disk": run.get("freeze_manifest_sha256") == freeze_sha,
        "run.impl == disk": run.get("implementation_sha256") == impl_sha,
        "freeze.impl == disk": freeze.get("implementation_sha256") == impl_sha,
        "disk.impl == archived.executed": impl_sha == archived_impl_sha,
        "run.inputs == disk": run.get("input_archive_sha256") == input_sha,
        "freeze.inputs == disk": freeze.get("input_archive_sha256") == input_sha,
        "input_index.sha == disk": run.get("input_archive_index_sha256") == index_sha,
        "freeze.input_index == disk": freeze.get("input_archive_index_sha256") == index_sha,
        "index.archive_sha == disk": input_index.get("archive_sha256") == input_sha,
        "run.protocol == disk": run.get("protocol_sha256") == protocol_sha,
        "freeze.protocol == disk": freeze.get("protocol_sha256") == protocol_sha,
        "freeze.protocol == archived": protocol_sha == archived_protocol_sha,
        "protocol == inputs member": archived_protocol_sha == protocol_sha,
        "run.pure_core == disk": run.get("pure_core_sha256") == core_sha,
        "freeze.pure_core == disk": freeze.get("pure_core_sha256") == core_sha,
        "pure_core == archived": core_sha == archived_core_sha,
        "run.archive.sha == disk": run.get("run", {}).get("archive_sha256") == evidence_sha,
        "run.archive.bytes == disk": run.get("run", {}).get("archive_bytes") == evidence_bytes,
        "freeze.state == REFROZEN": str(freeze.get("state", "")).startswith("REFROZEN"),
    }
    out["binding_ok"] = bind_ok
    for name, value in bind_ok.items():
        if not value:
            fail("integrity.binding", f"seal binding failed: {name}")
    # input archive member index
    idx = {m["path"]: m for m in input_index.get("members", [])}
    if len(idx) != len(input_index.get("members", [])):
        fail("integrity.input_index", "duplicate input archive member paths")
    computed = {}
    for name in inp.names:
        payload = inp.raw(name)
        computed[name] = {"bytes": len(payload), "sha256": sha256_bytes(payload)}
    out["input_archive"] = {"members": len(inp.names), "index_members": len(idx),
                            "bytes": INPUTS.stat().st_size,
                            "declared_bytes": input_index.get("archive_bytes")}
    if set(idx) != set(inp.names):
        fail("integrity.input_index", "input index member set != archive member set")
    bad_input = [name for name in inp.names
                 if idx.get(name, {}).get("sha256") != computed[name]["sha256"]
                 or idx.get(name, {}).get("bytes") != computed[name]["bytes"]]
    out["input_archive"]["mismatched_members"] = bad_input
    if bad_input:
        fail("integrity.input_index", f"{len(bad_input)} input members differ from index")
    # evidence member index
    index = run.get("archive_member_index", [])
    if len(index) != MEMBERS:
        fail("integrity.member_index", f"expected {MEMBERS} members, got {len(index)}")
    if set(m["path"] for m in index) != set(ev.names):
        fail("integrity.member_index", "member index path set != archive member set")
    return out


def audit_evidence_members(ev: Archive, run: dict, inp: Archive) -> dict:
    """Hash every sealed member once, and verify completion/run state/case index."""
    index = {m["path"]: m for m in run.get("archive_member_index", [])}
    member_hashes = {}
    mismatches = []
    for name in ev.names:
        payload = ev.raw(name)
        digest = sha256_bytes(payload)
        member_hashes[name] = {"bytes": len(payload), "sha256": digest}
        declared = index.get(name)
        if declared is None:
            mismatches.append({"path": name, "problem": "missing_from_index"})
        elif declared["sha256"] != digest or declared["bytes"] != len(payload):
            mismatches.append({"path": name, "problem": "sha_or_bytes_mismatch"})
    if mismatches:
        fail("integrity.member_hashes", f"{len(mismatches)} sealed members differ from index")
    completion = ev.json("completion_manifest.json")
    case_index = ev.json("reports/case_index.json")
    results = ev.json("reports/results.json")
    run_state = ev.json("run_state.json")
    complete_state = ev.json("run_state_complete.json")
    checks = {
        "member_count": len(member_hashes),
        "completion_case_count": completion.get("case_count"),
        "case_index_entries": len(case_index),
        "case_index_sha256": sha256_bytes(ev.raw("reports/case_index.json")),
        "completion_case_index_sha256": completion.get("case_index_sha256"),
        "run_state": run_state,
        "run_state_complete": complete_state,
        "results_case_count": results.get("case_count"),
        "results_scenario_counts": results.get("scenario_case_counts"),
        "record_results": len(results.get("record_results", [])),
    }
    problems = []
    if len(member_hashes) != MEMBERS:
        problems.append(f"member count {len(member_hashes)} != {MEMBERS}")
    if completion.get("case_count") != 44:
        problems.append("completion manifest case_count != 44")
    if len(case_index) != 44:
        problems.append("case index entries != 44")
    if completion.get("case_index_sha256") != checks["case_index_sha256"]:
        problems.append("completion case_index sha mismatch")
    if complete_state.get("state") != "COMPLETE" or complete_state.get("case_count") != 44:
        problems.append("run_state_complete not COMPLETE/44")
    if results.get("case_count") != 44:
        problems.append("results case_count != 44")
    if results.get("scenario_case_counts") != {"primary20": 20, "row_clock_all24_far_only": 24}:
        problems.append("results scenario counts differ")
    if len(results.get("record_results", [])) != 44:
        problems.append("record_results != 44")
    # every case in the completion manifest must match the member index
    comp_cases = completion.get("case_members", [])
    if len(comp_cases) != 44:
        problems.append("completion case_members != 44")
    bad_cases = []
    for entry in comp_cases:
        for key in ("arrays_path", "metadata_path"):
            path = entry[key]
            declared = index.get(path)
            actual = member_hashes.get(path)
            if declared is None or actual is None or declared["sha256"] != actual["sha256"]:
                bad_cases.append(path)
    if bad_cases:
        problems.append(f"{len(bad_cases)} completion case members differ from sealed bytes")
    # case index entries agree with the index
    for entry in case_index:
        for prefix, suffix in (("arrays", "npz"), ("metadata", "json")):
            path = entry[f"{prefix}_path"]
            actual = member_hashes.get(path)
            if actual is None or actual["sha256"] != entry[f"{prefix}_sha256"]:
                problems.append(f"case_index {path} mismatch")
    # progress files are one per case with the same keys
    index_keys = {entry["case_key"] for entry in case_index}
    progress = [name for name in member_hashes if name.startswith("progress/")]
    expected_progress = {f"progress/{i:04d}.json" for i in range(1, 45)}
    if set(progress) != expected_progress:
        problems.append("progress files are not exactly 0001..0044")
    progress_keys = set()
    progress_unresolved = []
    for name in sorted(progress):
        state = ev.json(name)
        last = state.get("last_case")
        if last in index_keys:
            progress_keys.add(last)
        else:
            progress_unresolved.append(name)
    if progress_keys != index_keys or progress_unresolved:
        problems.append(f"progress case keys differ from case index keys "
                        f"({len(progress_keys)} resolved, {len(progress_unresolved)} unresolved)")
    for problem in problems:
        fail("integrity.completion", problem)
    checks["problems"] = problems
    checks["member_mismatches"] = mismatches[:5]
    checks["member_hashes"] = member_hashes
    return checks


# --------------------------------------------------------------------- case audit
MDIFF_REGRESSION = (
    ("finite_unequal", [1.0, 2.0], [1.0, 3.0], 1.0),
    ("finite_equal", [1.0, 2.0], [1.0, 2.0], 0.0),
    ("matching_nan_plus_unequal_finite", [np.nan, 1.0], [np.nan, 3.0], 2.0),
    ("nan_placement_mismatch", [1.0, np.nan], [np.nan, 1.0], float("inf")),
    ("nan_vs_finite", [np.nan, 1.0], [0.0, 1.0], float("inf")),
    ("shape_mismatch", [1.0, 2.0], [1.0, 2.0, 3.0], float("inf")),
    ("empty", [], [], 0.0),
    ("both_all_nan", [np.nan, np.nan], [np.nan, np.nan], 0.0),
    ("infinity_rejected", [np.inf, 1.0], [np.inf, 1.0], float("inf")),
    ("finite_vs_inf", [1.0, 2.0], [1.0, np.inf], float("inf")),
)


def mdiff_regression() -> list[dict]:
    """Permanent deterministic regression for the maximum-difference helper."""
    results = []
    for name, left, right, expected in MDIFF_REGRESSION:
        got = _mdiff(left, right)
        if math.isinf(expected):
            ok = math.isinf(got)
        else:
            ok = (got == expected)
        results.append({"case": name, "got": got, "expected": expected, "ok": bool(ok)})
    return results


def _mdiff(a: np.ndarray, b: np.ndarray) -> float:
    """Maximum absolute difference with explicit NaN/inf semantics.

    Matching NaNs are ignored (both sides unsupported).  Any NaN placement
    mismatch, shape mismatch, or unexpected infinity returns ``inf`` so it can
    never pass as equality.  Finite pairs are ALWAYS measured; a previous
    version masked every finite pair to zero (``np.isnan(a) == np.isnan(b)`` is
    True for two finite values) and is preserved under audit_history/.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    nan_a = np.isnan(a)
    nan_b = np.isnan(b)
    if np.any(nan_a ^ nan_b):
        return float("inf")
    valid = ~(nan_a & nan_b)
    if not valid.any():
        return 0.0
    av = a[valid]
    bv = b[valid]
    if not (np.isfinite(av).all() and np.isfinite(bv).all()):
        return float("inf")
    return float(np.max(np.abs(av - bv))) if av.size else 0.0


def _status_equal(a: dict, b: dict) -> bool:
    return a.get("status") == b.get("status")


def _window_metrics(arrays: dict, names: list[str], channel_fits: list[dict],
                    arm_names: tuple[str, ...], pred_key: str, truth_key: str,
                    mask_key: str, minimum: int) -> dict:
    truth = np.asarray(arrays[truth_key], dtype=np.float64)
    valid = np.asarray(arrays[mask_key], dtype=bool)
    predictions = np.asarray(arrays[pred_key], dtype=np.float64)
    counts = valid.sum(axis=0)
    per_channel: dict[str, dict] = {name: {} for name in names}
    unsupported_nan_arm_channels = 0
    nonfinite_on_valid = 0
    for arm_index, arm in enumerate(arm_names):
        fitted = np.asarray([channel_fits[c].get(arm, {}).get("status") == "fitted"
                             for c in range(len(names))], dtype=bool)
        block = predictions[arm_index]
        with np.errstate(invalid="ignore", over="ignore"):
            finite_ok = np.isfinite(block) | ~valid
            bad = fitted & ~finite_ok.all(axis=0)
            error = block - truth
            squared = np.where(valid, error * error, 0.0)
            absolute = np.where(valid, np.abs(error), 0.0)
            sums_sq = squared.sum(axis=0)
            sums_ab = absolute.sum(axis=0)
        nonfinite_on_valid += int(bad.sum())
        for channel in range(len(names)):
            fit = channel_fits[channel].get(arm, {})
            status = fit.get("status")
            count = int(counts[channel])
            if status != "fitted":
                per_channel[names[channel]][arm] = {
                    "status": status if status else "missing_fit_record",
                    "reason": fit.get("reason", "fit_status_missing"),
                    "valid_frames": count, "mse": None, "mae": None}
                if not np.isfinite(block[:, channel]).any():
                    unsupported_nan_arm_channels += 1
                continue
            if bad[channel]:
                per_channel[names[channel]][arm] = {
                    "status": "unscorable_numerical_failure",
                    "reason": "nonfinite_prediction_on_valid_truth_frames",
                    "valid_frames": count, "mse": None, "mae": None}
                continue
            if count < minimum:
                per_channel[names[channel]][arm] = {
                    "status": "insufficient_assessment_support",
                    "reason": "valid_target_frames_below_minimum",
                    "valid_frames": count, "mse": None, "mae": None}
                continue
            per_channel[names[channel]][arm] = {
                "status": "scored", "valid_frames": count,
                "mse": float(sums_sq[channel] / count),
                "mae": float(sums_ab[channel] / count)}
    matched = [channel for channel in range(len(names))
               if all(per_channel[names[channel]][arm]["status"] == "scored" for arm in arm_names)]
    return {"per_channel": per_channel, "matched": matched,
            "unsupported_nan_arm_channels": unsupported_nan_arm_channels,
            "nonfinite_on_valid": nonfinite_on_valid}


def _group_block(names: list[str], per_channel: dict, matched: list[int],
                 group_members: dict, expected: dict, arm_names: tuple[str, ...]) -> dict:
    groups = {}
    for group, members in group_members.items():
        indices = [index for index in matched if names[index] in members]
        observed = sum(1 for name in names if name in members)
        arms = {}
        if not indices:
            for arm in arm_names:
                arms[arm] = {"status": "undefined_no_matched_channels",
                             "mse": None, "mae": None, "matched_channels": 0}
        else:
            for arm in arm_names:
                losses = [per_channel[names[index]][arm] for index in indices]
                arms[arm] = {"status": "scored",
                             "mse": float(np.mean([item["mse"] for item in losses])),
                             "mae": float(np.mean([item["mae"] for item in losses])),
                             "matched_channels": len(indices)}
        groups[group] = {"expected_channels": expected[group],
                         "observed_channels": observed,
                         "matched_channels": len(indices),
                         "coverage_fraction_of_expected": (len(indices) / expected[group]
                                                           if expected[group] else None),
                         "arms": arms}
    return groups


def _recency_block(arrays: dict, names: list[str], channel_fits: list[dict],
                   group_members: dict, expected: dict, minimum: int) -> dict:
    truth = np.asarray(arrays["truth_far"], dtype=np.float64)
    valid = np.asarray(arrays["valid_far"], dtype=bool)
    early_pred = np.asarray(arrays["pred_early_far"], dtype=np.float64)
    recent_pred = np.asarray(arrays["pred_recent_far"], dtype=np.float64)
    index = {arm: PRIMARY_ARMS.index(arm) for arm in RECENCY_ARMS}
    counts = valid.sum(axis=0)
    per_channel: dict[str, dict] = {}
    matched: list[int] = []
    with np.errstate(invalid="ignore", over="ignore"):
        early_sq = {arm: np.where(valid, (early_pred[index[arm]] - truth) ** 2, 0.0)
                    for arm in RECENCY_ARMS}
        early_ab = {arm: np.where(valid, np.abs(early_pred[index[arm]] - truth), 0.0)
                    for arm in RECENCY_ARMS}
        recent_sq = {arm: np.where(valid, (recent_pred[index[arm]] - truth) ** 2, 0.0)
                     for arm in RECENCY_ARMS}
        recent_ab = {arm: np.where(valid, np.abs(recent_pred[index[arm]] - truth), 0.0)
                     for arm in RECENCY_ARMS}
        early_finite = {arm: (np.isfinite(early_pred[index[arm]]) | ~valid).all(axis=0)
                        for arm in RECENCY_ARMS}
        recent_finite = {arm: (np.isfinite(recent_pred[index[arm]]) | ~valid).all(axis=0)
                         for arm in RECENCY_ARMS}
    for channel, name in enumerate(names):
        count = int(counts[channel])
        early_fits = channel_fits[channel].get("early", {})
        recent_fits = channel_fits[channel].get("recent", {})
        missing = [arm for arm in RECENCY_ARMS
                   if early_fits.get(arm, {}).get("status") != "fitted"
                   or recent_fits.get(arm, {}).get("status") != "fitted"]
        entry = {"valid_frames_same_far_truth": count,
                 "early_fit_status": {arm: early_fits.get(arm, {}).get("status")
                                      for arm in RECENCY_ARMS},
                 "recent_fit_status": {arm: recent_fits.get(arm, {}).get("status")
                                       for arm in RECENCY_ARMS}}
        if missing:
            entry["status"] = "unestimable"
            entry["early"] = {arm: {"mse": None, "mae": None} for arm in RECENCY_ARMS}
            entry["recent"] = {arm: {"mse": None, "mae": None} for arm in RECENCY_ARMS}
            per_channel[name] = entry
            continue
        bad = [arm for arm in RECENCY_ARMS
               if not (early_finite[arm][channel] and recent_finite[arm][channel])]
        if bad:
            entry["status"] = "unscorable_numerical_failure"
            entry["reason"] = "nonfinite_prediction_on_valid_truth_frames:" + ",".join(bad)
            entry["early"] = {arm: {"mse": None, "mae": None} for arm in RECENCY_ARMS}
            entry["recent"] = {arm: {"mse": None, "mae": None} for arm in RECENCY_ARMS}
            per_channel[name] = entry
            continue
        ok = count >= minimum
        entry["status"] = "paired_scored" if ok else "insufficient_assessment_support"
        entry["early"], entry["recent"] = {}, {}
        for arm in RECENCY_ARMS:
            if ok:
                entry["early"][arm] = {"mse": float(early_sq[arm][:, channel].sum() / count),
                                       "mae": float(early_ab[arm][:, channel].sum() / count)}
                entry["recent"][arm] = {"mse": float(recent_sq[arm][:, channel].sum() / count),
                                        "mae": float(recent_ab[arm][:, channel].sum() / count)}
            else:
                entry["early"][arm] = {"mse": None, "mae": None}
                entry["recent"][arm] = {"mse": None, "mae": None}
        if entry["status"] == "paired_scored":
            matched.append(channel)
        per_channel[name] = entry
    groups = {}
    for group, members in group_members.items():
        indices = [idx for idx in matched if names[idx] in members]
        arms = {}
        for arm in RECENCY_ARMS:
            if not indices:
                arms[arm] = {"status": "undefined_no_jointly_matched_channels",
                             "matched_channels": 0,
                             "early": {"mse": None, "mae": None},
                             "recent": {"mse": None, "mae": None}}
                continue
            arms[arm] = {"status": "scored", "matched_channels": len(indices),
                         "early": {metric: float(np.mean([per_channel[names[idx]]["early"][arm][metric]
                                                          for idx in indices]))
                                   for metric in ("mse", "mae")},
                         "recent": {metric: float(np.mean([per_channel[names[idx]]["recent"][arm][metric]
                                                           for idx in indices]))
                                    for metric in ("mse", "mae")}}
        groups[group] = {"expected_channels": expected[group],
                         "observed_channels": sum(1 for name in names if name in members),
                         "matched_channels": len(indices),
                         "coverage_fraction_of_expected": (len(indices) / expected[group]
                                                           if expected[group] else None),
                         "valid_far_frames_min_max": ([min(int(valid[:, i].sum()) for i in indices),
                                                       max(int(valid[:, i].sum()) for i in indices)]
                                                      if indices else None),
                         "arms": arms}
    return {"status": "paired_far_common_support", "matched": matched,
            "per_channel": per_channel, "groups": groups}


def audit_case(ev: Archive, inp: Archive, meta: dict, arrays: dict, target_row: dict,
               cache: dict, dataset: dict, source_protocol: dict, ds_manifest: dict,
               cohort_ids: list[str], primary: bool) -> dict:
    scenario = meta["scenario"]
    sample_id = str(meta["sample_id"])
    names = [str(x) for x in arrays["names"]]
    out: dict = {"case_key": f"{scenario}/sample_{sample_id}", "scenario": scenario,
                 "sample_id": sample_id, "animal": str(meta["animal"]),
                 "anesthesia": int(meta["anesthesia"]), "checks": [], "maxdiffs": {},
                 "counts": {}}

    def check(name: str, value: bool, detail: str = "") -> None:
        out["checks"].append({"name": name, "ok": bool(value), "detail": detail})
        if not value:
            fail(f"case.{name}", f"{out['case_key']}: {detail}")

    # ---- metadata
    check("schema", meta.get("schema") == "toyoshima_gain_kernel_record_case_v1")
    check("scenario_consistency", meta.get("scenario") == scenario)
    check("sample_id_string", isinstance(meta.get("sample_id"), str) and meta["sample_id"] == sample_id)
    check("animal_string", isinstance(meta.get("animal"), str), repr(meta.get("animal")))
    check("anesthesia_int", isinstance(meta.get("anesthesia"), int)
          and not isinstance(meta.get("anesthesia"), bool))
    check("manifest_sample", str(target_row["sample_id"]) == sample_id)
    check("manifest_animal", str(target_row["animal"]) == str(meta["animal"]))
    check("manifest_anesthesia", int(target_row["anesthesia"]) == int(meta["anesthesia"]))
    for key in ("fps", "first_frame", "half_period_frames", "frames"):
        check(f"manifest_{key}", float(meta[key]) == float(target_row[key]),
              f"{meta[key]} vs {target_row[key]}")
    n_cycles = complete_cycles(target_row)
    check("complete_cycles", int(meta["complete_cycles_N"]) == n_cycles,
          f"{meta['complete_cycles_N']} vs {n_cycles}")
    check("cycles_minimum", n_cycles >= (10 if primary else 5), f"N={n_cycles}")
    windows = cycle_windows(target_row, n_cycles, primary)
    declared_windows = meta.get("windows_frame_indices_halfopen", {})
    alias = {"guard": "guard_1"}
    expected_windows = dict(windows)
    if n_cycles >= 10:
        expected_windows.update(cycle_windows(target_row, n_cycles, True))
    for declared_name, bounds in declared_windows.items():
        if declared_name == "N":
            continue
        name = alias.get(declared_name, declared_name)
        if name not in expected_windows:
            check(f"window.{declared_name}", False, f"undeclared window {name}")
            continue
        check(f"window.{name}", bounds == expected_windows[name],
              f"{bounds} vs {expected_windows[name]}")
    for name in windows:
        if name == "guard_1":
            present = "guard_1" in declared_windows or "guard" in declared_windows
        else:
            present = name in declared_windows
        check(f"window.{name}.declared", present,
              f"required window missing from metadata: {name}")
    check("window.N", int(declared_windows.get("N", -1)) == n_cycles)
    flat = sorted(windows.values())
    disjoint = all(flat[i][1] <= flat[i + 1][0] for i in range(len(flat) - 1))
    inside = all(0 <= lo < hi <= int(meta["frames"]) for lo, hi in flat)
    check("windows_disjoint", disjoint)
    check("windows_inside_record", inside)

    # ---- snapshots and normalization
    check("names_equal", names == [str(x) for x in dataset["names"]] == [str(x) for x in cache["names"]])
    recomputed_mean, recomputed_scale = prefix_normalization(dataset["calcium"], target_row)
    mean_diff = _mdiff(recomputed_mean, arrays["calibration_mean"])
    scale_diff = _mdiff(recomputed_scale, arrays["calibration_scale"])
    out["maxdiffs"]["calibration_mean"] = mean_diff
    out["maxdiffs"]["calibration_scale"] = scale_diff
    check("prefix_mean", mean_diff <= TOL_PREFIX, f"maxdiff {mean_diff}")
    check("prefix_scale", scale_diff <= TOL_PREFIX, f"maxdiff {scale_diff}")
    cache_mean_diff = _mdiff(cache["calibration_mean"], arrays["calibration_mean"])
    cache_scale_diff = _mdiff(cache["calibration_scale"], arrays["calibration_scale"])
    out["maxdiffs"]["cache_prefix_mean"] = cache_mean_diff
    out["maxdiffs"]["cache_prefix_scale"] = cache_scale_diff
    check("cache_prefix", cache_mean_diff <= TOL_PREFIX and cache_scale_diff <= TOL_PREFIX)
    normalized = normalize(dataset["calcium"], arrays["calibration_mean"], arrays["calibration_scale"])
    known = known_series(target_row)

    # ---- truth / known / masks / frames for every window
    window_specs = [("cal_early", "early_calibration", "truth_cal_early", "known_cal_early")]
    if primary:
        window_specs += [("cal_recent", "recent_calibration", "truth_cal_recent", "known_cal_recent"),
                         ("near", "near_assessment", "truth_near", "known_near")]
    window_specs += [("far", "far_assessment", "truth_far", "known_far")]
    for tag, window_name, truth_key, known_key in window_specs:
        lo, hi = windows[window_name]
        frames_key = f"{tag}_frames"
        frames = np.asarray(arrays[frames_key])
        frames_ok = np.array_equal(frames, np.arange(lo, hi))
        check(f"frames.{tag}", frames_ok, f"{frames[:2]}..{frames[-2:]} vs [{lo},{hi})")
        truth_diff = _mdiff(arrays[truth_key], normalized[lo:hi])
        known_diff = _mdiff(arrays[known_key], known[lo:hi])
        out["maxdiffs"][f"truth_{tag}"] = truth_diff
        out["maxdiffs"][f"known_{tag}"] = known_diff
        check(f"truth.{tag}", truth_diff <= TOL_TRUTH, f"maxdiff {truth_diff}")
        check(f"known.{tag}", known_diff <= TOL_KNOWN, f"maxdiff {known_diff}")
        valid_truth_key = {"cal_early": "valid_truth_cal_early",
                           "cal_recent": "valid_truth_cal_recent",
                           "near": "valid_truth_near",
                           "far": "valid_truth_far"}[tag]
        valid_known_key = {"cal_early": "valid_known_cal_early",
                           "cal_recent": "valid_known_cal_recent",
                           "near": "valid_known_near",
                           "far": "valid_known_far"}[tag]
        check(f"valid_truth.{tag}",
              np.array_equal(np.asarray(arrays[valid_truth_key]), np.isfinite(arrays[truth_key])))
        check(f"valid_known.{tag}",
              np.array_equal(np.asarray(arrays[valid_known_key]),
                             np.isfinite(arrays[known_key]).all(axis=1)))

    # ---- donor / fit metadata
    channels = meta["channels"]
    expected = {"all_named": len(names), "prespecified_sensory": 4,
                "ASEL_only": 1, "ASER_only": 1}
    group_members = {
        "all_named": set(names),
        "prespecified_sensory": {n for n in SENSORY if n in names},
        "ASEL_only": {"ASEL"} if "ASEL" in names else set(),
        "ASER_only": {"ASER"} if "ASER" in names else set(),
    }
    donor_report = audit_donor_membership(meta, channels, names, ds_manifest, inp,
                                         cohort_ids, out["case_key"])
    out["donor_membership"] = donor_report["summary"]
    if donor_report["problems"]:
        for problem in donor_report["problems"][:20]:
            fail("case.donor_membership", f"{out['case_key']}: {problem}")
    # ---- primary windows
    primary_details = {}
    for entry in meta["metrics"].get("primary", []):
        cal, assess = entry["calibration"], entry["assessment"]
        pred_key = {"early": "pred_early_", "recent": "pred_recent_"}[cal] + assess
        truth_key = "truth_near" if assess == "near" else "truth_far"
        mask_key = "valid_near" if assess == "near" else "valid_far"
        fits = [channel["primary_fits"].get(cal, {}) for channel in channels]
        window = _window_metrics(arrays, names, fits, PRIMARY_ARMS, pred_key,
                                 truth_key, mask_key, MIN_ASSESS)
        recomputed_groups = _group_block(names, window["per_channel"], window["matched"],
                                         group_members, expected, PRIMARY_ARMS)
        # compare per-channel declarations
        channel_mismatch = 0
        metric_maxdiff = 0.0
        for name in names:
            declared = entry["per_channel"].get(name)
            mine = window["per_channel"][name]
            if declared is None:
                channel_mismatch += 1
                continue
            for arm in PRIMARY_ARMS:
                d, m = declared.get(arm, {}), mine.get(arm, {})
                if d.get("status") != m.get("status"):
                    channel_mismatch += 1
                    continue
                if m["status"] == "scored":
                    for metric in ("mse", "mae"):
                        metric_maxdiff = max(metric_maxdiff,
                                             abs(float(d[metric]) - float(m[metric])))
                    if int(d.get("valid_frames", -1)) != m["valid_frames"]:
                        channel_mismatch += 1
        group_mismatch = 0
        group_maxdiff = 0.0
        for group in GROUPS:
            dg = entry["groups"].get(group)
            mg = recomputed_groups[group]
            if dg is None:
                group_mismatch += 1
                continue
            for key in ("expected_channels", "observed_channels", "matched_channels"):
                if int(dg[key]) != int(mg[key]):
                    group_mismatch += 1
            if not close(float(dg["coverage_fraction_of_expected"]),
                         float(mg["coverage_fraction_of_expected"]), 1e-12):
                group_mismatch += 1
            for arm in PRIMARY_ARMS:
                da, ma = dg["arms"].get(arm, {}), mg["arms"][arm]
                if da.get("status") != ma.get("status"):
                    group_mismatch += 1
                    continue
                if ma["status"] == "scored":
                    for metric in ("mse", "mae"):
                        group_maxdiff = max(group_maxdiff, abs(float(da[metric]) - float(ma[metric])))
                    if int(da.get("matched_channels", -1)) != int(ma["matched_channels"]):
                        group_mismatch += 1
        matched_equal = (entry.get("matched_channel_names") == [names[i] for i in window["matched"]])
        coverage_equal = (entry.get("all_named_channel_coverage", {}).get("matched") == len(window["matched"]))
        check(f"primary.{cal}.{assess}.per_channel",
              channel_mismatch == 0, f"{channel_mismatch} channel/arm status or value mismatches")
        check(f"primary.{cal}.{assess}.metrics",
              metric_maxdiff <= TOL_METRIC_ABS, f"maxdiff {metric_maxdiff}")
        out["maxdiffs"][f"primary.{cal}.{assess}.metric"] = metric_maxdiff
        check(f"primary.{cal}.{assess}.groups", group_mismatch == 0, f"{group_mismatch} group mismatches")
        check(f"primary.{cal}.{assess}.group_metrics",
              group_maxdiff <= TOL_METRIC_ABS, f"maxdiff {group_maxdiff}")
        out["maxdiffs"][f"primary.{cal}.{assess}.group"] = group_maxdiff
        check(f"primary.{cal}.{assess}.matched", matched_equal and coverage_equal)
        check(f"primary.{cal}.{assess}.nonfinite_on_declared_valid", window["nonfinite_on_valid"] == 0,
              f"{window['nonfinite_on_valid']} fitted arm/channel blocks with nonfinite values")
        primary_details[f"primary/{cal}/{assess}"] = {
            "groups": {group: {"arms": {arm: {"mse": recomputed_groups[group]["arms"][arm]["mse"],
                                              "mae": recomputed_groups[group]["arms"][arm]["mae"],
                                              "status": recomputed_groups[group]["arms"][arm]["status"]}
                                       for arm in PRIMARY_ARMS},
                               "matched_channels": recomputed_groups[group]["matched_channels"],
                               "expected_channels": recomputed_groups[group]["expected_channels"],
                               "observed_channels": recomputed_groups[group]["observed_channels"],
                               "coverage_fraction_of_expected":
                                   recomputed_groups[group]["coverage_fraction_of_expected"]}
                       for group in GROUPS},
            "matched": len(window["matched"]),
            "unsupported_nan_arm_channels": window["unsupported_nan_arm_channels"],
        }
        out["counts"][f"primary.{cal}.{assess}.unsupported_all_nan_arm_channels"] = \
            window["unsupported_nan_arm_channels"]
        out["counts"][f"primary.{cal}.{assess}.scored_channels"] = len(window["matched"])

    # ---- secondary windows (trimmed arrays; never aligned to full truth)
    secondary_details = {}
    for entry in meta["metrics"].get("secondary", []):
        assess = entry["assessment"]
        partition = "near" if assess == "near" else "far"
        pred_key = "secondary_early_" + assess
        truth_key = f"s_{partition}_truth"
        mask_key = f"s_{partition}_valid"
        lo, hi = windows["early_calibration"] if False else windows[
            "near_assessment" if assess == "near" else "far_assessment"]
        batch = segment_examples(normalized, known, target_row, (lo, hi), SECONDARY_HORIZON_S)
        for key, value in (("origins", batch["origins"]), ("targets", batch["targets"]),
                           ("history", batch["history"]), ("truth", batch["truth"]),
                           ("common", batch["common"]), ("valid", batch["valid"])):
            stored = arrays[f"s_{partition}_{key}"]
            diff = _mdiff(stored, value) if stored.dtype.kind == "f" else (
                0.0 if np.array_equal(stored, value) else float("inf"))
            out["maxdiffs"][f"secondary.{partition}.{key}"] = diff
            check(f"secondary.{partition}.{key}", diff <= TOL_SEGMENT, f"maxdiff {diff}")
        check(f"secondary.{partition}.horizon",
              close(float(arrays[f"s_{partition}_realized_horizon_seconds"]),
                    batch["realized_horizon_seconds"], 1e-12),
              f"{arrays[f's_{partition}_realized_horizon_seconds']} vs {batch['realized_horizon_seconds']}")
        check(f"secondary.{partition}.lags",
              np.array_equal(arrays["s_history_lag_frames"], batch["lags"]))
        fits = [channel.get("secondary_fits", {}) for channel in channels]
        window = _window_metrics(arrays, names, fits, SECONDARY_ARMS, pred_key,
                                 truth_key, mask_key, MIN_ASSESS)
        recomputed_groups = _group_block(names, window["per_channel"], window["matched"],
                                         group_members, expected, SECONDARY_ARMS)
        channel_mismatch = 0
        metric_maxdiff = 0.0
        for name in names:
            declared = entry["per_channel"].get(name)
            mine = window["per_channel"][name]
            if declared is None:
                channel_mismatch += 1
                continue
            for arm in SECONDARY_ARMS:
                d, m = declared.get(arm, {}), mine.get(arm, {})
                if d.get("status") != m.get("status"):
                    channel_mismatch += 1
                    continue
                if m["status"] == "scored":
                    for metric in ("mse", "mae"):
                        metric_maxdiff = max(metric_maxdiff, abs(float(d[metric]) - float(m[metric])))
        group_mismatch = 0
        group_maxdiff = 0.0
        for group in GROUPS:
            dg, mg = entry["groups"].get(group), recomputed_groups[group]
            if dg is None:
                group_mismatch += 1
                continue
            for key in ("expected_channels", "observed_channels", "matched_channels"):
                if int(dg[key]) != int(mg[key]):
                    group_mismatch += 1
            for arm in SECONDARY_ARMS:
                da, ma = dg["arms"].get(arm, {}), mg["arms"][arm]
                if da.get("status") != ma.get("status"):
                    group_mismatch += 1
                    continue
                if ma["status"] == "scored":
                    for metric in ("mse", "mae"):
                        group_maxdiff = max(group_maxdiff, abs(float(da[metric]) - float(ma[metric])))
        check(f"secondary.{partition}.per_channel", channel_mismatch == 0,
              f"{channel_mismatch} mismatches")
        check(f"secondary.{partition}.metrics", metric_maxdiff <= TOL_METRIC_ABS,
              f"maxdiff {metric_maxdiff}")
        out["maxdiffs"][f"secondary.{partition}.metric"] = metric_maxdiff
        check(f"secondary.{partition}.groups", group_mismatch == 0, f"{group_mismatch} mismatches")
        check(f"secondary.{partition}.group_metrics", group_maxdiff <= TOL_METRIC_ABS,
              f"maxdiff {group_maxdiff}")
        check(f"secondary.{partition}.matched",
              entry.get("matched_channel_names") == [names[i] for i in window["matched"]])
        check(f"secondary.{partition}.nonfinite_on_declared_valid",
              window["nonfinite_on_valid"] == 0,
              f"{window['nonfinite_on_valid']} nonfinite blocks on declared valid support")
        secondary_details[f"secondary/early/{assess}"] = {
            "groups": {group: {"arms": {arm: {"mse": recomputed_groups[group]["arms"][arm]["mse"],
                                              "mae": recomputed_groups[group]["arms"][arm]["mae"],
                                              "status": recomputed_groups[group]["arms"][arm]["status"]}
                                       for arm in SECONDARY_ARMS},
                               "matched_channels": recomputed_groups[group]["matched_channels"],
                               "expected_channels": recomputed_groups[group]["expected_channels"],
                               "observed_channels": recomputed_groups[group]["observed_channels"],
                               "coverage_fraction_of_expected":
                                   recomputed_groups[group]["coverage_fraction_of_expected"]}
                       for group in GROUPS},
            "matched": len(window["matched"]),
            "trimmed_targets": int(batch["targets"].size),
        }
        out["counts"][f"secondary.{assess}.unsupported_all_nan_arm_channels"] = \
            window["unsupported_nan_arm_channels"]

    # ---- recency paired far (same truth/frames/common channels only)
    recency_rollup = None
    if primary:
        recency = meta["metrics"]["recency_paired_far"]
        window = _recency_block(arrays, names,
                                [channel["primary_fits"] for channel in channels],
                                group_members, expected, MIN_ASSESS)
        check("recency.status", recency.get("status") == window["status"])
        check("recency.matched", recency.get("matched_channel_names") ==
              [names[i] for i in window["matched"]])
        channel_mismatch = 0
        arm_maxdiff = 0.0
        for name in names:
            declared = recency.get("per_channel", {}).get(name)
            mine = window["per_channel"][name]
            if declared is None or declared.get("status") != mine["status"]:
                channel_mismatch += 1
                continue
            if mine["status"] == "paired_scored":
                for arm in RECENCY_ARMS:
                    for calibration in ("early", "recent"):
                        for metric in ("mse", "mae"):
                            arm_maxdiff = max(arm_maxdiff, abs(
                                float(declared[calibration][arm][metric])
                                - float(mine[calibration][arm][metric])))
                if int(declared["valid_frames_same_far_truth"]) != mine["valid_frames_same_far_truth"]:
                    channel_mismatch += 1
        check("recency.per_channel", channel_mismatch == 0, f"{channel_mismatch} mismatches")
        check("recency.metrics", arm_maxdiff <= TOL_METRIC_ABS, f"maxdiff {arm_maxdiff}")
        out["maxdiffs"]["recency"] = arm_maxdiff
        group_mismatch = 0
        group_maxdiff = 0.0
        for group in GROUPS:
            dg, mg = recency["groups"].get(group), window["groups"][group]
            if dg is None:
                group_mismatch += 1
                continue
            if int(dg["matched_channels"]) != int(mg["matched_channels"]):
                group_mismatch += 1
            if dg.get("valid_far_frames_min_max") != mg["valid_far_frames_min_max"]:
                group_mismatch += 1
            for arm in RECENCY_ARMS:
                da, ma = dg["arms"][arm], mg["arms"][arm]
                if da.get("status") != ma.get("status"):
                    group_mismatch += 1
                    continue
                if ma["status"] == "scored":
                    for calibration in ("early", "recent"):
                        for metric in ("mse", "mae"):
                            group_maxdiff = max(group_maxdiff, abs(
                                float(da[calibration][metric]) - float(ma[calibration][metric])))
                    if int(da.get("matched_channels", -1)) != int(ma["matched_channels"]):
                        group_mismatch += 1
        check("recency.groups", group_mismatch == 0, f"{group_mismatch} mismatches")
        check("recency.group_metrics", group_maxdiff <= TOL_METRIC_ABS, f"maxdiff {group_maxdiff}")
        # the joint channel set is the SAME for early and recent by construction:
        # one valid_far mask, one truth array, all five arms fitted in both calibrations.
        check("recency.one_shared_matched_set",
              set(window["matched"]).__len__() == len(window["matched"])
              and all(recency["per_channel"][names[c]]["status"] == "paired_scored"
                      for c in window["matched"]))
        nonfinite_early = sum(1 for channel in window["matched"]
                              for arm in RECENCY_ARMS
                              if not np.isfinite(arrays["pred_early_far"][PRIMARY_ARMS.index(arm)][
                                  arrays["valid_far"][:, channel], channel]).all())
        nonfinite_recent = sum(1 for channel in window["matched"]
                               for arm in RECENCY_ARMS
                               if not np.isfinite(arrays["pred_recent_far"][PRIMARY_ARMS.index(arm)][
                                   arrays["valid_far"][:, channel], channel]).all())
        check("recency.joint_finite_support", nonfinite_early == 0 and nonfinite_recent == 0,
              f"early {nonfinite_early}, recent {nonfinite_recent}")
        recency_rollup = {
            "groups": {group: {"arms": {arm: {"early": {"mse": window["groups"][group]["arms"][arm]["early"]["mse"],
                                                      "mae": window["groups"][group]["arms"][arm]["early"]["mae"]},
                                          "recent": {"mse": window["groups"][group]["arms"][arm]["recent"]["mse"],
                                                     "mae": window["groups"][group]["arms"][arm]["recent"]["mae"]},
                                          "status": window["groups"][group]["arms"][arm]["status"]}
                                       for arm in RECENCY_ARMS},
                               "matched_channels": window["groups"][group]["matched_channels"],
                               "expected_channels": window["groups"][group]["expected_channels"],
                               "observed_channels": window["groups"][group]["observed_channels"],
                               "valid_far_frames_min_max":
                                   window["groups"][group]["valid_far_frames_min_max"]}
                       for group in GROUPS},
            "matched_channel_names": [names[i] for i in window["matched"]],
            "status": window["status"],
        }
    # ---- literal ASEL/ASER descriptive extract
    extract = meta["metrics"].get("ASEL_ASER_descriptive", {})
    for label in ("ASEL", "ASER"):
        declared = extract.get(label, {})
        present = label in names
        check(f"asel_aser.{label}.present", bool(declared.get("present_in_target_record")) == present)
        if not present:
            check(f"asel_aser.{label}.absent_status", declared.get("status") == "absent_label")
            continue
        channel = names.index(label)
        check(f"asel_aser.{label}.channel_index", declared.get("target_record_channel_index") == channel)
        check(f"asel_aser.{label}.channel_case",
              declared.get("channel_case") == channels[channel])
        rows = declared.get("support_and_coverage", [])
        ok_rows = True
        for row in rows:
            if row["analysis"] == "primary_recency_paired_far":
                continue
            analysis = row["analysis"]
            cal, assess = row["calibration"], row["assessment"]
            ref = None
            for entry in meta["metrics"].get(analysis, []):
                if entry["calibration"] == cal and entry["assessment"] == assess:
                    ref = entry["per_channel"].get(label)
            if ref is None or row.get("per_arm") != ref:
                ok_rows = False
        check(f"asel_aser.{label}.rows", ok_rows)
    out["rollup"] = {"primary": primary_details, "secondary": secondary_details,
                     "recency": recency_rollup}
    return out


def audit_donor_membership(meta: dict, channels: list[dict], names: list[str],
                           ds_manifest: dict, inp: Archive, cohort_ids: list[str],
                           case_key: str) -> dict:
    """Validate every channel's donor list against actual snapshots (no fits)."""
    problems: list[str] = []
    target_animal = str(meta["animal"])
    target_anesthesia = int(meta["anesthesia"])
    all_records = ds_manifest["records"]
    excluded_all_strata = sorted([str(row["sample_id"]) for row in all_records
                                  if str(row["animal"]) == target_animal], key=int)
    cohort = set(cohort_ids)
    labels_by_sample = {sid: [str(x) for x in inp.cache(sid)["names"]] for sid in cohort_ids}
    rows_by_sample = {str(row["sample_id"]): row for row in all_records}
    checked_channels = 0
    donor_used = 0
    absent_labels = 0
    for channel in channels:
        source = channel.get("source", {})
        donors = source.get("donors", {})
        neuron = channel["literal_neuron"]
        checked_channels += 1
        if donors.get("target_anesthesia") != target_anesthesia:
            problems.append(f"{neuron}: target_anesthesia {donors.get('target_anesthesia')}")
        if donors.get("target_animal_excluded_record_ids_all_strata") != excluded_all_strata:
            problems.append(f"{neuron}: target exclusion {donors.get('target_animal_excluded_record_ids_all_strata')}"
                            f" != {excluded_all_strata}")
        candidates = donors.get("candidate_records", [])
        used = []
        for candidate in candidates:
            sid = str(candidate["sample_id"])
            row = rows_by_sample[sid]
            if sid not in cohort:
                problems.append(f"{neuron}: candidate {sid} outside scenario cohort")
            if int(row["anesthesia"]) != target_anesthesia:
                problems.append(f"{neuron}: candidate {sid} wrong anesthesia {row['anesthesia']}")
            if str(row["animal"]) == target_animal:
                problems.append(f"{neuron}: target animal record {sid} used as donor")
            cache = inp.cache(sid)
            labels = labels_by_sample[sid]
            if neuron not in labels:
                if candidate["status"] != "channel_absent":
                    problems.append(f"{neuron}: absent in {sid} but status {candidate['status']}")
                if int(candidate.get("count", -1)) != 0:
                    problems.append(f"{neuron}: absent in {sid} but count {candidate.get('count')}")
                absent_labels += 1
            else:
                index = labels.index(neuron)
                count = int(cache["count_10"][index])
                if int(candidate.get("count", -1)) != count:
                    problems.append(f"{neuron}: {sid} count {candidate.get('count')} != cache {count}")
                expected_status = "used" if count >= MIN_SOURCE else "below_source_minimum"
                if candidate["status"] != expected_status:
                    problems.append(f"{neuron}: {sid} status {candidate['status']} != {expected_status}")
            if candidate["status"] == "used":
                used.append((sid, str(row["animal"])))
        donor_used += len(used)
        used_ids = [sid for sid, _ in used]
        if donors.get("used_source_record_ids") != used_ids:
            problems.append(f"{neuron}: used ids {donors.get('used_source_record_ids')} != {used_ids}")
        animals = {}
        for sid, animal in used:
            animals.setdefault(animal, []).append(sid)
        declared_animals = donors.get("donor_animals", [])
        declared_map = {str(entry["animal"]): [str(x) for x in entry["sample_ids"]]
                        for entry in declared_animals}
        if declared_map != animals:
            problems.append(f"{neuron}: donor animal grouping {declared_map} != {animals}")
        if int(donors.get("donor_animal_count", -1)) != len(animals):
            problems.append(f"{neuron}: donor_animal_count {donors.get('donor_animal_count')} != {len(animals)}")
        if len(animals) >= 3:
            if donors.get("status") != "supported":
                problems.append(f"{neuron}: >=3 donor animals but status {donors.get('status')}")
        else:
            if donors.get("status") != "fewer_than_3_donor_animals":
                problems.append(f"{neuron}: <3 donor animals but status {donors.get('status')}")
        for entry in declared_animals:
            for sid, count in zip(entry["sample_ids"], entry["record_counts"]):
                labels = labels_by_sample[str(sid)]
                if neuron in labels and int(count) < MIN_SOURCE:
                    problems.append(f"{neuron}: used record {sid} count {count} < {MIN_SOURCE}")
        if source.get("input_source_status") not in ("fitted", "unsupported_donors"):
            problems.append(f"{neuron}: input source status {source.get('input_source_status')}")
    return {"summary": {"channels_checked": checked_channels,
                        "donor_record_uses": donor_used,
                        "absent_label_candidates": absent_labels,
                        "problems": len(problems)},
            "problems": problems}


# --------------------------------------------------------------------- deep audit
def load_record(inp: Archive, sample_id: str) -> tuple[dict, dict]:
    return inp.dataset(sample_id), inp.cache(sample_id)


def source_target_rows(row: dict, cache: dict) -> dict:
    fps = float(row["fps"])
    n_cycles = complete_cycles(row)
    train_cycles = int(np.floor(2 * n_cycles / 3))
    train_end = int(np.floor(float(row["first_frame"]) + train_cycles * 2.0 * float(row["half_period_frames"])))
    first = int(np.floor(float(row["first_frame"])))
    lags = np.rint(np.asarray(HISTORY_LAGS_S) * fps).astype(np.int64)
    ahead = max(1, int(np.rint(SECONDARY_HORIZON_S * fps)))
    origins = np.arange(first + int(lags.max()), train_end - ahead, dtype=np.int64)
    targets = origins + ahead
    return {"n_cycles": n_cycles, "train_cycles": train_cycles, "train_end": train_end,
            "origins": origins, "targets": targets, "lags": lags, "ahead": ahead}


def compare_vector(fit_value, declared_value, tol, label, report, key) -> None:
    a = np.asarray(fit_value, dtype=np.float64).ravel()
    b = np.asarray(declared_value, dtype=np.float64).ravel()
    if a.shape != b.shape:
        report["ok"] = False
        report["problems"].append(f"{key}: shape {a.shape} vs {b.shape}")
        return
    diff = _mdiff(a, b)
    report["maxdiff"][key] = max(report["maxdiff"].get(key, 0.0), diff)
    if not diff <= tol:
        report["ok"] = False
        report["problems"].append(f"{key}: maxdiff {diff} > {tol} ({label})")


def deep_neuron_case(ev: Archive, inp: Archive, meta: dict, arrays: dict, label: str,
                     ds_manifest: dict, cohort_ids: list[str], plan_fact: dict | None) -> dict:
    scenario = meta["scenario"]
    sample_id = str(meta["sample_id"])
    target_row = row_from_manifest(ds_manifest, sample_id)
    cache = inp.cache(sample_id)
    dataset = inp.dataset(sample_id)
    names = [str(x) for x in dataset["names"]]
    channel = names.index(label)
    report = {"case_key": f"{scenario}/sample_{sample_id}", "label": label,
              "channel_index": channel, "ok": True, "problems": [],
              "maxdiff": {}, "donor": {}, "evaluated": {}}
    # -------- independent donor pool from snapshots
    target_animal = str(meta["animal"])
    anesthesia = int(meta["anesthesia"])
    pool = []
    for sid in cohort_ids:
        row = row_from_manifest(ds_manifest, sid)
        if int(row["anesthesia"]) != anesthesia:
            continue
        if str(row["animal"]) == target_animal:
            continue
        donor_cache = inp.cache(sid)
        labels = [str(x) for x in donor_cache["names"]]
        if label not in labels:
            continue
        index = labels.index(label)
        count = int(donor_cache["count_10"][index])
        if count < MIN_SOURCE:
            continue
        pool.append({"sample_id": sid, "animal": str(row["animal"]), "row": row,
                     "cache": donor_cache, "index": index, "count": count})
    animals = sorted({entry["animal"] for entry in pool}, key=int)
    records_in_animal = {animal: sum(1 for entry in pool if entry["animal"] == animal)
                         for animal in animals}
    D = len(animals)
    report["donor"] = {"records": [entry["sample_id"] for entry in pool],
                       "animals": animals, "donor_animal_count": D,
                       "R": {animal: records_in_animal[animal] for animal in animals}}
    if D < 3:
        report["ok"] = False
        report["problems"].append(f"fewer than 3 donor animals ({D})")
    declared = meta["channels"][channel]["source"]["donors"]
    if [entry["sample_id"] for entry in pool] != [str(x) for x in declared.get("used_source_record_ids", [])]:
        report["ok"] = False
        report["problems"].append("independent donor records != declared used_source_record_ids")
    if D != int(declared.get("donor_animal_count", -1)):
        report["ok"] = False
        report["problems"].append("independent donor animal count != declared")
    declared_map = {str(entry["animal"]): [str(x) for x in entry["sample_ids"]]
                    for entry in declared.get("donor_animals", [])}
    mine_map = {}
    for entry in pool:
        mine_map.setdefault(entry["animal"], []).append(entry["sample_id"])
    if declared_map != mine_map:
        report["ok"] = False
        report["problems"].append(f"donor animal records {mine_map} != declared {declared_map}")
    if plan_fact is not None:
        if plan_fact.get("donor_records") is not None and \
                plan_fact["donor_records"] != [entry["sample_id"] for entry in pool]:
            report["ok"] = False
            report["problems"].append("plan donor records differ")
        if plan_fact.get("donor_animals") is not None and \
                plan_fact["donor_animals"] != animals:
            report["ok"] = False
            report["problems"].append("plan donor animals differ")
        if plan_fact.get("donor_animal_count") is not None and \
                plan_fact["donor_animal_count"] != D:
            report["ok"] = False
            report["problems"].append("plan donor animal count differs")
        r23 = plan_fact.get("R_animal23")
        if r23 is not None and records_in_animal.get("23", 0) != r23:
            report["ok"] = False
            report["problems"].append(f"R_animal23 {records_in_animal.get('23', 0)} != plan {r23}")
    # -------- rows from snapshots, weighted
    rows = []
    moment_checks = {"maxdiff_mx": 0.0, "maxdiff_my": 0.0, "maxdiff_cov": 0.0,
                     "maxdiff_cross": 0.0, "count_mismatch": 0}
    for entry in pool:
        row = entry["row"]
        data, donor_cache = inp.dataset(entry["sample_id"]), entry["cache"]
        target_index = entry["index"]
        donor_norm = normalize(data["calcium"], donor_cache["calibration_mean"],
                               donor_cache["calibration_scale"])
        donor_known = known_series(row)
        batch = source_target_rows(row, donor_cache)
        origins, targets = batch["origins"], batch["targets"]
        history = donor_norm[origins[:, None] - batch["lags"][None, :], target_index]
        y = donor_norm[targets, target_index]
        common = donor_known[targets]
        X23 = np.column_stack((history, common))
        valid = np.isfinite(X23).all(axis=1) & np.isfinite(y)
        n_valid = int(valid.sum())
        if n_valid != entry["count"]:
            moment_checks["count_mismatch"] += 1
            report["ok"] = False
            report["problems"].append(f"record {entry['sample_id']}: valid rows {n_valid} != cache count {entry['count']}")
        moment_checks["maxdiff_mx"] = max(moment_checks["maxdiff_mx"],
                                          _mdiff(X23[valid].mean(axis=0), donor_cache["mx_10"][target_index]))
        moment_checks["maxdiff_my"] = max(moment_checks["maxdiff_my"],
                                          abs(float(y[valid].mean()) - float(donor_cache["my_10"][target_index])))
        centered = X23[valid] - X23[valid].mean(axis=0)
        cov = centered.T @ centered / n_valid
        moment_checks["maxdiff_cov"] = max(moment_checks["maxdiff_cov"],
                                           _mdiff(cov, donor_cache["cov_10"][target_index]))
        cross = centered.T @ (y[valid] - y[valid].mean()) / n_valid
        moment_checks["maxdiff_cross"] = max(moment_checks["maxdiff_cross"],
                                             _mdiff(cross, donor_cache["cross_10"][target_index]))
        w = np.full(n_valid, 1.0 / (D * records_in_animal[entry["animal"]] * n_valid))
        rows.append({"sample_id": entry["sample_id"], "animal": entry["animal"],
                     "X23": X23[valid], "y": y[valid], "w": w,
                     "batch": batch, "norm": donor_norm, "known": donor_known,
                     "row": row, "cache": donor_cache})
    report["moment_checks"] = moment_checks
    for name, value in moment_checks.items():
        if name.startswith("maxdiff") and value > 1e-9:
            report["ok"] = False
            report["problems"].append(f"{name} = {value}")
        if name == "count_mismatch" and value:
            report["ok"] = False
    X = np.vstack([row["X23"] for row in rows])
    y = np.concatenate([row["y"] for row in rows])
    w = np.concatenate([row["w"] for row in rows])
    if not close(float(w.sum()), 1.0, 1e-12):
        report["problems"].append(f"row weights sum {w.sum()}")
        report["ok"] = False
    families = {
        "input": np.arange(6, 12, dtype=np.int64),
        "phase": np.asarray([6, 17, 18, 19, 20, 21, 22], dtype=np.int64),
        "joint": np.arange(0, 12, dtype=np.int64),
    }
    fits = {}
    for family, columns in families.items():
        fit = weighted_lstsq(X[:, columns], y, w)
        fits[family] = fit
        declared_beta = arrays[f"src_{family}_beta"][channel]
        declared_scale = arrays[f"src_{family}_scale"][channel]
        declared_intercept = arrays[f"src_{family}_intercept"][channel]
        subset = X[:, columns]
        mean_w = w @ subset
        centered_w = subset - mean_w
        sd_w = np.sqrt(w @ (centered_w * centered_w))
        sd_w = np.where(sd_w > 1e-12, sd_w, 1.0)
        fit["sd"] = sd_w
        compare_vector(fit["coefficient"], declared_beta, TOL_PARAM_ABS,
                       f"src_{family}_beta", report, f"src_{family}_beta")
        compare_vector(sd_w, declared_scale, TOL_PARAM_ABS, f"src_{family}_scale",
                       report, f"src_{family}_scale")
        compare_vector([fit["intercept"]], [declared_intercept], TOL_PARAM_ABS,
                       f"src_{family}_intercept", report, f"src_{family}_intercept")
    # -------- calibration + predictions
    normalized = normalize(dataset["calcium"], cache["calibration_mean"], cache["calibration_scale"])
    known = known_series(target_row)
    n_cycles = complete_cycles(target_row)
    windows = cycle_windows(target_row, n_cycles, scenario == "primary20")
    input_beta = fits["input"]["coefficient"]
    input_intercept = fits["input"]["intercept"]
    phase_beta = fits["phase"]["coefficient"]
    phase_intercept = fits["phase"]["intercept"]
    joint_beta = fits["joint"]["coefficient"]
    joint_intercept = fits["joint"]["intercept"]
    declared_fits = meta["channels"][channel]["primary_fits"]
    pred_keys = ({"early_near": ("early", "near"), "early_far": ("early", "far"),
                  "recent_far": ("recent", "far")} if scenario == "primary20"
                 else {"early_far": ("early", "far")})
    evaluated = {}
    for pred_key, (cal_name, assess_name) in pred_keys.items():
        if cal_name == "early":
            cal_frames = list(range(*windows["early_calibration"]))
        else:
            cal_frames = list(range(*windows["recent_calibration"]))
        cal_frames = np.asarray(cal_frames)
        assess_frames = np.asarray(list(range(*windows["assessment" if False else
                                                    ("near_assessment" if assess_name == "near"
                                                     else "far_assessment")])))
        y_cal = normalized[cal_frames, channel]
        common_cal = known[cal_frames]
        drift = common_cal[:, 0]
        U = common_cal[:, 1:6]
        phase = common_cal[:, 11:17]
        base = input_intercept + drift * input_beta[0]
        component = U @ input_beta[1:]
        shared = base + component
        pbase = phase_intercept + drift * phase_beta[0]
        p = phase @ phase_beta[1:]
        phase_readout = pbase + p

        def local_fit(name, columns):
            fit = calibration_solve(y_cal - (phase_readout if name == "phase" else shared), columns)
            return fit

        arm_fits = {"shared_input_only": {"status": "fitted", "reason": ""},
                    "offset_only": local_fit("shared", []),
                    "input_gain_primary": local_fit("shared", [component]),
                    "drift_nuisance_control": local_fit("shared", [drift]),
                    "phase_template_control": local_fit("phase", [p]),
                    "five_coefficient_flexibility_reference": local_fit("shared", [U[:, j] for j in range(5)])}
        declared_cal = declared_fits[cal_name]
        for arm in PRIMARY_ARMS:
            mine, theirs = arm_fits[arm], declared_cal[arm]
            if mine["status"] != theirs.get("status"):
                report["ok"] = False
                report["problems"].append(f"{pred_key}.{arm}: status {mine['status']} vs {theirs.get('status')}")
                continue
            if mine["status"] != "fitted":
                continue
            if arm == "shared_input_only":
                continue
            compare_vector([mine["intercept_original"]], [theirs["intercept_original"]],
                           TOL_PARAM_ABS, f"{pred_key}.{arm}.intercept", report,
                           f"{pred_key}.{arm}.intercept")
            compare_vector([mine["intercept_centered"]], [theirs["intercept_centered"]],
                           TOL_PARAM_ABS, f"{pred_key}.{arm}.centered", report,
                           f"{pred_key}.{arm}.centered")
            if arm == "input_gain_primary":
                compare_vector(mine["coefficients"], [theirs["delta_g"]], TOL_PARAM_ABS,
                               f"{pred_key}.delta_g", report, f"{pred_key}.delta_g")
            elif arm == "phase_template_control":
                compare_vector(mine["coefficients"], [theirs["delta_p"]], TOL_PARAM_ABS,
                               f"{pred_key}.delta_p", report, f"{pred_key}.delta_p")
            elif arm == "drift_nuisance_control":
                compare_vector(mine["coefficients"], [theirs["delta_d"]], TOL_PARAM_ABS,
                               f"{pred_key}.delta_d", report, f"{pred_key}.delta_d")
            elif arm == "five_coefficient_flexibility_reference":
                compare_vector(mine["coefficients"], theirs["delta_beta"], TOL_PARAM_ABS,
                               f"{pred_key}.delta_beta", report, f"{pred_key}.delta_beta")
            if len(theirs.get("theta_standardized", [])):
                compare_vector(mine["theta_standardized"], theirs["theta_standardized"],
                               TOL_PARAM_ABS, f"{pred_key}.{arm}.theta", report,
                               f"{pred_key}.{arm}.theta")
            if len(theirs.get("sd_x", [])):
                compare_vector(mine["sd_x"], theirs["sd_x"], TOL_PARAM_ABS,
                               f"{pred_key}.{arm}.sd_x", report, f"{pred_key}.{arm}.sd_x")
        common_assess = known[assess_frames]
        drift_a = common_assess[:, 0]
        U_a = common_assess[:, 1:6]
        phase_a = common_assess[:, 11:17]
        shared_a = input_intercept + drift_a * input_beta[0] + U_a @ input_beta[1:]
        component_a = U_a @ input_beta[1:]
        pbase_a = phase_intercept + drift_a * phase_beta[0]
        p_a = phase_a @ phase_beta[1:]
        predictions = {
            "shared_input_only": shared_a,
            "offset_only": apply_correction(shared_a, [], arm_fits["offset_only"]),
            "input_gain_primary": apply_correction(shared_a, [component_a], arm_fits["input_gain_primary"]),
            "drift_nuisance_control": apply_correction(shared_a, [drift_a], arm_fits["drift_nuisance_control"]),
            "phase_template_control": apply_correction(pbase_a + p_a, [p_a], arm_fits["phase_template_control"]),
            "five_coefficient_flexibility_reference": apply_correction(
                shared_a, [U_a[:, j] for j in range(5)], arm_fits["five_coefficient_flexibility_reference"]),
        }
        archive_pred = arrays["pred_" + pred_key]
        for arm in PRIMARY_ARMS:
            index = PRIMARY_ARMS.index(arm)
            stored = archive_pred[index, :, channel]
            diff = _mdiff(predictions[arm], stored)
            evaluated[f"pred_{pred_key}.{arm}"] = diff
            if not diff <= TOL_PRED_ABS:
                report["ok"] = False
                report["problems"].append(f"prediction {pred_key}.{arm} maxdiff {diff}")
    # -------- secondary
    if "s_cal_early_origins" in arrays:
        sec_pred_keys = ({"near": "secondary_early_near", "far": "secondary_early_far"}
                         if scenario == "primary20" else {"far": "secondary_early_far"})
        declared_sec = meta["channels"][channel]["secondary_fits"]
        for partition, pred_key in sec_pred_keys.items():
            cal_batch = segment_examples(normalized, known, target_row,
                                         tuple(windows["early_calibration"]),
                                         SECONDARY_HORIZON_S)
            lo, hi = windows["near_assessment" if partition == "near" else "far_assessment"]
            assess_batch = segment_examples(normalized, known, target_row, (lo, hi),
                                            SECONDARY_HORIZON_S)
            hist_cal = cal_batch["history"][:, channel, :]
            common_cal = cal_batch["common"]
            y_cal = cal_batch["truth"][:, channel]
            base_cal = (joint_intercept + hist_cal @ joint_beta[:6]
                        + common_cal[:, 0] * joint_beta[6])
            q_cal = common_cal[:, 1:6] @ joint_beta[7:12]
            offset = calibration_solve(y_cal - (base_cal + q_cal), [])
            gain = calibration_solve(y_cal - (base_cal + q_cal), [q_cal])

            def sec_apply(base, q, fit):
                return apply_correction(base, [q], fit)

            hist_a = assess_batch["history"][:, channel, :]
            common_a = assess_batch["common"]
            base_a = (joint_intercept + hist_a @ joint_beta[:6]
                      + common_a[:, 0] * joint_beta[6])
            q_a = common_a[:, 1:6] @ joint_beta[7:12]
            full_a = base_a + q_a
            fitted = {"shared_AR_level": full_a,
                      "offset_only": apply_correction(full_a, [], offset),
                      "input_block_gain": apply_correction(full_a, [q_a], gain)}
            for arm in SECONDARY_ARMS:
                mine = ({"status": "fitted"} if arm == "shared_AR_level"
                        else (offset if arm == "offset_only" else gain))
                theirs = declared_sec[arm]
                if mine["status"] != theirs.get("status"):
                    report["ok"] = False
                    report["problems"].append(f"secondary.{partition}.{arm}: status mismatch")
                    continue
                if mine["status"] == "fitted" and arm != "shared_AR_level":
                    compare_vector([mine["intercept_original"]], [theirs["intercept_original"]],
                                   TOL_PARAM_ABS, f"secondary.{partition}.{arm}.intercept",
                                   report, f"secondary.{partition}.{arm}.intercept")
                    if arm == "input_block_gain":
                        compare_vector(mine["coefficients"], theirs["raw_correction"],
                                       TOL_PARAM_ABS, f"secondary.{partition}.gain_coef", report,
                                       f"secondary.{partition}.gain_coef")
                stored = arrays[pred_key][SECONDARY_ARMS.index(arm), :, channel]
                diff = _mdiff(fitted[arm], stored)
                evaluated[f"{pred_key}.{arm}"] = diff
                if not diff <= TOL_PRED_ABS:
                    report["ok"] = False
                    report["problems"].append(f"secondary prediction {partition}.{arm} maxdiff {diff}")
    report["evaluated"] = evaluated
    report["prediction_block_count"] = len(evaluated)
    report["failed_prediction_blocks"] = [key for key, value in evaluated.items()
                                          if not value <= TOL_PRED_ABS]
    return report


# --------------------------------------------------------------------- roll-up
def build_stratified(cases: list[dict]) -> dict:
    """Independently rebuild the canonical animal-level roll-up from case losses."""
    cells: dict[str, dict] = {}
    for scenario in ("primary20", "row_clock_all24_far_only"):
        rows = [case for case in cases if case["scenario"] == scenario]
        strata = sorted({int(case["anesthesia"]) for case in rows})
        for anesthesia in strata:
            stratum = sorted([case for case in rows if int(case["anesthesia"]) == anesthesia],
                             key=lambda case: int(case["sample_id"]))
            eligible = sorted({case["animal"] for case in stratum}, key=int)
            analyses = [("primary", ["primary/early/near", "primary/early/far", "primary/recent/far"]
                         if scenario == "primary20" else ["primary/early/far"]),
                        ("secondary", ["secondary/early/near", "secondary/early/far"]
                         if scenario == "primary20" else ["secondary/early/far"])]
            for analysis, partitions in analyses:
                arms = PRIMARY_ARMS if analysis == "primary" else SECONDARY_ARMS
                pairings = ([("input_gain_primary", "offset_only"),
                             ("input_gain_primary", "drift_nuisance_control"),
                             ("input_gain_primary", "phase_template_control"),
                             ("input_gain_primary", "five_coefficient_flexibility_reference")]
                            if analysis == "primary" else [("input_block_gain", "offset_only")])
                for partition in partitions:
                    parts = partition.split("/")
                    cal, assess = parts[1], parts[2]
                    for group in GROUPS:
                        animal_losses: dict[str, dict[str, dict[str, list[float]]]] = {}
                        coverage = []
                        for case in stratum:
                            entry = case["rollup"][analysis].get(partition)
                            if entry is None or group not in entry["groups"]:
                                coverage.append({"sample_id": case["sample_id"], "animal": case["animal"],
                                                 "status": "missing_metric_partition"})
                                continue
                            group_entry = entry["groups"][group]
                            coverage.append({"sample_id": case["sample_id"], "animal": case["animal"],
                                             "status": "reported",
                                             "matched_channels": group_entry["matched_channels"],
                                             "expected_channels": group_entry["expected_channels"],
                                             "coverage_fraction": group_entry["coverage_fraction_of_expected"]})
                            for arm in arms:
                                for metric in ("mse", "mae"):
                                    value = group_entry["arms"][arm].get(metric)
                                    if value is not None:
                                        animal_losses.setdefault(case["animal"], {}).setdefault(
                                            arm, {}).setdefault(metric, []).append(float(value))
                        animal_means = {}
                        for animal in eligible:
                            by_arm = animal_losses.get(animal, {})
                            animal_means[animal] = {
                                arm: {metric: (float(np.mean(by_arm[arm][metric]))
                                               if by_arm.get(arm, {}).get(metric) else None)
                                      for metric in ("mse", "mae")}
                                for arm in arms}
                        contrasts = {}
                        for treatment, control in pairings:
                            relative, undefined = [], []
                            for animal in eligible:
                                cell = animal_means[animal]
                                denominator = cell.get(control, {}).get("mse")
                                numerator = cell.get(treatment, {}).get("mse")
                                if denominator is None or numerator is None or denominator == 0:
                                    undefined.append(animal)
                                else:
                                    relative.append((animal, (denominator - numerator) / denominator))
                            values = [value for _, value in relative]
                            contrasts[f"{treatment}_vs_{control}"] = {
                                "eligible_animal_denominator": len(eligible),
                                "defined_animal_count": len(values),
                                "undefined_animal_ids": undefined,
                                "positive_fraction_all_eligible": (sum(v > 0 for v in values) / len(eligible)
                                                                    if eligible else None),
                                "median_relative_mse_reduction_defined": (float(np.median(values))
                                                                          if values else None),
                                "range_defined": ([float(min(values)), float(max(values))]
                                                  if values else None),
                                "animal_relative_values": [{"animal": a, "value": v}
                                                           for a, v in relative],
                            }
                        key = f"{scenario}/an{anesthesia}/{analysis}/{cal}/{assess}/{group}"
                        cells[key] = {"scenario": scenario, "anesthesia": anesthesia,
                                      "analysis": analysis, "calibration": cal,
                                      "assessment": assess, "group": group,
                                      "animal_loss_means": animal_means,
                                      "eligible_animal_ids": eligible,
                                      "record_coverage": coverage,
                                      "contrasts": contrasts}
            if scenario == "primary20":
                for group in GROUPS:
                    animal_losses: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {}
                    coverage = []
                    for case in stratum:
                        recency = case["rollup"].get("recency")
                        if recency is None or group not in recency["groups"]:
                            coverage.append({"sample_id": case["sample_id"], "animal": case["animal"],
                                             "status": "missing", "matched_channels": 0})
                            continue
                        group_entry = recency["groups"][group]
                        coverage.append({"sample_id": case["sample_id"], "animal": case["animal"],
                                         "status": recency["status"],
                                         "matched_channels": group_entry["matched_channels"],
                                         "expected_channels": group_entry["expected_channels"],
                                         "coverage_fraction": (group_entry["matched_channels"]
                                                               / group_entry["expected_channels"]
                                                               if group_entry["expected_channels"] else None),
                                         "valid_far_frames_min_max":
                                             group_entry.get("valid_far_frames_min_max")})
                        for arm in RECENCY_ARMS:
                            arm_entry = group_entry["arms"][arm]
                            if arm_entry["status"] != "scored":
                                continue
                            for calibration in ("early", "recent"):
                                for metric in ("mse", "mae"):
                                    value = arm_entry[calibration].get(metric)
                                    if value is not None:
                                        animal_losses.setdefault(case["animal"], {}).setdefault(
                                            arm, {}).setdefault(calibration, {}).setdefault(
                                            metric, []).append(float(value))
                    animal_means = {}
                    for animal in eligible:
                        animal_means[animal] = {}
                        for arm in RECENCY_ARMS:
                            animal_means[animal][arm] = {}
                            for calibration in ("early", "recent"):
                                metrics = animal_losses.get(animal, {}).get(arm, {}).get(calibration, {})
                                animal_means[animal][arm][calibration] = {
                                    metric: (float(np.mean(metrics[metric])) if metrics.get(metric) else None)
                                    for metric in ("mse", "mae")}
                    arms_out = {}
                    for arm in RECENCY_ARMS:
                        relative, undefined = [], []
                        mae_relative, mae_undefined = [], []
                        for animal in eligible:
                            early = animal_means[animal][arm]["early"]["mse"]
                            recent = animal_means[animal][arm]["recent"]["mse"]
                            if early is None or recent is None or early == 0:
                                undefined.append(animal)
                            else:
                                relative.append((animal, (recent - early) / early))
                            early_mae = animal_means[animal][arm]["early"]["mae"]
                            recent_mae = animal_means[animal][arm]["recent"]["mae"]
                            if early_mae is None or recent_mae is None or early_mae == 0:
                                mae_undefined.append(animal)
                            else:
                                mae_relative.append((animal, (recent_mae - early_mae) / early_mae))
                        values = [value for _, value in relative]
                        mae_values = [value for _, value in mae_relative]
                        arms_out[arm] = {
                            "eligible_animal_denominator": len(eligible),
                            "defined_mse_animal_count": len(values),
                            "undefined_mse_animal_ids": undefined,
                            "undefined_mae_animal_ids": mae_undefined,
                            "median_signed_relative_mse_difference_defined": (
                                float(np.median(values)) if values else None),
                            "median_absolute_relative_mse_difference_defined": (
                                float(np.median(np.abs(values))) if values else None),
                            "fraction_within_plus_minus_5pct_all_eligible": (
                                sum(abs(v) <= 0.05 for v in values) / len(eligible) if eligible else None),
                            "mse_relative_difference_range_defined": (
                                [float(min(values)), float(max(values))] if values else None),
                            "animal_relative_mse_differences_recent_vs_early": [
                                {"animal": a, "value": v} for a, v in relative],
                            "animal_mae_means": {
                                animal: {"early": animal_means[animal][arm]["early"]["mae"],
                                         "recent": animal_means[animal][arm]["recent"]["mae"]}
                                for animal in eligible},
                            "animal_relative_mae_differences_recent_vs_early": [
                                {"animal": a, "value": v} for a, v in mae_relative],
                        }
                    cells[f"{scenario}/an{anesthesia}/recency_paired_far/{group}"] = {
                        "scenario": scenario, "anesthesia": anesthesia,
                        "analysis": "recency_paired_far", "group": group,
                        "eligible_animal_ids": eligible,
                        "animal_loss_means": animal_means, "record_coverage": coverage,
                        "arms": arms_out}
    return {"cells": cells}


def compare_canonical(mine: dict, path: Path) -> dict:
    report = {"path": str(path), "present": path.exists(), "ok": True,
              "problems": [], "maxdiff": 0.0, "cell_count": len(mine["cells"]),
              "canonical_sha256": None, "canonical_extra_fields": [],
              "canonical_extra_numeric": [], "canonical_extra_text": []}
    if not path.exists():
        report["ok"] = False
        report["problems"].append("canonical roll-up file absent")
        return report
    report["canonical_sha256"] = sha256_file(path)
    theirs = json.loads(path.read_text())
    their_cells = theirs.get("cells", {})
    report["canonical_cell_count"] = len(their_cells)
    report["declared_cell_count"] = theirs.get("cell_count")
    missing = sorted(set(mine["cells"]) - set(their_cells))
    extra = sorted(set(their_cells) - set(mine["cells"]))
    if missing or extra:
        report["ok"] = False
        report["problems"].append(f"cell set differs: missing {missing[:5]} extra {extra[:5]}")
    maxdiff = 0.0

    def walk(mine_value, their_value, path, where):
        nonlocal maxdiff
        if isinstance(mine_value, dict):
            if not isinstance(their_value, dict):
                report["problems"].append(f"{where}/{path}: type mismatch")
                return
            for key in sorted(mine_value):
                if key not in their_value:
                    if key in ("scenario", "anesthesia", "analysis", "calibration",
                               "assessment", "group"):
                        continue
                    report["problems"].append(f"{where}/{path}/{key}: absent in canonical")
                    continue
                walk(mine_value[key], their_value[key], f"{path}/{key}", where)
            for key in sorted(set(their_value) - set(mine_value)):
                extra_value = their_value[key]
                is_numeric = isinstance(extra_value, (int, float)) and not isinstance(extra_value, bool)
                report["canonical_extra_fields"].append(f"{where}/{path}/{key}")
                if is_numeric:
                    report["canonical_extra_numeric"].append(
                        {"path": f"{where}/{path}/{key}", "value": float(extra_value)})
                elif isinstance(extra_value, list) and all(
                        isinstance(item, (int, float)) and not isinstance(item, bool)
                        for item in extra_value):
                    report["canonical_extra_numeric"].append(
                        {"path": f"{where}/{path}/{key}", "value": [float(x) for x in extra_value]})
                else:
                    report["canonical_extra_text"].append(f"{where}/{path}/{key}")
            return
        if isinstance(mine_value, list):
            if not isinstance(their_value, list):
                report["problems"].append(f"{where}/{path}: type mismatch")
                return
            if len(mine_value) != len(their_value):
                report["problems"].append(f"{where}/{path}: length {len(mine_value)} vs {len(their_value)}")
                return
            for index, (a, b) in enumerate(zip(mine_value, their_value)):
                walk(a, b, f"{path}[{index}]", where)
            return
        if mine_value is None or their_value is None:
            if mine_value != their_value:
                report["problems"].append(f"{where}/{path}: {mine_value} vs {their_value}")
            return
        if isinstance(mine_value, str) or isinstance(their_value, str):
            if str(mine_value) != str(their_value):
                report["problems"].append(f"{where}/{path}: {mine_value!r} vs {their_value!r}")
            return
        a, b = float(mine_value), float(their_value)
        diff = abs(a - b)
        maxdiff = max(maxdiff, diff)
        if diff > TOL_ROLLUP_ABS:
            report["problems"].append(f"{where}/{path}: {a} vs {b} (diff {diff})")

    for key in sorted(set(mine["cells"]) & set(their_cells)):
        walk(mine["cells"][key], their_cells[key], "", key)
    report["maxdiff"] = maxdiff
    an0 = sorted(k for k in their_cells if "/an0/" in k)
    report["an0_cells"] = an0
    report["an0_cell_count"] = len(an0)
    an0_non_recency = [k for k in an0 if "recency_paired_far" not in k]
    report["an0_non_recency_cell_count"] = len(an0_non_recency)
    recency = sorted(k for k in their_cells if "recency_paired_far" in k)
    report["recency_cells"] = recency
    report["recency_cell_count"] = len(recency)
    with_arms = [k for k in recency if isinstance(their_cells[k].get("arms"), dict)
                 and len(their_cells[k]["arms"]) == len(RECENCY_ARMS)]
    report["recency_cells_with_arms"] = len(with_arms)
    report["per_stratum_counts"] = {
        f"{scenario}/an{anesthesia}": len([k for k in their_cells
                                           if k.startswith(f"{scenario}/an{anesthesia}/")])
        for scenario in ("primary20", "row_clock_all24_far_only") for anesthesia in (0, 1)}
    coverage_pairs = 0
    coverage_mismatch = 0
    coverage_maxdiff = 0.0
    for key in recency:
        their_cell = their_cells[key]
        my_cell = mine["cells"].get(key)
        if my_cell is None:
            continue
        their_rows = their_cell.get("record_coverage", [])
        my_rows = my_cell.get("record_coverage", [])
        if len(their_rows) != len(my_rows):
            report["problems"].append(f"{key}: record_coverage length differs")
            coverage_mismatch += 1
            continue
        for their_row, my_row in zip(their_rows, my_rows):
            if (str(their_row.get("sample_id")) != str(my_row.get("sample_id"))
                    or str(their_row.get("animal")) != str(my_row.get("animal"))):
                coverage_mismatch += 1
                continue
            their_value = their_row.get("valid_far_frames_min_max")
            my_value = my_row.get("valid_far_frames_min_max")
            coverage_pairs += 1
            if their_value is None or my_value is None:
                if their_value is not None or my_value is not None:
                    coverage_mismatch += 1
                continue
            if len(their_value) != 2 or len(my_value) != 2:
                coverage_mismatch += 1
                continue
            diff = max(abs(float(a) - float(b)) for a, b in zip(their_value, my_value))
            coverage_maxdiff = max(coverage_maxdiff, diff)
            if diff > TOL_ROLLUP_ABS:
                coverage_mismatch += 1
    report["recency_coverage_minmax"] = {
        "pairs_compared": coverage_pairs, "mismatches": coverage_mismatch,
        "maxdiff": coverage_maxdiff, "expected_pairs": 80}
    if coverage_pairs != 80:
        report["ok"] = False
        report["problems"].append(
            f"recency coverage min/max pairs {coverage_pairs} != 80")
    if coverage_mismatch:
        report["ok"] = False
        report["problems"].append(
            f"recency coverage min/max mismatches {coverage_mismatch}")
    if report["canonical_extra_numeric"]:
        report["ok"] = False
        report["problems"].append(
            f"{len(report['canonical_extra_numeric'])} ignored numeric canonical fields")
    report["canonical_extra_text_count"] = len(report["canonical_extra_text"])
    if len(their_cells) != 64:
        report["ok"] = False
        report["problems"].append(f"canonical cell_count {len(their_cells)} != 64")
    if theirs.get("cell_count") != 64:
        report["ok"] = False
        report["problems"].append("canonical declared cell_count != 64")
    if len(an0_non_recency) != 28:
        report["ok"] = False
        report["problems"].append(
            f"canonical restored anesthesia-0 non-recency cells {len(an0_non_recency)} != 28")
    if len(an0) != 32:
        report["ok"] = False
        report["problems"].append(f"canonical anesthesia-0 cells {len(an0)} != 32")
    if len(recency) != 8:
        report["ok"] = False
        report["problems"].append("canonical recency cells != 8")
    if len(with_arms) != 8:
        report["ok"] = False
        report["problems"].append("canonical recency cells missing .arms stats")
    if report["per_stratum_counts"] != {"primary20/an0": 24, "primary20/an1": 24,
                                        "row_clock_all24_far_only/an0": 8,
                                        "row_clock_all24_far_only/an1": 8}:
        report["ok"] = False
        report["problems"].append(f"per-stratum cell counts differ: {report['per_stratum_counts']}")
    if len(report["problems"]):
        report["ok"] = False
    return report


def compare_archived_an1(ev: Archive, rollup: dict) -> dict:
    """Compare the raw archive's surviving (anesthesia-1) cells to my rollup."""
    results = ev.json("reports/results.json")
    summary = results.get("animal_level_summary", {})
    mine = rollup["cells"]
    problems: list[str] = []
    maxdiff = 0.0
    checked = 0
    lost: list[str] = []
    recency_checked = 0

    def walk(mine_value, their_value, path, where):
        nonlocal maxdiff
        if isinstance(mine_value, dict):
            if not isinstance(their_value, dict):
                problems.append(f"{where}/{path}: type mismatch")
                return
            for key in sorted(mine_value):
                if key not in their_value:
                    if key in ("scenario", "anesthesia", "analysis", "calibration",
                               "assessment", "group"):
                        continue
                    problems.append(f"{where}/{path}/{key}: absent in archive")
                    continue
                walk(mine_value[key], their_value[key], f"{path}/{key}", where)
            return
        if isinstance(mine_value, list):
            if not isinstance(their_value, list):
                problems.append(f"{where}/{path}: type mismatch")
                return
            if len(mine_value) != len(their_value):
                problems.append(f"{where}/{path}: length mismatch")
                return
            for index, (a, b) in enumerate(zip(mine_value, their_value)):
                walk(a, b, f"{path}[{index}]", where)
            return
        if mine_value is None or their_value is None:
            if mine_value != their_value:
                problems.append(f"{where}/{path}: {mine_value} vs {their_value}")
            return
        if isinstance(mine_value, str) or isinstance(their_value, str):
            if str(mine_value) != str(their_value):
                problems.append(f"{where}/{path}: {mine_value!r} vs {their_value!r}")
            return
        diff = abs(float(mine_value) - float(their_value))
        maxdiff = max(maxdiff, diff)
        if diff > TOL_ROLLUP_ABS:
            problems.append(f"{where}/{path}: diff {diff}")

    for scenario, cells in summary.items():
        for key, cell in cells.items():
            if "recency_paired_far" in key:
                anesthesia, group = key.split("/")[1], key.split("/")[2]
                mine_key = f"{scenario}/an{anesthesia}/recency_paired_far/{group}"
                recency_checked += 1
            else:
                mine_key = f"{scenario}/an1/{key}"
                # every non-recency key in the raw archive collapsed to anesthesia 1
                lost_key = f"{scenario}/an0/{key}"
                if lost_key not in mine:
                    problems.append(f"{lost_key}: missing from my rollup")
                else:
                    lost.append(lost_key)
            if mine_key not in mine:
                problems.append(f"{mine_key}: absent from my rollup")
                continue
            checked += 1
            walk(mine[mine_key], cell, "", mine_key)
    return {"archive_cells": sum(len(c) for c in summary.values()),
            "compared_cells": checked, "recency_compared": recency_checked,
            "lost_an0_cells": len(lost), "lost_an0_keys": lost,
            "maxdiff": maxdiff, "problems": problems[:50],
            "problem_count": len(problems)}


def raw_summary_defect(ev: Archive) -> dict:
    results = ev.json("reports/results.json")
    summary = results.get("animal_level_summary", {})
    out = {"scenario_cells": {}, "an0_only_keys": [], "qualified_recency_keys": []}
    record_results = results.get("record_results", [])
    animals_by = {}
    for entry in record_results:
        animals_by.setdefault(entry["scenario"], {}).setdefault(int(entry["anesthesia"]), set()).add(
            str(entry["animal"]))
    for scenario, cells in summary.items():
        an0 = sorted(animals_by.get(scenario, {}).get(0, set()), key=int)
        an1 = sorted(animals_by.get(scenario, {}).get(1, set()), key=int)
        out["scenario_cells"][scenario] = {}
        for key, cell in cells.items():
            eligible = cell.get("eligible_animal_ids")
            stratum = None
            if eligible is not None:
                if set(eligible) == set(an0) and set(eligible) != set(an1):
                    stratum = 0
                elif set(eligible) == set(an1) and set(eligible) != set(an0):
                    stratum = 1
            out["scenario_cells"][scenario][key] = {"eligible": eligible, "stratum": stratum,
                                                    "an0_expected": an0, "an1_expected": an1}
        for key, info in out["scenario_cells"][scenario].items():
            if ("recency_paired_far" in key) and key.split("/")[1] in ("0", "1"):
                out["qualified_recency_keys"].append(f"{scenario}/{key}")
            if "recency_paired_far" not in key and info["stratum"] == 1:
                out["an0_only_keys"].append(f"{scenario}/{key}")
    out["lost_an0_cell_count"] = len(out["an0_only_keys"])
    out["recency_stratum_keys"] = len(out["qualified_recency_keys"])
    return out


# --------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent real-data audit")
    parser.add_argument("--out", default=str(OUT_PATH))
    parser.add_argument("--canonical", default=str(CANONICAL_PATH))
    parser.add_argument("--only", default="", help="comma-separated scenario/sample or sample ids")
    parser.add_argument("--skip-integrity", action="store_true")
    parser.add_argument("--skip-deep", action="store_true")
    parser.add_argument("--no-canonical", action="store_true")
    parser.add_argument("--skip-archive", action="store_true",
                        help="skip archived-summary comparisons (subset/smoke runs)")
    parser.add_argument("--selfcheck", action="store_true",
                        help="run the maximum-difference regression and write its receipt")
    args = parser.parse_args(argv)

    if args.selfcheck:
        regression = mdiff_regression()
        ok = all(item["ok"] for item in regression)
        AUDIT_HISTORY.mkdir(parents=True, exist_ok=True)
        receipt = {"schema": "independent_mdiff_regression_v1", "generated_utc": utc(),
                   "helper": "_mdiff", "cases": regression, "ok": ok,
                   "script": {"path": str(Path(__file__).relative_to(ROOT)),
                              "sha256": sha256_file(Path(__file__))}}
        MDIFF_RECEIPT.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n",
                                 encoding="utf-8")
        print(json.dumps({"ok": ok, "receipt": str(MDIFF_RECEIPT),
                          "cases": len(regression)}, indent=1))
        return 0 if ok else 1

    plan = json.loads(PLAN_PATH.read_text())
    # dataset manifest, protocol and row metadata come from the sealed input archive
    ev = Archive(EVIDENCE)
    inp = Archive(INPUTS)
    try:
        ds_manifest = inp.json("source/dataset/manifest.json")
        source_protocol = inp.json("source/protocol.json")
        run = json.loads((ROOT / "run_manifest.json").read_text())
        result: dict = {"schema": "independent_real_data_audit_v1", "generated_utc": utc(),
                        "cli_argv": sys.argv,
                        "environment": {"python": sys.version.split()[0],
                                        "numpy": np.__version__,
                                        "interpreter": sys.executable,
                                        "threads": {"OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                                                    "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
                                                    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}},
                        "cohorts": {"primary20": plan["cohorts"]["primary20"],
                                    "all24": plan["cohorts"]["all24"]}}
        if not args.skip_integrity:
            result["integrity_manifest"] = audit_integrity(ev, inp)
            result["integrity_members"] = audit_evidence_members(ev, run, inp)

        cohort_ids = {
            "primary20": [str(x) for x in json.loads((ROOT / "protocol.json").read_text())
                          ["cohort"]["primary_sample_ids"]],
            "row_clock_all24_far_only": [str(row["sample_id"]) for row in ds_manifest["records"]],
        }
        expected_keys = {f"primary20/sample_{sid}" for sid in cohort_ids["primary20"]}
        expected_keys |= {f"row_clock_all24_far_only/sample_{sid}"
                          for sid in cohort_ids["row_clock_all24_far_only"]}
        case_names = sorted(name for name in ev.names if name.startswith("cases/")
                            and name.endswith(".npz"))
        actual_keys = {name[len("cases/"):-len(".npz")] for name in case_names}
        if actual_keys != expected_keys:
            fail("cases.set", f"case set differs: missing {sorted(expected_keys - actual_keys)[:5]}"
                              f" extra {sorted(actual_keys - expected_keys)[:5]}")
        only = set(part.strip() for part in args.only.split(",") if part.strip())

        cases: list[dict] = []
        deep_reports: list[dict] = []
        deep_plan = []
        for case in plan["source_cases"]:
            for label in case["labels"]:
                fact = case.get("donor_pool_expected_per_label", {}).get(label)
                deep_plan.append({"id": case["id"], "scenario": case["cohort"],
                                  "sample_id": case["sample_id"], "label": label,
                                  "fact": fact})
        sensitivity = plan["sensitivity_case"]
        resolution = sensitivity["metadata_only_resolution"]
        deep_plan.append({"id": sensitivity["id"], "scenario": "row_clock_all24_far_only",
                          "sample_id": resolution["selected_sample_id"],
                          "label": resolution["selected_label"],
                          "fact": resolution.get("expected_donor_facts_for_selected_label")})
        # attach per-case deep labels
        deep_by_case: dict[str, list[dict]] = {}
        for entry in deep_plan:
            key = f"{entry['scenario']}/sample_{entry['sample_id']}"
            deep_by_case.setdefault(key, []).append(entry)

        for name in case_names:
            key = name[len("cases/"):-len(".npz")]
            scenario, sample = key.split("/sample_")
            if only and key not in only and sample not in only and scenario not in only:
                continue
            meta_bytes = ev.raw(f"cases/{key}.json")
            meta = json.loads(meta_bytes)
            arrays = ev.npz(name)
            target_row = row_from_manifest(ds_manifest, sample)
            cache = inp.cache(sample)
            dataset = inp.dataset(sample)
            primary = scenario == "primary20"
            case_out = audit_case(ev, inp, meta, arrays, target_row, cache, dataset,
                                  source_protocol, ds_manifest, cohort_ids[scenario], primary)
            cases.append(case_out)
            if not args.skip_deep:
                for entry in deep_by_case.get(key, []):
                    deep = deep_neuron_case(ev, inp, meta, arrays, entry["label"], ds_manifest,
                                            cohort_ids[scenario], entry["fact"])
                    deep["plan_id"] = entry["id"]
                    deep_reports.append(deep)
            del arrays
        result["cases"] = {case["case_key"]: case for case in cases}
        result["deep"] = deep_reports
        rollup = build_stratified(cases)
        result["rollup"] = rollup
        result["raw_summary_defect"] = raw_summary_defect(ev)
        if not args.skip_archive:
            result["archive_an1_recompute"] = compare_archived_an1(ev, rollup)
            if result["archive_an1_recompute"]["problem_count"]:
                fail("archive.an1_recompute",
                     f"{result['archive_an1_recompute']['problem_count']} archived-cell mismatches")
            if result["raw_summary_defect"]["lost_an0_cell_count"] != 28:
                fail("archive.defect_scope",
                     f"expected 28 lost anesthesia-0 cells, got "
                     f"{result['raw_summary_defect']['lost_an0_cell_count']}")
        if not args.no_canonical and cases:
            canonical = compare_canonical(rollup, Path(args.canonical))
            result["canonical"] = canonical
            for problem in canonical["problems"][:10]:
                fail("canonical.cell", problem)
            if len(canonical["problems"]) > 10:
                fail("canonical.cell", f"+{len(canonical['problems']) - 10} further mismatches")
        for deep in deep_reports:
            if not deep["ok"]:
                for problem in deep["problems"][:10]:
                    fail("deep.neuron_case", f"{deep['case_key']} {deep['label']}: {problem}")
        selfcheck = mdiff_regression()
        result["verifier_selfcheck"] = {"cases": selfcheck,
                                        "ok": all(item["ok"] for item in selfcheck)}
        if not result["verifier_selfcheck"]["ok"]:
            fail("verifier.mdiff_selfcheck", "maximum-difference regression failed")
        block_counts = {f"{deep['plan_id']}:{deep['label']}": deep.get("prediction_block_count", 0)
                        for deep in deep_reports}
        total_blocks = sum(block_counts.values())
        result["prediction_blocks"] = {"per_case": block_counts, "total": total_blocks,
                                       "expected_total": 153}
        if deep_reports and total_blocks != 153:
            fail("deep.prediction_blocks", f"{total_blocks} prediction blocks != 153")
        result["failures"] = FAILURES
        result["notes"] = NOTES
        result["counters"] = COUNTERS
        result["checks"] = {"failure_count": len(FAILURES),
                            "case_count": len(cases),
                            "deep_case_count": len(deep_reports),
                            "all_failures": [item["check"] for item in FAILURES],
                            "passed": not FAILURES}
        out_path = Path(args.out)
        out_path.write_text(json.dumps(jsonable(result), indent=1, sort_keys=True,
                                       allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"out": str(out_path), "cases": len(cases),
                          "deep": len(deep_reports), "failures": len(FAILURES),
                          "failure_checks": sorted({f['check'] for f in FAILURES})[:20]},
                         indent=1))
        return 0 if not FAILURES else 1
    finally:
        ev.close()
        inp.close()


if __name__ == "__main__":
    raise SystemExit(main())
