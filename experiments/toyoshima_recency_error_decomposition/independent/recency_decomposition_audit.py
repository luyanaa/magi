#!/usr/bin/env python3
"""Independent E5 late-window residual-accounting audit.

Derives all primary-arm scores from the verified portable source archive and
compares them with the published producer result without importing producer
code. It reads only selected late ell=1/5 vectors; it never fits a model,
reconstructs source coefficients, or predicts new Y. Numeric work requires
explicit --go plus parent-frozen plan, checker, freeze, and preflight digests.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import sys
import tarfile
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DEFAULT_ARCHIVE = (
    REPO_ROOT / "experiments/toyoshima_e5_execution/revision_2/runs/"
    "full_20261030T055838Z/portable_full_evidence.tar.gz"
)
DEFAULT_RECEIPT = DEFAULT_ARCHIVE.with_name("portable_evidence_receipt.json")
DEFAULT_PLAN = HERE / "audit_plan.json"
DEFAULT_OUTPUT = HERE / "independent_audit_receipt.json"

EXPECTED_ARCHIVE_SHA256 = "a583238a43a696bbe22e10da0d8aaf4eb8deab6cf97ff4117d59d5ecfb29455f"
EXPECTED_ARCHIVE_BYTES = 756397232
EXPECTED_RECEIPT_SHA256 = "9d247141f97d69ec0d302e1e67ea42005cb1d1af484d23f9cbfc2ab39c460880"
EXPECTED_RUN_MANIFEST_SHA256 = "1684538834858da65dd909edc7678de79f5533dd4890274ead8af5f81df895b5"
EXPECTED_ROLLUP_SHA256 = "4c765db6657f47c66f74ce0ba9d4e8fff3eccb53d26334344058ff710b936f09"
EXPECTED_RUN_STATE_SHA256 = "758050cd4a350ae50b4446a33c19760bea82805dcd23a8ecde72a8e1d6b05a6d"
EXPECTED_E5_FREEZE_SHA256 = "87549f38089e153ff0b0e4671ec90e8ac0d1418052505f545abaa12690302972"
EXPECTED_MEMBER_COUNT = 43
EXPECTED_RECORD_COUNT = 20
EXPECTED_DISTINCT_ANIMALS = 17
EXPECTED_RECORDS_BY_AN = {"AN0": 12, "AN1": 8}
EXPECTED_ANIMALS_BY_AN = {"AN0": 11, "AN1": 8}
EXPECTED_CROSS_ANIMALS = {"15", "17"}
PRIMARY_CHANNELS = ("ASEL", "ASER", "BAGL", "BAGR")
FIT_ARMS = (
    "offset_only",
    "input_gain_primary",
    "drift_nuisance_control",
    "phase_template_control",
    "five_coefficient_flexibility_reference",
)
ARM_INDEX = {name: index for index, name in enumerate(FIT_ARMS)}
GAIN = "input_gain_primary"
PHASE = "phase_template_control"
OFFSET = "offset_only"
MIN_TARGET_ROWS = 100
RAW_ATOL = 1e-9
RAW_RTOL = 1e-12
DIM_ATOL = 1e-9
DIM_RTOL = 1e-12
PRED_ATOL = 1e-8
PRED_RTOL = 1e-10

# NumPy is imported only in main after explicit GO and environment checks.
np: Any = None


class AuditError(RuntimeError):
    """A source binding or schema failure that prevents a valid audit."""


class Ledger:
    """Compact numerical checks without persisting per-channel score rows."""

    def __init__(self) -> None:
        self.checks = 0
        self.failures: list[dict[str, Any]] = []
        self.omitted_failures = 0
        self.comparisons: dict[str, dict[str, Any]] = {}
        self.status_counts: Counter[str] = Counter()

    def fail(self, name: str, detail: Any) -> None:
        if len(self.failures) < 200:
            self.failures.append({"check": name, "detail": detail})
        else:
            self.omitted_failures += 1

    def exact(self, name: str, actual: Any, expected: Any) -> None:
        self.checks += 1
        if actual != expected:
            self.fail(name, {"actual": actual, "expected": expected})

    def condition(self, name: str, ok: bool, detail: Any = None) -> None:
        self.checks += 1
        if not ok:
            self.fail(name, detail)

    def compare(self, category: str, name: str, actual: float, expected: float,
                scale_values: Iterable[float], *, atol: float, rtol: float) -> bool:
        self.checks += 1
        item = self.comparisons.setdefault(category, {
            "atol": atol,
            "rtol": rtol,
            "finite_pairs": 0,
            "matching_nan_pairs": 0,
            "mismatching_nonfinite_pairs": 0,
            "max_absolute_difference": None,
            "max_scaled_difference": None,
            "failed_pairs": 0,
        })
        a = float(actual)
        e = float(expected)
        if math.isnan(a) and math.isnan(e):
            item["matching_nan_pairs"] += 1
            return True
        if not math.isfinite(a) or not math.isfinite(e):
            item["mismatching_nonfinite_pairs"] += 1
            item["failed_pairs"] += 1
            self.fail(name, {"actual": a, "expected": e, "status": "nonfinite_mismatch"})
            return False
        scale = max((abs(float(value)) for value in scale_values
                     if math.isfinite(float(value))), default=0.0)
        tolerance = atol + rtol * scale
        difference = abs(a - e)
        scaled = difference / tolerance if tolerance > 0.0 else (0.0 if difference == 0.0 else math.inf)
        item["finite_pairs"] += 1
        item["max_absolute_difference"] = max(
            difference, item["max_absolute_difference"] or 0.0
        )
        item["max_scaled_difference"] = max(
            scaled, item["max_scaled_difference"] or 0.0
        )
        if difference > tolerance:
            item["failed_pairs"] += 1
            self.fail(name, {
                "actual": a,
                "expected": e,
                "absolute_difference": difference,
                "tolerance": tolerance,
                "scaled_difference": scaled,
                "scale": scale,
                "category": category,
            })
            return False
        return True

    def summary(self) -> dict[str, Any]:
        return {
            "checks": self.checks,
            "failed": len(self.failures) + self.omitted_failures,
            "failures": self.failures,
            "additional_failures_omitted": self.omitted_failures,
            "comparisons": self.comparisons,
            "status_counts": dict(sorted(self.status_counts.items())),
        }


class ReadOnlyArchive:
    """Read a portable tar by its frozen receipt; never extract to disk."""

    def __init__(self, path: Path, receipt: Mapping[str, Any], ledger: Ledger) -> None:
        self.path = path
        self.receipt = receipt
        self.ledger = ledger
        archive_info = receipt.get("archive")
        if not isinstance(archive_info, dict):
            raise AuditError("portable receipt lacks an archive object")
        if archive_info.get("sha256") != EXPECTED_ARCHIVE_SHA256:
            raise AuditError("portable receipt archive digest is not the frozen digest")
        if archive_info.get("bytes") != EXPECTED_ARCHIVE_BYTES:
            raise AuditError("portable receipt archive byte count is not the frozen size")
        if archive_info.get("member_count") != EXPECTED_MEMBER_COUNT:
            raise AuditError("portable receipt member count is not 43")
        raw_members = archive_info.get("member_digests")
        if not isinstance(raw_members, list) or len(raw_members) != EXPECTED_MEMBER_COUNT:
            raise AuditError("portable receipt member digest list has the wrong size")
        self.member_index: dict[str, dict[str, Any]] = {}
        for item in raw_members:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise AuditError("portable receipt has a malformed member digest entry")
            name = str(item["name"])
            rel = PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts:
                raise AuditError(f"unsafe archive member path: {name}")
            if name in self.member_index:
                raise AuditError(f"duplicate archive member path: {name}")
            self.member_index[name] = item
        self.tar: tarfile.TarFile | None = None

    def __enter__(self) -> "ReadOnlyArchive":
        self.tar = tarfile.open(self.path, mode="r:*")
        actual = sorted(member.name for member in self.tar.getmembers() if member.isfile())
        expected = sorted(self.member_index)
        self.ledger.exact("archive.member_names", actual, expected)
        self.ledger.exact("archive.member_count", len(actual), EXPECTED_MEMBER_COUNT)
        if actual != expected:
            raise AuditError("archive regular-file member set differs from its receipt")
        return self

    def __exit__(self, *_: Any) -> None:
        if self.tar is not None:
            self.tar.close()
            self.tar = None

    def bytes(self, name: str, manifest_entry: Mapping[str, Any] | None = None) -> bytes:
        if self.tar is None:
            raise AuditError("archive is not open")
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise AuditError(f"unsafe archive member path: {name}")
        index_entry = self.member_index.get(name)
        if index_entry is None:
            raise AuditError(f"archive receipt lacks member {name}")
        try:
            member = self.tar.getmember(name)
        except KeyError as error:
            raise AuditError(f"archive lacks member {name}") from error
        if not member.isfile():
            raise AuditError(f"archive member is not a regular file: {name}")
        stream = self.tar.extractfile(member)
        if stream is None:
            raise AuditError(f"cannot read archive member {name}")
        with stream:
            payload = stream.read()
        actual_sha = sha256_bytes(payload)
        self.ledger.exact(f"{name}.receipt_bytes", len(payload), index_entry.get("bytes"))
        self.ledger.exact(f"{name}.receipt_sha256", actual_sha, index_entry.get("sha256"))
        if manifest_entry is not None:
            self.ledger.exact(f"{name}.manifest_bytes", len(payload), manifest_entry.get("bytes"))
            self.ledger.exact(f"{name}.manifest_sha256", actual_sha, manifest_entry.get("sha256"))
        if len(payload) != index_entry.get("bytes") or actual_sha != index_entry.get("sha256"):
            raise AuditError(f"archive member hash/size mismatch: {name}")
        if manifest_entry is not None and (
            len(payload) != manifest_entry.get("bytes")
            or actual_sha != manifest_entry.get("sha256")
        ):
            raise AuditError(f"run-manifest member hash/size mismatch: {name}")
        return payload

    def json(self, name: str, manifest_entry: Mapping[str, Any] | None = None) -> Any:
        return json.loads(self.bytes(name, manifest_entry).decode("utf-8"))


@dataclass
class CellData:
    cell_id: str
    frames: Any
    truth: Any
    valid_truth: Any
    predictions: Any
    prediction_finite: Any
    scorable_mask: Any
    metadata: Mapping[str, Any]


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok: bool, message: str) -> None:
    if not ok:
        raise AuditError(message)


def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    return str(value)


def raw_scale(metrics: Mapping[str, float]) -> float:
    values = [
        metrics.get("L5"), metrics.get("L1"), metrics.get("delta_L"),
        metrics.get("C_mean"), metrics.get("C_center"),
        metrics.get("C_mean", 0.0) + metrics.get("C_center", 0.0),
    ]
    return max((abs(float(value)) for value in values
                if value is not None and math.isfinite(float(value))), default=0.0)


def raw_scale_values(metrics: Mapping[str, float]) -> list[float]:
    values = [
        metrics.get("L5"), metrics.get("L1"), metrics.get("delta_L"),
        metrics.get("C_mean"), metrics.get("C_center"),
    ]
    if metrics.get("C_mean") is not None and metrics.get("C_center") is not None:
        values.append(float(metrics["C_mean"]) + float(metrics["C_center"]))
    return [float(value) for value in values
            if value is not None and math.isfinite(float(value))]


def dimensionless_scale_values(*values: float) -> list[float]:
    return [abs(float(value)) for value in values if math.isfinite(float(value))]
def record_mask_sha256(cells: Mapping[str, CellData], names: list[str],
                       matched: list[str]) -> str:
    name_index = {name: index for index, name in enumerate(names)}
    valid = cells["ell1"].valid_truth
    payload = {
        "cell_pair": ["late_ell1", "late_ell5"],
        "matched_channels": matched,
        "frames": [int(value) for value in cells["ell1"].frames.tolist()],
        "valid_frame_indices_by_channel": {
            name: np.flatnonzero(valid[:, name_index[name]]).astype(int).tolist()
            for name in matched
        },
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return sha256_bytes(encoded)


def compare_decomposition(ledger: Ledger, label: str, metrics: Mapping[str, float],
                          alt: Mapping[str, float]) -> None:
    scale = raw_scale_values(metrics) + raw_scale_values(alt)
    ledger.compare("raw_loss_component", label + ".delta_identity",
                   float(metrics["delta_L"]),
                   float(metrics["C_mean"]) + float(metrics["C_center"]),
                   scale, atol=RAW_ATOL, rtol=RAW_RTOL)
    ledger.compare("raw_loss_component", label + ".delta_alt_identity",
                   float(metrics["delta_L"]), float(alt["delta_L"]),
                   scale, atol=RAW_ATOL, rtol=RAW_RTOL)
    ledger.compare("raw_loss_component", label + ".C_mean_alt",
                   float(metrics["C_mean"]), float(alt["C_mean"]),
                   scale, atol=RAW_ATOL, rtol=RAW_RTOL)
    ledger.compare("raw_loss_component", label + ".C_center_alt",
                   float(metrics["C_center"]), float(alt["C_center"]),
                   scale, atol=RAW_ATOL, rtol=RAW_RTOL)
    ledger.compare("raw_loss_component", label + ".delta_from_losses",
                   float(metrics["delta_L"]), float(metrics["L5"] - metrics["L1"]),
                   scale, atol=RAW_ATOL, rtol=RAW_RTOL)


def decompose_vectors(y: Any, p5: Any, p1: Any, ledger: Ledger,
                      label: str, *, offset_control: bool = False) -> dict[str, Any]:
    """Compute direct and alternative d/a/b decompositions on one finite mask."""
    if len(y) == 0 or not (len(y) == len(p5) == len(p1)):
        raise AuditError(f"empty or mismatched vectors for {label}")
    e5 = y - p5
    e1 = y - p1
    if not (np.isfinite(e5).all() and np.isfinite(e1).all()):
        raise AuditError(f"nonfinite fitted residual on declared support for {label}")
    mu5 = float(np.mean(e5, dtype=np.float64))
    mu1 = float(np.mean(e1, dtype=np.float64))
    L5 = float(np.mean(e5 * e5, dtype=np.float64))
    L1 = float(np.mean(e1 * e1, dtype=np.float64))
    C_mean = mu5 * mu5 - mu1 * mu1
    centered5 = e5 - mu5
    centered1 = e1 - mu1
    C_center = float(
        np.mean(centered5 * centered5, dtype=np.float64)
        - np.mean(centered1 * centered1, dtype=np.float64)
    )
    delta_L = L5 - L1
    direct = {
        "L5": L5,
        "L1": L1,
        "delta_L": delta_L,
        "C_mean": float(C_mean),
        "C_center": C_center,
        "M_mean_center": float(C_mean - C_center),
        "valid_rows": int(len(y)),
    }
    d = p1 - p5
    a = float(np.mean(d, dtype=np.float64))
    b = d - a
    mean_b = float(np.mean(b, dtype=np.float64))
    C_mean_alt = 2.0 * a * mu5 - a * a
    C_center_alt = float(
        2.0 * np.mean(e5 * b, dtype=np.float64)
        - np.mean(b * b, dtype=np.float64)
    )
    alt = {
        "a": a,
        "mean_b": mean_b,
        "C_mean": float(C_mean_alt),
        "C_center": C_center_alt,
        "delta_L": float(C_mean_alt + C_center_alt),
    }
    compare_decomposition(ledger, label, direct, alt)
    ledger.compare("prediction_vector", label + ".mean_b_zero",
                   mean_b, 0.0, [float(np.max(np.abs(d)))],
                   atol=PRED_ATOL, rtol=PRED_RTOL)
    extra = None
    if offset_control:
        # The centered residual vectors should agree with each other; neither
        # vector is expected to be zero. Only centered prediction difference b
        # and the scalar C_center should be approximately zero.
        vector_difference = centered5 - centered1
        b_max = float(np.max(np.abs(b)))
        vector_max = float(np.max(np.abs(vector_difference)))
        identity_max = float(np.max(np.abs(vector_difference - b)))
        vector_scale = max(
            float(np.max(np.abs(centered5))),
            float(np.max(np.abs(centered1))),
        )
        vector_tolerance = RAW_ATOL + RAW_RTOL * vector_scale
        ledger.compare("offset_vector_invariance", label + ".offset_centered_prediction_difference",
                       b_max, 0.0, [vector_scale], atol=RAW_ATOL, rtol=RAW_RTOL)
        ledger.compare("offset_vector_invariance", label + ".offset_centered_residual_agreement",
                       vector_max, 0.0, [vector_scale], atol=RAW_ATOL, rtol=RAW_RTOL)
        ledger.compare("offset_vector_invariance", label + ".offset_b_matches_residual_difference",
                       identity_max, 0.0, [b_max, vector_max, vector_scale],
                       atol=RAW_ATOL, rtol=RAW_RTOL)
        offset_scale = raw_scale_values(direct)
        ledger.compare("raw_loss_component", label + ".offset_C_center_zero",
                       C_center, 0.0, offset_scale,
                       atol=RAW_ATOL, rtol=RAW_RTOL)
        extra = {
            "centered_residual_vectors_agree": vector_max <= vector_tolerance,
            "centered_residual_vector_max_abs_difference": vector_max,
            "centered_prediction_difference_b_max_abs": b_max,
            "prediction_residual_difference_identity_max_abs": identity_max,
            "prediction_residual_difference_identity_within_tolerance":
                identity_max <= RAW_ATOL + RAW_RTOL * max(b_max, vector_max, vector_scale),
            "centered_residual_max_abs": vector_scale,
            "neither_centered_residual_vector_is_expected_to_be_zero": True,
            "Ccenter_near_zero": abs(C_center) <= RAW_ATOL + RAW_RTOL * raw_scale(direct),
            "centered_residual_vector_tolerance": vector_tolerance,
        }
    direct["alternative_algebra"] = alt
    direct["offset_control"] = extra
    return direct


def safe_ratios(metrics: Mapping[str, float], ledger: Ledger, label: str) -> dict[str, Any]:
    l5 = float(metrics["L5"])
    if not math.isfinite(l5) or l5 <= 0.0:
        return {"status": "undefined_zero_loss_denominator", "reason": "L5_not_positive_finite"}
    r = float(metrics["delta_L"]) / l5
    cmean = float(metrics["C_mean"]) / l5
    ccenter = float(metrics["C_center"]) / l5
    dim_scale = dimensionless_scale_values(r, cmean + ccenter)
    ledger.compare("dimensionless", label + ".normalized_component_identity",
                   r, cmean + ccenter, dim_scale,
                   atol=DIM_ATOL, rtol=DIM_RTOL)
    return {
        "status": "defined",
        "R": r,
        "Cmean_over_L5": cmean,
        "Ccenter_over_L5": ccenter,
    }


def decode_names(value: Any) -> list[str]:
    result = []
    for item in np.asarray(value).tolist():
        if isinstance(item, bytes):
            result.append(item.decode("utf-8"))
        else:
            result.append(str(item))
    return result


def load_cell(npz: Any, cell_index: int, cell_meta: Mapping[str, Any],
              names: list[str], ledger: Ledger, sid: str) -> CellData:
    prefix = f"cell_{cell_index:02d}_"
    required = ["frames", "truth", "valid_truth", "predictions",
                "prediction_finite", "scorable_mask"]
    for suffix in required:
        key = prefix + suffix
        if key not in npz.files:
            raise AuditError(f"record {sid} NPZ lacks selected key {key}")
    frames = np.asarray(npz[prefix + "frames"], dtype=np.int64)
    truth = np.asarray(npz[prefix + "truth"], dtype=np.float64)
    valid = np.asarray(npz[prefix + "valid_truth"], dtype=bool)
    predictions = np.asarray(npz[prefix + "predictions"], dtype=np.float64)
    prediction_finite = np.asarray(npz[prefix + "prediction_finite"], dtype=bool)
    scorable = np.asarray(npz[prefix + "scorable_mask"], dtype=bool)
    if frames.ndim != 1 or truth.shape != (len(frames), len(names)):
        raise AuditError(f"record {sid} selected cell has invalid frame/truth shape")
    if valid.shape != truth.shape:
        raise AuditError(f"record {sid} selected cell has invalid valid_truth shape")
    expected_prediction_shape = (len(FIT_ARMS), len(frames), len(names))
    if predictions.shape != expected_prediction_shape:
        raise AuditError(f"record {sid} selected cell has invalid prediction shape")
    if prediction_finite.shape != expected_prediction_shape or scorable.shape != expected_prediction_shape:
        raise AuditError(f"record {sid} selected cell has invalid prediction mask shape")
    ledger.condition(
        f"{sid}.{cell_meta.get('cell_id')}.valid_truth_finite",
        bool(np.array_equal(valid, np.isfinite(truth))),
    )
    ledger.condition(
        f"{sid}.{cell_meta.get('cell_id')}.prediction_finite_matches_values",
        bool(np.array_equal(prediction_finite, np.isfinite(predictions))),
    )
    expected_scorable = np.broadcast_to(valid[None, :, :], expected_prediction_shape)
    ledger.condition(
        f"{sid}.{cell_meta.get('cell_id')}.scorable_mask_matches_truth",
        bool(np.array_equal(scorable, expected_scorable)),
    )
    if not (
        np.array_equal(valid, np.isfinite(truth))
        and np.array_equal(prediction_finite, np.isfinite(predictions))
        and np.array_equal(scorable, expected_scorable)
    ):
        raise AuditError(f"record {sid} selected cell mask topology is inconsistent")
    return CellData(
        cell_id=str(cell_meta.get("cell_id")),
        frames=frames,
        truth=truth,
        valid_truth=valid,
        predictions=predictions,
        prediction_finite=prediction_finite,
        scorable_mask=scorable,
        metadata=cell_meta,
    )


def status_for(cell: CellData, channel: str, arm: str, ledger: Ledger,
               sid: str) -> tuple[str, str, Mapping[str, Any]]:
    per_channel = cell.metadata.get("per_channel", {})
    channel_report = per_channel.get(channel, {}) if isinstance(per_channel, dict) else {}
    fit_set = channel_report.get("fit_statuses", {}) if isinstance(channel_report, dict) else {}
    fit_entry = fit_set.get(arm) if isinstance(fit_set, dict) else None
    score_channels = cell.metadata.get("channel_scores", {})
    score_set = score_channels.get(channel, {}) if isinstance(score_channels, dict) else {}
    score_entry = score_set.get(arm) if isinstance(score_set, dict) else None
    if not isinstance(fit_entry, dict) or not isinstance(score_entry, dict):
        raise AuditError(f"record {sid} lacks saved status for {cell.cell_id}/{channel}/{arm}")
    fit_status = str(fit_entry.get("status", "missing_status"))
    score_status = str(score_entry.get("status", "missing_status"))
    ledger.status_counts[f"fit:{fit_status}"] += 1
    ledger.status_counts[f"score:{score_status}"] += 1
    return fit_status, score_status, score_entry


def validate_cell_pair(cell1: CellData, cell5: CellData, sid: str, ledger: Ledger) -> None:
    ledger.condition(f"{sid}.late_frames_equal_ell1_ell5",
                     bool(np.array_equal(cell1.frames, cell5.frames)))
    ledger.condition(f"{sid}.late_truth_equal_ell1_ell5",
                     bool(np.array_equal(cell1.truth, cell5.truth, equal_nan=True)))
    ledger.condition(f"{sid}.late_valid_truth_equal_ell1_ell5",
                     bool(np.array_equal(cell1.valid_truth, cell5.valid_truth)))
    if not (np.array_equal(cell1.frames, cell5.frames)
            and np.array_equal(cell1.truth, cell5.truth, equal_nan=True)
            and np.array_equal(cell1.valid_truth, cell5.valid_truth)):
        raise AuditError(f"record {sid} ell=1/5 target frames/truth/support differ")


def selected_channel_support(
    sid: str,
    names: list[str],
    cells: Mapping[str, CellData],
    required_roles: list[tuple[str, str]],
    ledger: Ledger,
) -> dict[str, Any]:
    """Apply the frozen E5 group rule without changing target masks."""
    index = {name: position for position, name in enumerate(names)}
    present = [name for name in names if name in PRIMARY_CHANNELS]
    matched: list[str] = []
    channel_counts: Counter[str] = Counter()
    failure_causes: list[dict[str, Any]] = []
    excluded_status_counts: Counter[str] = Counter()
    valid_counts: list[int] = []
    absent_count = len(PRIMARY_CHANNELS) - len(present)
    channel_counts["absent_label"] += absent_count
    excluded_status_counts["absent_label"] += absent_count
    for name in present:
        channel = index[name]
        n_valid = int(cells["ell1"].valid_truth[:, channel].sum())
        valid_counts.append(n_valid)
        ok = n_valid >= MIN_TARGET_ROWS
        if not ok:
            channel_counts["insufficient_assessment"] += 1
            excluded_status_counts["insufficient_assessment"] += 1
        channel_failure: list[dict[str, Any]] = []
        channel_statuses: list[tuple[str, str, Mapping[str, Any]]] = []
        for cell_key, arm in required_roles:
            cell = cells[cell_key]
            fit_status, score_status, score_entry = status_for(cell, name, arm, ledger, sid)
            channel_statuses.append((fit_status, score_status, score_entry))
            if fit_status == "numerical_failure" or score_status == "numerical_failure":
                channel_failure.append({
                    "channel": name,
                    "cell_id": cell.cell_id,
                    "arm": arm,
                    "fit_status": fit_status,
                    "score_status": score_status,
                    "reason": "saved_numerical_failure",
                })
                continue
            if fit_status == "fitted" and score_status == "scored":
                prediction = cell.predictions[ARM_INDEX[arm], :, channel]
                if not bool(np.isfinite(prediction[cell.valid_truth[:, channel]]).all()):
                    channel_failure.append({
                        "channel": name,
                        "cell_id": cell.cell_id,
                        "arm": arm,
                        "fit_status": fit_status,
                        "score_status": score_status,
                        "reason": "nonfinite_fitted_prediction_on_valid_truth",
                    })
            else:
                ok = False
                excluded_status_counts[f"fit={fit_status};score={score_status}"] += 1
        if channel_failure:
            failure_causes.extend(channel_failure)
            channel_counts["numerical_failure"] += 1
            ok = False
        if ok and len(channel_statuses) == len(required_roles):
            all_supported = all(
                fit == "fitted" and score == "scored"
                for fit, score, _ in channel_statuses
            )
            if all_supported:
                matched.append(name)
                channel_counts["scored"] += 1
            else:
                channel_counts["insufficient_support"] += 1
        elif not channel_failure and n_valid >= MIN_TARGET_ROWS:
            channel_counts["insufficient_support"] += 1
    if matched:
        status = "scored"
    elif failure_causes:
        status = "numerical_failure"
    elif not present:
        status = "absent_label"
    else:
        status = "insufficient_support"
    ledger.status_counts[f"case_support:{status}"] += 1
    return {
        "status": status,
        "expected_channels": len(PRIMARY_CHANNELS),
        "observed_channels": len(present),
        "matched_channels": len(matched),
        "matched_channel_names": matched,
        "mask_sha256": record_mask_sha256(cells, names, matched),
        "coverage_fraction_of_expected": len(matched) / len(PRIMARY_CHANNELS),
        "valid_target_rows_min_matched": min(
            (int(cells["ell1"].valid_truth[:, index[name]].sum()) for name in matched),
            default=None,
        ),
        "valid_target_rows_max_matched": max(
            (int(cells["ell1"].valid_truth[:, index[name]].sum()) for name in matched),
            default=None,
        ),
        "channel_status_counts": dict(sorted(channel_counts.items())),
        "excluded_status_counts": dict(sorted(excluded_status_counts.items())),
        "failure_causes": failure_causes,
        "observed_valid_target_row_range": (
            [min(valid_counts), max(valid_counts)] if valid_counts else None
        ),
    }


def compare_saved_channel_mse(ledger: Ledger, label: str, value: float,
                              score_entry: Mapping[str, Any],
                              metric_scale: Iterable[float]) -> None:
    reference = score_entry.get("mse")
    if reference is None:
        ledger.condition(label + ".saved_mse_present", False, {"status": score_entry.get("status")})
        return
    scale_values = list(metric_scale) + [float(value), float(reference)]
    ledger.compare("raw_loss_component", label + ".saved_mse", value,
                   float(reference), scale_values, atol=RAW_ATOL, rtol=RAW_RTOL)


def aggregate_channel_metrics(
    sid: str,
    cells: Mapping[str, CellData],
    names: list[str],
    matched: list[str],
    arms: tuple[str, ...],
    ledger: Ledger,
    label: str,
    *,
    offset_control: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    name_index = {name: index for index, name in enumerate(names)}
    per_arm_channels: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    offset_checks: list[dict[str, Any]] = []
    for name in matched:
        channel = name_index[name]
        valid = cells["ell1"].valid_truth[:, channel]
        y = cells["ell1"].truth[valid, channel]
        for arm in arms:
            p5 = cells["ell5"].predictions[ARM_INDEX[arm], valid, channel]
            p1 = cells["ell1"].predictions[ARM_INDEX[arm], valid, channel]
            channel_result = decompose_vectors(
                y, p5, p1, ledger, f"{label}.{name}.{arm}",
                offset_control=offset_control and arm == OFFSET,
            )
            per_arm_channels[arm].append(channel_result)
            saved5 = cells["ell5"].metadata["channel_scores"][name][arm]
            saved1 = cells["ell1"].metadata["channel_scores"][name][arm]
            compare_saved_channel_mse(
                ledger, f"{label}.{name}.{arm}.ell5",
                float(channel_result["L5"]), saved5,
                raw_scale_values(channel_result),
            )
            compare_saved_channel_mse(
                ledger, f"{label}.{name}.{arm}.ell1",
                float(channel_result["L1"]), saved1,
                raw_scale_values(channel_result),
            )
            if offset_control and arm == OFFSET:
                offset_checks.append(channel_result["offset_control"] or {})
    if any(not values for values in per_arm_channels.values()):
        raise AuditError(f"record {sid} {label} lacks a matched arm channel")
    group_metrics: dict[str, Any] = {}
    for arm, values in per_arm_channels.items():
        averaged = {
            key: float(np.mean([float(item[key]) for item in values], dtype=np.float64))
            for key in ("L5", "L1", "delta_L", "C_mean", "C_center")
        }
        averaged["M_mean_center"] = averaged["C_mean"] - averaged["C_center"]
        averaged["valid_rows_channel_min"] = min(int(item["valid_rows"]) for item in values)
        averaged["valid_rows_channel_max"] = max(int(item["valid_rows"]) for item in values)
        group_metrics[arm] = averaged
        group_scale = raw_scale_values(averaged)
        ledger.compare("raw_loss_component", f"{label}.{arm}.group_delta_identity",
                       averaged["delta_L"], averaged["C_mean"] + averaged["C_center"],
                       group_scale, atol=RAW_ATOL, rtol=RAW_RTOL)
        ledger.compare("raw_loss_component", f"{label}.{arm}.group_delta_from_losses",
                       averaged["delta_L"], averaged["L5"] - averaged["L1"],
                       group_scale, atol=RAW_ATOL, rtol=RAW_RTOL)
        channel_m = float(np.mean([float(item["M_mean_center"]) for item in values], dtype=np.float64))
        ledger.compare("raw_loss_component", f"{label}.{arm}.group_M_average_identity",
                       averaged["M_mean_center"], channel_m,
                       group_scale + [channel_m], atol=RAW_ATOL, rtol=RAW_RTOL)
    centered_pair = None
    if GAIN in group_metrics and PHASE in group_metrics:
        gain_by_channel = per_arm_channels[GAIN]
        phase_by_channel = per_arm_channels[PHASE]
        paired_values = [float(gain["C_center"]) - float(phase["C_center"])
                         for gain, phase in zip(gain_by_channel, phase_by_channel)]
        paired = float(np.mean(paired_values, dtype=np.float64))
        paired_from_group = (
            float(group_metrics[GAIN]["C_center"])
            - float(group_metrics[PHASE]["C_center"])
        )
        pair_scale = (
            raw_scale_values(group_metrics[GAIN])
            + raw_scale_values(group_metrics[PHASE])
            + [paired, paired_from_group]
        )
        ledger.compare("raw_loss_component", label + ".paired_centered_difference_aggregation",
                       paired, paired_from_group, pair_scale,
                       atol=RAW_ATOL, rtol=RAW_RTOL)
        centered_pair = {
            "B_centered_gain_minus_phase": paired,
            "units": "prefix_normalized_Y_squared_MSE",
        }
    control = None
    if offset_control:
        offset_metrics = group_metrics[OFFSET]
        offset_scale = raw_scale_values(offset_metrics)
        centered_residual_max = max(
            (float(item.get("centered_residual_max_abs", 0.0)) for item in offset_checks),
            default=None,
        )
        centered_vector_max = max(
            (float(item.get("centered_residual_vector_max_abs_difference", 0.0))
             for item in offset_checks),
            default=None,
        )
        centered_prediction_max = max(
            (float(item.get("centered_prediction_difference_b_max_abs", 0.0))
             for item in offset_checks),
            default=None,
        )
        centered_identity_max = max(
            (float(item.get("prediction_residual_difference_identity_max_abs", 0.0))
             for item in offset_checks),
            default=None,
        )
        vector_tolerance = (
            RAW_ATOL + RAW_RTOL * centered_residual_max
            if centered_residual_max is not None else None
        )
        vector_agrees = (
            centered_vector_max is not None
            and vector_tolerance is not None
            and centered_vector_max <= vector_tolerance
        )
        if centered_vector_max is not None and centered_residual_max is not None:
            ledger.compare(
                "offset_vector_invariance", label + ".offset_group_centered_residual_agreement",
                centered_vector_max, 0.0, [centered_residual_max],
                atol=RAW_ATOL, rtol=RAW_RTOL,
            )
        ledger.compare(
            "raw_loss_component", label + ".offset_group_C_center_zero",
            offset_metrics["C_center"], 0.0, offset_scale,
            atol=RAW_ATOL, rtol=RAW_RTOL,
        )
        ccenter_tolerance = RAW_ATOL + RAW_RTOL * raw_scale(offset_metrics)
        control = {
            "centered_residual_max_abs": centered_residual_max,
            "centered_residuals_nonzero": (
                centered_residual_max is not None and centered_residual_max > 0.0
            ),
            "centered_residuals_are_tested_for_agreement_not_zero": True,
            "centered_residual_vectors_agree": vector_agrees,
            "centered_residual_vector_max_abs_difference": centered_vector_max,
            "centered_residual_vector_tolerance": vector_tolerance,
            "centered_prediction_difference_b_max_abs": centered_prediction_max,
            "prediction_residual_difference_identity_max_abs": centered_identity_max,
            "prediction_residual_difference_identity_within_tolerance": all(
                item.get("prediction_residual_difference_identity_within_tolerance", False)
                for item in offset_checks
            ),
            "Ccenter_near_zero": (
                abs(float(offset_metrics["C_center"])) <= ccenter_tolerance
            ),
            "Ccenter_tolerance": ccenter_tolerance,
            "neither_centered_residual_vector_is_expected_to_be_zero": True,
        }
    return group_metrics, {
        "paired_centered_difference": centered_pair,
        "offset_procedural_control": control,
    }


def run_case(sid: str, cells: Mapping[str, CellData], names: list[str],
             required_roles: list[tuple[str, str]], arms: tuple[str, ...],
             ledger: Ledger, label: str, *, offset_control: bool = False) -> dict[str, Any]:
    support = selected_channel_support(sid, names, cells, required_roles, ledger)
    result: dict[str, Any] = {"support": support, "by_arm": None, "contrasts": None}
    if support["status"] == "numerical_failure":
        return result
    if support["status"] != "scored":
        return result
    by_arm, diagnostics = aggregate_channel_metrics(
        sid, cells, names, support["matched_channel_names"], arms, ledger, label,
        offset_control=offset_control,
    )
    result["by_arm"] = by_arm
    result["contrasts"] = diagnostics
    return result
def run_bridge_case(sid: str, cells: Mapping[str, CellData], names: list[str],
                    required_roles: list[tuple[str, str]], ledger: Ledger,
                    label: str) -> dict[str, Any]:
    """Compute gain-own-mask components needed for M and the E5 R bridge."""
    support = selected_channel_support(sid, names, cells, required_roles, ledger)
    result: dict[str, Any] = {"support": support, "metrics": None}
    if support["status"] != "scored":
        return result
    by_arm, _ = aggregate_channel_metrics(
        sid, cells, names, support["matched_channel_names"], (GAIN,), ledger, label
    )
    result["metrics"] = by_arm[GAIN]
    return result


def aggregate_animal_bridge(animal: str, anesthesia: int,
                            animal_records: list[Mapping[str, Any]],
                            ledger: Ledger, label: str) -> dict[str, Any]:
    records = list(animal_records)
    metric_rows = []
    missing = []
    numerical_failure = False
    for record in records:
        case = record.get("gain_own_R_bridge", {})
        if case.get("support", {}).get("status") == "numerical_failure":
            numerical_failure = True
        metrics = case.get("metrics")
        if case.get("support", {}).get("status") != "scored" or not isinstance(metrics, dict):
            missing.append(str(record["sample_id"]))
        else:
            metric_rows.append(metrics)
    if not records or missing:
        return {
            "animal": animal,
            "AN": f"AN{anesthesia}",
            "status": "numerical_failure" if numerical_failure else "undefined",
            "reason": "numerical_failure" if numerical_failure else "missing_record_support",
            "records": [str(record["sample_id"]) for record in records],
            "record_count": len(records),
            "missing_record_support": missing,
            "metrics": None,
            "normalized_components": {"status": "undefined"},
            "R_bridge": {"status": "undefined", "value": None},
        }
    fields = ("L5", "L1", "delta_L", "C_mean", "C_center")
    averaged = {
        key: float(np.mean([float(row[key]) for row in metric_rows], dtype=np.float64))
        for key in fields
    }
    averaged["M"] = averaged["C_mean"] - averaged["C_center"]
    scale = raw_scale_values(averaged)
    ledger.compare("raw_loss_component", label + ".animal_delta_from_losses",
                   averaged["delta_L"], averaged["L5"] - averaged["L1"], scale,
                   atol=RAW_ATOL, rtol=RAW_RTOL)
    ledger.compare("raw_loss_component", label + ".animal_delta_identity",
                   averaged["delta_L"], averaged["C_mean"] + averaged["C_center"], scale,
                   atol=RAW_ATOL, rtol=RAW_RTOL)
    ledger.compare("raw_loss_component", label + ".animal_M_identity",
                   averaged["M"], averaged["C_mean"] - averaged["C_center"], scale,
                   atol=RAW_ATOL, rtol=RAW_RTOL)
    ratios = safe_ratios(averaged, ledger, label)
    r_bridge = {
        "status": ratios["status"],
        "value": ratios.get("R"),
    }
    return {
        "animal": animal,
        "AN": f"AN{anesthesia}",
        "status": "defined",
        "reason": "",
        "records": [str(record["sample_id"]) for record in records],
        "record_count": len(records),
        "record_mask_sha256": [
            str(record["gain_own_R_bridge"]["support"]["mask_sha256"])
            for record in records
        ],
        "missing_record_support": [],
        "metrics": averaged,
        "normalized_components": ratios,
        "R_bridge": r_bridge,
    }

def load_record_cells(npz_payload: bytes, metadata: Mapping[str, Any],
                      sid: str, ledger: Ledger) -> tuple[list[str], dict[str, CellData]]:
    names = decode_names_from_npz(npz_payload, sid)
    cell_items = metadata.get("cells")
    if not isinstance(cell_items, list) or len(cell_items) != 11:
        raise AuditError(f"record {sid} metadata must have the frozen 11-cell list")
    indexes: dict[str, int] = {}
    for index, item in enumerate(cell_items):
        if not isinstance(item, dict) or not isinstance(item.get("cell_id"), str):
            raise AuditError(f"record {sid} has malformed cell metadata at index {index}")
        cell_id = str(item["cell_id"])
        if cell_id in indexes:
            raise AuditError(f"record {sid} has duplicate cell ID {cell_id}")
        indexes[cell_id] = index
    selected = {}
    for ell in (1, 5):
        cell_id = f"{sid}|late|ell{ell}"
        if cell_id not in indexes:
            raise AuditError(f"record {sid} lacks selected late ell={ell} cell {cell_id}")
        selected[f"ell{ell}"] = (indexes[cell_id], cell_items[indexes[cell_id]])
    # Only selected late ell=1/5 arrays are loaded. The remaining 9 cells are
    # not numerically reconstructed or scored by this diagnostic.
    with np.load(io.BytesIO(npz_payload), allow_pickle=False) as archive:
        npz_names = decode_names(archive["names"])
        if npz_names != names:
            raise AuditError(f"record {sid} NPZ channel names changed between reads")
        cells = {
            key: load_cell(archive, index, cell_meta, names, ledger, sid)
            for key, (index, cell_meta) in selected.items()
        }
    validate_cell_pair(cells["ell1"], cells["ell5"], sid, ledger)
    return names, cells


def decode_names_from_npz(payload: bytes, sid: str) -> list[str]:
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        if "names" not in archive.files:
            raise AuditError(f"record {sid} NPZ lacks channel-name array")
        names = decode_names(archive["names"])
    if len(names) != len(set(names)):
        raise AuditError(f"record {sid} channel names are not unique")
    return names


def process_record(entry: Mapping[str, Any], reader: ReadOnlyArchive,
                   ledger: Ledger) -> dict[str, Any]:
    sid = str(entry.get("sample_id"))
    arrays_path = str(entry.get("arrays_path", ""))
    metadata_path = str(entry.get("metadata_path", ""))
    require(bool(re.fullmatch(r"records/sample_[0-9]+\.npz", arrays_path)),
            f"record {sid} arrays path is outside expected archive schema")
    require(bool(re.fullmatch(r"records/sample_[0-9]+\.json", metadata_path)),
            f"record {sid} metadata path is outside expected archive schema")
    metadata_payload = reader.bytes(metadata_path, {
        "bytes": entry.get("metadata_bytes"),
        "sha256": entry.get("metadata_sha256"),
    })
    arrays_payload = reader.bytes(arrays_path, {
        "bytes": entry.get("arrays_bytes"),
        "sha256": entry.get("arrays_sha256"),
    })
    metadata = json.loads(metadata_payload.decode("utf-8"))
    if metadata.get("schema") != "toyoshima_e5_record_evidence_v1":
        raise AuditError(f"record {sid} metadata schema mismatch")
    ledger.exact(f"record_{sid}.sample_id", str(metadata.get("sample_id")), sid)
    if str(metadata.get("sample_id")) != sid:
        raise AuditError(f"record {sid} metadata identity mismatch")
    require(metadata.get("animal") is not None, f"record {sid} metadata lacks animal ID")
    animal = str(metadata["animal"])
    anesthesia = int(metadata.get("anesthesia", -1))
    if anesthesia not in (0, 1):
        raise AuditError(f"record {sid} has unsupported anesthesia stratum")
    ledger.exact(f"record_{sid}.manifest_animal", animal, str(entry.get("animal")))
    ledger.exact(f"record_{sid}.manifest_anesthesia", anesthesia, int(entry.get("anesthesia", -1)))
    ledger.exact(f"record_{sid}.manifest_N", int(metadata.get("N", -1)), int(entry.get("N", -2)))
    if (
        animal != str(entry.get("animal"))
        or anesthesia != int(entry.get("anesthesia", -1))
        or int(metadata.get("N", -1)) != int(entry.get("N", -2))
    ):
        raise AuditError(f"record {sid} identity/stratum/N differs from manifest")
    names, cells = load_record_cells(arrays_payload, metadata, sid, ledger)
    required_common = [
        (cell_key, arm)
        for cell_key in ("ell1", "ell5")
        for arm in (GAIN, PHASE)
    ]
    common = run_case(
        sid, cells, names, required_common, (GAIN, PHASE), ledger,
        f"record_{sid}.common_gain_phase",
    )
    offset_roles = [(cell_key, OFFSET) for cell_key in ("ell1", "ell5")]
    offset = run_case(
        sid, cells, names, offset_roles, (OFFSET,), ledger,
        f"record_{sid}.offset_own", offset_control=True,
    )
    bridge_roles = [(cell_key, GAIN) for cell_key in ("ell1", "ell5")]
    bridge = run_bridge_case(
        sid, cells, names, bridge_roles, ledger, f"record_{sid}.gain_bridge"
    )
    record_status = common["support"]["status"]
    return {
        "sample_id": sid,
        "animal": animal,
        "anesthesia": anesthesia,
        "AN": f"AN{anesthesia}",
        "stratum": f"AN{anesthesia}",
        "N": int(metadata["N"]),
        "late_cells": {key: cells[key].cell_id for key in ("ell1", "ell5")},
        "late_geometry_status": "verified",
        "record_json_sha256": str(entry["metadata_sha256"]),
        "record_npz_sha256": str(entry["arrays_sha256"]),
        "status": record_status,
        "record_arm_case_count": 3,
        "channel_names_present": [name for name in PRIMARY_CHANNELS if name in names],
        "record_arm_cases": {
            "gain_phase_common": common,
            "offset_own": offset,
        },
        "gain_own_R_bridge": bridge,
    }


def record_case_metrics(record: Mapping[str, Any], case_name: str,
                        arm: str) -> Mapping[str, Any] | None:
    case = record.get("record_arm_cases", {}).get(case_name, {})
    values = case.get("by_arm")
    if case.get("support", {}).get("status") != "scored" or not isinstance(values, dict):
        return None
    return values.get(arm)
def aggregate_animal_case(animal: str, anesthesia: int,
                          animal_records: list[Mapping[str, Any]],
                          case_name: str, arm: str,
                          ledger: Ledger, label: str,
                          *, include_m: bool = True,
                          include_ratios: bool = True) -> dict[str, Any]:
    records = list(animal_records)
    metric_rows = []
    missing = []
    numerical_failure = False
    for record in records:
        case = record.get("record_arm_cases", {}).get(case_name, {})
        if case.get("support", {}).get("status") == "numerical_failure":
            numerical_failure = True
        metric = record_case_metrics(record, case_name, arm)
        if metric is None:
            missing.append(str(record["sample_id"]))
        else:
            metric_rows.append(metric)
    if not records or missing:
        return {
            "animal": animal,
            "AN": f"AN{anesthesia}",
            "status": "numerical_failure" if numerical_failure else "undefined",
            "reason": "numerical_failure" if numerical_failure else "missing_record_support",
            "records": [str(record["sample_id"]) for record in records],
            "record_count": len(records),
            "missing_record_support": missing,
            "metrics": None,
            "normalized_components": {"status": "undefined"},
        }
    fields = ("L5", "L1", "delta_L", "C_mean", "C_center")
    averaged = {
        field: float(np.mean([float(item[field]) for item in metric_rows], dtype=np.float64))
        for field in fields
    }
    raw_values = raw_scale_values(averaged)
    ledger.compare("raw_loss_component", label + ".animal_delta_from_losses",
                   averaged["delta_L"], averaged["L5"] - averaged["L1"],
                   raw_values, atol=RAW_ATOL, rtol=RAW_RTOL)
    ledger.compare("raw_loss_component", label + ".animal_delta_identity",
                   averaged["delta_L"], averaged["C_mean"] + averaged["C_center"],
                   raw_values, atol=RAW_ATOL, rtol=RAW_RTOL)
    if include_m:
        averaged["M"] = averaged["C_mean"] - averaged["C_center"]
        ledger.compare(
            "raw_loss_component", label + ".animal_M_identity",
            averaged["M"], averaged["C_mean"] - averaged["C_center"],
            raw_values + [averaged["M"]], atol=RAW_ATOL, rtol=RAW_RTOL,
        )
    ratios = safe_ratios(averaged, ledger, label) if include_ratios else {
        "status": "not_applicable"
    }
    return {
        "animal": animal,
        "AN": f"AN{anesthesia}",
        "status": "defined",
        "reason": "",
        "records": [str(record["sample_id"]) for record in records],
        "record_count": len(records),
        "record_mask_sha256": [
            str(record["record_arm_cases"][case_name]["support"]["mask_sha256"])
            for record in records
        ],
        "missing_record_support": [],
        "metrics": averaged,
        "normalized_components": ratios,
    }


def summarize_animals(records: list[Mapping[str, Any]], ledger: Ledger,
                      reference_rollups: Mapping[str, Any] | None,
                      mode: str) -> dict[str, Any]:
    if reference_rollups is None:
        raise AuditError("saved E5 rollup is required for fixed-cohort animal denominators")
    by_stratum_animal: dict[tuple[int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_stratum_animal[(int(record["anesthesia"]), str(record["animal"]))].append(record)
    denominators = {"AN0": 11, "AN1": 8}
    by_an: dict[str, Any] = {}
    all_animals: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}

    def producer_case(internal: Mapping[str, Any], *, include_m: bool,
                      include_ratios: bool) -> dict[str, Any]:
        if internal.get("status") != "defined":
            return {
                "status": "undefined_support",
                "reason": internal.get("reason", "one_or_more_repeated_records_undefined"),
                "record_count": int(internal.get("record_count", 0)),
                "record_statuses": [
                    "scored" if internal.get("status") == "defined"
                    else str(internal.get("status", "undefined"))
                ],
            }
        metrics = internal["metrics"]
        result: dict[str, Any] = {
            "status": "scored",
            "L5": float(metrics["L5"]),
            "L1": float(metrics["L1"]),
            "DeltaL": float(metrics["delta_L"]),
            "Cmean": float(metrics["C_mean"]),
            "Ccenter": float(metrics["C_center"]),
            "identity_residual": float(
                metrics["delta_L"] - (metrics["C_mean"] + metrics["C_center"])
            ),
            "record_count": int(internal["record_count"]),
            "record_mask_sha256": list(internal.get("record_mask_sha256", [])),
        }
        raw_scale = raw_scale_values({
            "L5": result["L5"], "L1": result["L1"], "delta_L": result["DeltaL"],
            "C_mean": result["Cmean"], "C_center": result["Ccenter"],
        })
        raw_scale.append(result["Cmean"] + result["Ccenter"])
        result["identity_tolerance"] = RAW_ATOL + RAW_RTOL * max(
            [abs(value) for value in raw_scale], default=0.0
        )
        if include_m:
            result["M"] = float(metrics["M"])
            result["M_identity_residual"] = result["M"] - (
                result["Cmean"] - result["Ccenter"]
            )
            result["M_identity_tolerance"] = RAW_ATOL + RAW_RTOL * max(
                [abs(value) for value in raw_scale + [result["M"]]], default=0.0
            )
        if include_ratios:
            ratios = internal["normalized_components"]
            result["ratio_status"] = ratios["status"]
            if ratios["status"] == "defined":
                result.update({
                    "R": float(ratios["R"]),
                    "Cmean_over_L5": float(ratios["Cmean_over_L5"]),
                    "Ccenter_over_L5": float(ratios["Ccenter_over_L5"]),
                })
                ratio_sum = result["Cmean_over_L5"] + result["Ccenter_over_L5"]
                result["ratio_identity_residual"] = result["R"] - ratio_sum
                result["ratio_identity_tolerance"] = DIM_ATOL + DIM_RTOL * max(
                    abs(result["R"]), abs(ratio_sum)
                )
            else:
                result.update({"R": None, "Cmean_over_L5": None, "Ccenter_over_L5": None})
        return result

    def dominance_category(metrics: Mapping[str, Any]) -> str | None:
        if metrics.get("status") != "scored" or float(metrics["DeltaL"]) <= 0.0:
            return None
        mean_magnitude = abs(float(metrics["Cmean"]))
        center_magnitude = abs(float(metrics["Ccenter"]))
        if mean_magnitude > center_magnitude:
            return "mean"
        if center_magnitude > mean_magnitude:
            return "center"
        return "tie"

    saved_by_anesthesia = reference_rollups.get("by_anesthesia", {})
    context_arms = {
        "common_four_prediction_mask": (
            ("input_gain_primary", "gain_common"),
            ("phase_template_control", "phase_common"),
        ),
        "gain_e5_R_bridge": (("input_gain_primary", "gain_bridge"),),
        "offset_procedural_control": (("offset_only", "offset_own"),),
    }
    for anesthesia in (0, 1):
        stratum = f"AN{anesthesia}"
        denominator = denominators[stratum]
        saved_group = (
            saved_by_anesthesia.get(stratum, {}).get("groups", {})
            .get("prespecified_sensory", {}).get("loss_first_contrasts", {})
            .get("R_late_5vs1", {})
        )
        if not isinstance(saved_group, Mapping):
            raise AuditError(f"saved E5 rollup lacks primary {stratum} cohort")
        eligible = saved_group.get("animals")
        if not isinstance(eligible, list):
            raise AuditError(f"saved E5 rollup lacks primary {stratum} animal rows")
        animal_ids = sorted(
            (str(row.get("animal")) for row in eligible if isinstance(row, Mapping)),
            key=int,
        )
        ledger.exact(f"cohort.{stratum}.animal_count", len(animal_ids), denominator)
        rows: list[dict[str, Any]] = []
        for animal in animal_ids:
            animal_records = by_stratum_animal.get((anesthesia, animal), [])
            arm_metrics = {
                "gain_common": aggregate_animal_case(
                    animal, anesthesia, animal_records, "gain_phase_common", GAIN,
                    ledger, f"{stratum}.{animal}.gain_common",
                ),
                "phase_common": aggregate_animal_case(
                    animal, anesthesia, animal_records, "gain_phase_common", PHASE,
                    ledger, f"{stratum}.{animal}.phase_common",
                ),
                "offset_own": aggregate_animal_case(
                    animal, anesthesia, animal_records, "offset_own", OFFSET,
                    ledger, f"{stratum}.{animal}.offset_own",
                    include_m=False, include_ratios=False,
                ),
                "gain_bridge": aggregate_animal_bridge(
                    animal, anesthesia, animal_records, ledger,
                    f"{stratum}.{animal}.gain_bridge",
                ),
            }
            contexts: dict[str, Any] = {}
            for context, arms in context_arms.items():
                contexts[context] = {}
                for producer_arm, internal_arm in arms:
                    include_m = context != "offset_procedural_control"
                    include_ratios = context != "offset_procedural_control"
                    if internal_arm == "gain_bridge":
                        include_m = include_ratios = True
                    contexts[context][producer_arm] = producer_case(
                        arm_metrics[internal_arm],
                        include_m=include_m,
                        include_ratios=include_ratios,
                    )

            gain = arm_metrics["gain_common"]
            phase_arm = arm_metrics["phase_common"]
            if gain["status"] == "defined" and phase_arm["status"] == "defined":
                gain_metrics = gain["metrics"]
                phase_metrics = phase_arm["metrics"]
                b_value = float(gain_metrics["C_center"] - phase_metrics["C_center"])
                record_b_values = [
                    float(
                        record["record_arm_cases"]["gain_phase_common"]["contrasts"]
                        ["paired_centered_difference"]["B_centered_gain_minus_phase"]
                    )
                    for record in animal_records
                ]
                record_b_mean = float(np.mean(record_b_values, dtype=np.float64))
                b_scale = (
                    raw_scale_values(gain_metrics) + raw_scale_values(phase_metrics)
                    + [b_value, record_b_mean]
                )
                ledger.compare(
                    "raw_loss_component", f"{stratum}.{animal}.B_record_average",
                    b_value, record_b_mean, b_scale, atol=RAW_ATOL, rtol=RAW_RTOL,
                )
                b_identity_residual = b_value - (
                    gain_metrics["C_center"] - phase_metrics["C_center"]
                )
                b_tolerance = RAW_ATOL + RAW_RTOL * max(
                    abs(value) for value in b_scale
                )
                paired_b = {
                    "status": "scored",
                    "value": b_value,
                    "identity_residual": b_identity_residual,
                    "units": "normalized_Y_squared_MSE",
                    "pairing": (
                        "same_animal_common_four_prediction_mask_after_record_and_channel_loss_averaging"
                    ),
                    "tolerance": b_tolerance,
                }
            else:
                paired_b = {
                    "status": "undefined_support",
                    "value": None,
                    "reason": "gain_or_phase_common_mask_support_undefined",
                    "units": "normalized_Y_squared_MSE",
                }
            directions: dict[str, Any] = {}
            for context, arms in context_arms.items():
                if context == "offset_procedural_control":
                    continue
                directions[context] = {}
                for producer_arm, _ in arms:
                    metric = contexts[context][producer_arm]
                    if metric.get("status") != "scored":
                        directions[context][producer_arm] = {
                            "M_direction": None,
                            "positive_total_recency": None,
                            "absolute_magnitude_dominance": None,
                        }
                        continue
                    m_value = float(metric["M"])
                    directions[context][producer_arm] = {
                        "M_direction": (
                            "positive" if m_value > 0.0
                            else "negative" if m_value < 0.0
                            else "exact_zero"
                        ),
                        "positive_total_recency": bool(float(metric["DeltaL"]) > 0.0),
                        "absolute_magnitude_dominance": dominance_category(metric),
                    }
            b_value = paired_b.get("value")
            directions["B_centered_gain_minus_phase"] = {
                "direction": (
                    "undefined" if b_value is None
                    else "positive" if float(b_value) > 0.0
                    else "negative" if float(b_value) < 0.0
                    else "exact_zero"
                )
            }
            row = {
                "stratum": stratum,
                "animal": animal,
                "record_ids": [str(record["sample_id"]) for record in animal_records],
                "status": "scored" if animal_records else "undefined_support",
                "contexts": contexts,
                "B_centered_gain_minus_phase": paired_b,
                "contrast_directions": directions,
                "arm_metrics": arm_metrics,
            }
            rows.append(row)
            all_animals.append(row)

        arm_summary: dict[str, Any] = {}
        for context in ("common_four_prediction_mask", "gain_e5_R_bridge"):
            for producer_arm, _ in context_arms[context]:
                key = f"{context}:{producer_arm}"
                cases = [row["contexts"][context][producer_arm] for row in rows]
                defined = [case for case in cases if case.get("status") == "scored"]
                positive = [case for case in defined if float(case["DeltaL"]) > 0.0]
                categories = [dominance_category(case) for case in positive]
                arm_summary[key] = {
                    "fixed_animal_denominator": denominator,
                    "defined_animals_in_this_run": len(defined),
                    "positive_delta_animals_in_this_run": len(positive),
                    "mean_dominant_among_positive_delta": sum(
                        category == "mean" for category in categories
                    ),
                    "center_dominant_among_positive_delta": sum(
                        category == "center" for category in categories
                    ),
                    "exact_absolute_magnitude_ties_among_positive_delta": sum(
                        category == "tie" for category in categories
                    ),
                    "signed_M_reported_for_all_supported_animals": True,
                    "partial_smoke_only": mode == "smoke",
                }
        m_direction_counts: dict[str, Any] = {}
        for context in ("common_four_prediction_mask", "gain_e5_R_bridge"):
            for producer_arm, _ in context_arms[context]:
                key = f"{context}:{producer_arm}"
                directions_for_arm = [
                    row["contrast_directions"][context][producer_arm]
                    for row in rows
                ]
                defined_directions = [
                    entry["M_direction"] for entry in directions_for_arm
                    if entry["M_direction"] is not None
                ]
                m_direction_counts[key] = {
                    "fixed_animal_denominator": denominator,
                    "defined_animals_in_this_run": len(defined_directions),
                    "positive_M": sum(value == "positive" for value in defined_directions),
                    "negative_M": sum(value == "negative" for value in defined_directions),
                    "exact_zero_M": sum(value == "exact_zero" for value in defined_directions),
                    "positive_total_recency_animals": sum(
                        entry["positive_total_recency"] is True
                        for entry in directions_for_arm
                    ),
                    "partial_smoke_only": mode == "smoke",
                }
        b_values = [
            float(row["B_centered_gain_minus_phase"]["value"])
            for row in rows
            if row["B_centered_gain_minus_phase"].get("status") == "scored"
        ]
        summary = {
            "fixed_animal_denominator": denominator,
            "animals_in_this_run": len(rows),
            "arm_dominance_counts": arm_summary,
            "M_signed_direction_counts": m_direction_counts,
            "B_centered_gain_minus_phase": {
                "defined_paired_animals_in_this_run": len(b_values),
                "units": "normalized_Y_squared_MSE",
                "median_of_paired_animal_B_values": (
                    float(np.median(b_values)) if b_values else None
                ),
                "range_of_paired_animal_B_values": (
                    [float(min(b_values)), float(max(b_values))] if b_values else None
                ),
                "reported_as_paired_animal_values_not_difference_of_group_medians": True,
                "partial_smoke_only": mode == "smoke",
                "no_population_inference": True,
            },
        }
        summaries[stratum] = summary
        by_an[stratum] = {**summary, "animals": rows}
    result = {
        "by_AN": by_an,
        "animals": all_animals,
        "animal_summaries_by_stratum": summaries,
    }
    if mode == "full":
        compare_saved_r_bridge(result, reference_rollups, ledger)
    return result




def compare_saved_r_bridge(own_summary: Mapping[str, Any], saved_rollup: Mapping[str, Any],
                           ledger: Ledger) -> None:
    by_anesthesia = saved_rollup["by_anesthesia"]
    for stratum, own in own_summary["by_AN"].items():
        saved_group = (
            by_anesthesia[stratum]["groups"]["prespecified_sensory"]
            ["loss_first_contrasts"]["R_late_5vs1"]
        )
        if not isinstance(saved_group, dict):
            raise AuditError(f"saved E5 rollup lacks primary {stratum} R bridge")
        denominator = int(own["fixed_animal_denominator"])
        ledger.exact(f"{stratum}.saved_R_bridge_denominator",
                     saved_group["eligible_animal_denominator"], denominator)
        saved_animals = {
            str(row["animal"]): row for row in saved_group["animals"]
        }
        own_animals = {str(row["animal"]): row for row in own["animals"]}
        ledger.exact(f"{stratum}.saved_R_bridge_animal_ids",
                     sorted(saved_animals, key=int), sorted(own_animals, key=int))
        for animal, own_row in own_animals.items():
            saved = saved_animals.get(animal)
            if not isinstance(saved, dict):
                ledger.condition(f"{stratum}.{animal}.saved_R_bridge_row_present", False)
                continue
            own_bridge = own_row["arm_metrics"]["gain_bridge"]
            if own_bridge["status"] != "defined":
                ledger.condition(
                    f"{stratum}.{animal}.saved_R_bridge_undefined",
                    saved["status"] != "defined",
                    {"own_status": own_bridge["status"], "saved_status": saved["status"]},
                )
                continue
            if saved["status"] != "defined":
                ledger.condition(
                    f"{stratum}.{animal}.saved_R_bridge_losses_present",
                    False,
                    {"saved_status": saved["status"]},
                )
                continue
            saved_losses = saved["arm_losses"]
            ref1 = saved_losses["gain_ell1"]["mse"]
            ref5 = saved_losses["gain_ell5"]["mse"]
            if ref1 is None or ref5 is None:
                ledger.condition(f"{stratum}.{animal}.saved_R_bridge_losses_present", False)
                continue
            metrics = own_bridge["metrics"]
            raw_scale = raw_scale_values(metrics) + [float(ref1), float(ref5)]
            ledger.compare("raw_loss_component", f"{stratum}.{animal}.saved_R_bridge_L1",
                           float(metrics["L1"]), float(ref1), raw_scale,
                           atol=RAW_ATOL, rtol=RAW_RTOL)
            ledger.compare("raw_loss_component", f"{stratum}.{animal}.saved_R_bridge_L5",
                           float(metrics["L5"]), float(ref5), raw_scale,
                           atol=RAW_ATOL, rtol=RAW_RTOL)
            own_r = own_bridge["R_bridge"]
            if own_r["status"] != "defined":
                ledger.condition(
                    f"{stratum}.{animal}.saved_R_bridge_ratio_undefined",
                    saved["status"] != "defined",
                    {"own_ratio_status": own_r["status"], "saved_status": saved["status"]},
                )
                continue
            if saved["value"] is None:
                ledger.condition(
                    f"{stratum}.{animal}.saved_R_bridge_ratio_defined",
                    False,
                    {"saved_status": saved["status"], "saved_value": saved["value"]},
                )
                continue
            actual_r = float(own_r["value"])
            expected_r = float(saved["value"])
            ledger.compare(
                "dimensionless", f"{stratum}.{animal}.saved_R_bridge_value",
                actual_r, expected_r,
                dimensionless_scale_values(actual_r, expected_r),
                atol=DIM_ATOL, rtol=DIM_RTOL,
            )

def build_status_totals(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    cases = Counter()
    numerical_failure_causes = 0
    for record in records:
        for case_name, case in record["record_arm_cases"].items():
            support = case["support"]
            cases[f"{case_name}:{support['status']}"] += 1
            numerical_failure_causes += len(support.get("failure_causes", []))
        bridge = record["gain_own_R_bridge"]
        support = bridge["support"]
        cases[f"gain_bridge:{support['status']}"] += 1
        numerical_failure_causes += len(support.get("failure_causes", []))
    cases["numerical_failure_channel_causes"] = numerical_failure_causes
    return dict(sorted(cases.items()))


def verify_cohort(records: list[Mapping[str, Any]], ledger: Ledger, mode: str) -> None:
    if mode != "full":
        return
    if len(records) != EXPECTED_RECORD_COUNT:
        raise AuditError(f"full mode requires all {EXPECTED_RECORD_COUNT} records")
    ids = [str(record["sample_id"]) for record in records]
    ledger.exact("cohort.record_count", len(ids), EXPECTED_RECORD_COUNT)
    ledger.exact("cohort.unique_record_ids", len(set(ids)), EXPECTED_RECORD_COUNT)
    by_an: dict[str, list[Mapping[str, Any]]] = {"AN0": [], "AN1": []}
    animals_by_an: dict[str, set[str]] = {"AN0": set(), "AN1": set()}
    for record in records:
        stratum = str(record["AN"])
        by_an[stratum].append(record)
        animals_by_an[stratum].add(str(record["animal"]))
    for stratum in ("AN0", "AN1"):
        ledger.exact(f"cohort.{stratum}.record_count", len(by_an[stratum]), EXPECTED_RECORDS_BY_AN[stratum])
        ledger.exact(f"cohort.{stratum}.animal_count", len(animals_by_an[stratum]), EXPECTED_ANIMALS_BY_AN[stratum])
    all_animals = set().union(*animals_by_an.values())
    cross = animals_by_an["AN0"] & animals_by_an["AN1"]
    ledger.exact("cohort.distinct_animals", len(all_animals), EXPECTED_DISTINCT_ANIMALS)
    ledger.exact("cohort.cross_AN_animals", cross, EXPECTED_CROSS_ANIMALS)




def canonical_json_digest(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return sha256_bytes(encoded)


def validate_parent_bindings(args: argparse.Namespace, plan_sha: str) -> dict[str, Any]:
    freeze_path = Path(args.freeze_manifest).resolve()
    preflight_path = Path(args.preflight).resolve()
    if not freeze_path.is_file() or not preflight_path.is_file():
        raise AuditError("parent freeze manifest or preflight report is missing")
    freeze_sha = sha256_file(freeze_path)
    preflight_sha = sha256_file(preflight_path)
    if freeze_sha != args.expected_freeze_sha256:
        raise AuditError("freeze-manifest digest differs from the parent-relayed digest")
    if preflight_sha != args.expected_preflight_sha256:
        raise AuditError("preflight-report digest differs from the parent-relayed digest")
    freeze = read_json(freeze_path)
    preflight = read_json(preflight_path)
    if freeze.get("schema") != "toyoshima_recency_error_decomposition_freeze_v1":
        raise AuditError("parent freeze manifest schema mismatch")
    if freeze.get("status") != "FROZEN_AWAITING_PARENT_GO":
        raise AuditError("parent freeze manifest is not awaiting authorized GO")
    if freeze.get("parent_freeze_approval_acknowledged") is not True:
        raise AuditError("parent freeze approval is not acknowledged")
    if freeze.get("no_decomposition_scores_computed") is not True:
        raise AuditError("freeze manifest does not attest to score-free preflight")
    if freeze.get("preflight_report_sha256") != preflight_sha:
        raise AuditError("freeze manifest does not bind the expected preflight report")
    if freeze.get("independent_audit_plan_sha256") != plan_sha:
        raise AuditError("freeze manifest is not bound to the final independent audit plan")
    if preflight.get("schema") != "toyoshima_recency_error_decomposition_preflight_v1":
        raise AuditError("parent preflight report schema mismatch")
    if preflight.get("status") != "PREFLIGHT_PASSED_UNFROZEN":
        raise AuditError("parent preflight report did not pass")
    if preflight.get("no_decomposition_scores_computed") is not True:
        raise AuditError("preflight does not attest that no decomposition scores were computed")
    if preflight.get("component_computation_executed") is not False:
        raise AuditError("preflight reports that component computation was executed")
    if preflight.get("new_model_or_prediction_executed") is not False:
        raise AuditError("preflight reports new model or prediction execution")
    for field, expected in (("record_count", 20), ("cell_count", 220), ("archive_member_count", 43)):
        if preflight.get(field) != expected:
            raise AuditError(f"preflight {field} differs from the frozen source cohort")
    if preflight.get("independent_audit_plan_sha256") != plan_sha:
        raise AuditError("preflight report is not bound to the final independent audit plan")
    snapshot = preflight.get("input_snapshot")
    freeze_snapshot = freeze.get("preflight_snapshot")
    if not isinstance(snapshot, Mapping) or not isinstance(freeze_snapshot, Mapping):
        raise AuditError("preflight/freeze input snapshot is missing")
    snapshot_sha = canonical_json_digest(snapshot)
    if (preflight.get("input_snapshot_sha256") != snapshot_sha
            or freeze.get("preflight_snapshot_sha256") != snapshot_sha
            or dict(snapshot) != dict(freeze_snapshot)):
        raise AuditError("freeze and passing preflight snapshots are incoherent")
    source_hashes = freeze.get("source_hashes")
    workstream_hashes = freeze.get("workstream_hashes")
    if not isinstance(source_hashes, Mapping) or not isinstance(workstream_hashes, Mapping):
        raise AuditError("freeze source/workstream digest maps are missing")
    if source_hashes != preflight.get("source_hashes") or workstream_hashes != preflight.get("workstream_hashes"):
        raise AuditError("freeze digest maps differ from the passing preflight")
    archive_relative = DEFAULT_ARCHIVE.relative_to(REPO_ROOT).as_posix()
    receipt_relative = DEFAULT_RECEIPT.relative_to(REPO_ROOT).as_posix()
    plan_relative = (HERE / "audit_plan.json").relative_to(REPO_ROOT).as_posix()
    schema_relative = (REPO_ROOT / "experiments/toyoshima_recency_error_decomposition/result_schema.json").relative_to(REPO_ROOT).as_posix()
    runner_relative = (REPO_ROOT / "experiments/toyoshima_recency_error_decomposition/run_recency_decomposition.py").relative_to(REPO_ROOT).as_posix()
    if source_hashes.get(archive_relative) != EXPECTED_ARCHIVE_SHA256:
        raise AuditError("freeze source hashes do not bind the verified portable archive")
    if source_hashes.get(receipt_relative) != EXPECTED_RECEIPT_SHA256:
        raise AuditError("freeze source hashes do not bind the verified archive receipt")
    if workstream_hashes.get(plan_relative) != plan_sha:
        raise AuditError("freeze workstream hashes do not bind the final audit plan")
    if workstream_hashes.get(schema_relative) is None or workstream_hashes.get(runner_relative) is None:
        raise AuditError("freeze workstream hashes omit the published producer schema or runner")
    for relative, expected in workstream_hashes.items():
        local_path = REPO_ROOT / str(relative)
        if not local_path.is_file() or sha256_file(local_path) != expected:
            raise AuditError(f"frozen workstream source changed after preflight: {relative}")
    scope = freeze.get("fixed_scope")
    if not isinstance(scope, Mapping):
        raise AuditError("freeze manifest lacks fixed-scope declaration")
    if (scope.get("primary_group") != "prespecified_sensory"
            or tuple(scope.get("channels", ())) != PRIMARY_CHANNELS
            or scope.get("core_record_arm_cases") != 60
            or scope.get("additional_gain_e5_r_bridge_pairs") != 20
            or scope.get("no_component_results_in_freeze") is not True):
        raise AuditError("freeze scope differs from the finalized 60+20 primary-only plan")
    cohort_ids = scope.get("sample_ids")
    if not isinstance(cohort_ids, list) or len(cohort_ids) != EXPECTED_RECORD_COUNT:
        raise AuditError("freeze scope does not bind the complete 20-record cohort")
    schema = read_json(REPO_ROOT / schema_relative)
    if schema.get("$id") != "toyoshima_recency_error_decomposition_output_v1":
        raise AuditError("published producer result schema ID mismatch")
    return {
        "freeze_manifest_path": str(freeze_path),
        "freeze_manifest_sha256": freeze_sha,
        "preflight_report_path": str(preflight_path),
        "preflight_report_sha256": preflight_sha,
        "source_hashes": dict(source_hashes),
        "workstream_hashes": dict(workstream_hashes),
    }


def accounting_scale(*objects: Mapping[str, Any]) -> list[float]:
    values: list[float] = []
    for obj in objects:
        for key in ("L5", "L1", "DeltaL", "Cmean", "Ccenter"):
            value = obj.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                values.append(float(value))
        cmean = obj.get("Cmean")
        ccenter = obj.get("Ccenter")
        if (isinstance(cmean, (int, float)) and isinstance(ccenter, (int, float))
                and math.isfinite(float(cmean)) and math.isfinite(float(ccenter))):
            values.append(float(cmean) + float(ccenter))
    return values


def independent_record_accounting(metrics: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(metrics, Mapping):
        return {"status": "undefined_support"}
    values = {
        "L5": float(metrics["L5"]),
        "L1": float(metrics["L1"]),
        "DeltaL": float(metrics["delta_L"]),
        "Cmean": float(metrics["C_mean"]),
        "Ccenter": float(metrics["C_center"]),
    }
    values["status"] = "scored"
    values["identity_residual"] = values["DeltaL"] - (values["Cmean"] + values["Ccenter"])
    return values


def compare_accounting_result(
    ledger: Ledger,
    label: str,
    independent: Mapping[str, Any],
    producer: Mapping[str, Any],
    *,
    include_m: bool = False,
    include_ratios: bool = False,
) -> None:
    ledger.exact(label + ".status", independent.get("status"), producer.get("status"))
    if independent.get("status") != "scored":
        if "record_count" in independent or "record_count" in producer:
            ledger.exact(label + ".record_count",
                         independent.get("record_count"), producer.get("record_count"))
        return
    if "record_count" in independent or "record_count" in producer:
        ledger.exact(label + ".record_count",
                     independent.get("record_count"), producer.get("record_count"))
    if "record_mask_sha256" in independent or "record_mask_sha256" in producer:
        independent_masks = independent.get("record_mask_sha256")
        producer_masks = producer.get("record_mask_sha256")
        if isinstance(independent_masks, list) and isinstance(producer_masks, list):
            ledger.exact(label + ".record_mask_sha256",
                         sorted(independent_masks), sorted(producer_masks))
        else:
            ledger.exact(label + ".record_mask_sha256",
                         independent_masks, producer_masks)
    raw_fields = ("L5", "L1", "DeltaL", "Cmean", "Ccenter")
    for field in raw_fields:
        left = float(independent[field])
        right = float(producer[field])
        scale = accounting_scale(independent, producer) + [left, right]
        ledger.compare(
            "raw_loss_component", label + "." + field,
            left, right, scale, atol=RAW_ATOL, rtol=RAW_RTOL,
        )
    for side, obj in (("independent", independent), ("producer", producer)):
        residual = float(obj.get(
            "identity_residual",
            float(obj["DeltaL"]) - (float(obj["Cmean"]) + float(obj["Ccenter"])),
        ))
        derived = float(obj["DeltaL"]) - (float(obj["Cmean"]) + float(obj["Ccenter"]))
        ledger.compare(
            "raw_loss_component", f"{label}.{side}_identity_residual",
            residual, derived, accounting_scale(independent, producer) + [residual, derived],
            atol=RAW_ATOL, rtol=RAW_RTOL,
        )
    if "identity_residual" in independent or "identity_residual" in producer:
        left_residual = float(independent.get(
            "identity_residual",
            float(independent["DeltaL"]) - (float(independent["Cmean"]) + float(independent["Ccenter"])),
        ))
        right_residual = float(producer.get(
            "identity_residual",
            float(producer["DeltaL"]) - (float(producer["Cmean"]) + float(producer["Ccenter"])),
        ))
        ledger.compare(
            "raw_loss_component", label + ".identity_residual_agreement",
            left_residual, right_residual, accounting_scale(independent, producer),
            atol=RAW_ATOL, rtol=RAW_RTOL,
        )
    if include_m:
        left_m = float(independent["M"])
        right_m = float(producer["M"])
        scale = accounting_scale(independent, producer) + [left_m, right_m]
        ledger.compare("raw_loss_component", label + ".M", left_m, right_m, scale,
                       atol=RAW_ATOL, rtol=RAW_RTOL)
        for side, obj in (("independent", independent), ("producer", producer)):
            residual = float(obj.get(
                "M_identity_residual", float(obj["M"]) - (float(obj["Cmean"]) - float(obj["Ccenter"]))
            ))
            derived = float(obj["M"]) - (float(obj["Cmean"]) - float(obj["Ccenter"]))
            ledger.compare(
                "raw_loss_component", f"{label}.{side}_M_identity",
                residual, derived, accounting_scale(independent, producer) + [residual, derived],
                atol=RAW_ATOL, rtol=RAW_RTOL,
            )
    if include_ratios:
        ledger.exact(label + ".ratio_status",
                     independent.get("ratio_status"), producer.get("ratio_status"))
        if independent.get("ratio_status") == "defined":
            for field in ("R", "Cmean_over_L5", "Ccenter_over_L5"):
                left = float(independent[field])
                right = float(producer[field])
                ledger.compare(
                    "dimensionless", label + "." + field,
                    left, right, dimensionless_scale_values(left, right),
                    atol=DIM_ATOL, rtol=DIM_RTOL,
                )
            for side, obj in (("independent", independent), ("producer", producer)):
                ratio_sum = float(obj["Cmean_over_L5"]) + float(obj["Ccenter_over_L5"])
                derived_residual = float(obj["R"]) - ratio_sum
                if "ratio_identity_residual" in obj:
                    residual = float(obj["ratio_identity_residual"])
                    ledger.compare(
                        "dimensionless", f"{label}.{side}_ratio_identity",
                        residual, derived_residual,
                        dimensionless_scale_values(float(obj["R"]), ratio_sum),
                        atol=DIM_ATOL, rtol=DIM_RTOL,
                    )
        else:
            for field in ("R", "Cmean_over_L5", "Ccenter_over_L5"):
                ledger.exact(label + "." + field + "_null",
                             independent.get(field), producer.get(field))


def compare_offset_control(ledger: Ledger, label: str,
                           independent: Mapping[str, Any] | None,
                           producer: Mapping[str, Any] | None) -> None:
    if independent is None or producer is None:
        ledger.exact(label + ".control_present",
                     independent is not None, producer is not None)
        return
    bool_fields = (
        "centered_residuals_nonzero",
        "centered_residuals_are_tested_for_agreement_not_zero",
        "centered_residual_vectors_agree",
        "Ccenter_near_zero",
        "neither_centered_residual_vector_is_expected_to_be_zero",
    )
    for field in bool_fields:
        ledger.exact(label + "." + field, independent.get(field), producer.get(field))
    for field in (
        "centered_residual_max_abs",
        "centered_residual_vector_max_abs_difference",
    ):
        left = independent.get(field)
        right = producer.get(field)
        ledger.exact(label + "." + field + "_null", left is None, right is None)
        if left is not None and right is not None:
            scale = [float(independent["centered_residual_max_abs"]),
                     float(producer["centered_residual_max_abs"])]
            ledger.compare("offset_vector_invariance", label + "." + field,
                           float(left), float(right), scale,
                           atol=RAW_ATOL, rtol=RAW_RTOL)
    for side, obj in (("independent", independent), ("producer", producer)):
        tolerance = obj.get("centered_residual_vector_tolerance")
        maximum = obj.get("centered_residual_vector_max_abs_difference")
        if tolerance is None or maximum is None:
            ledger.condition(label + "." + side + "_vector_tolerance_present", False)
        else:
            ledger.condition(
                label + "." + side + "_vector_tolerance_applied",
                math.isfinite(float(tolerance)) and float(tolerance) >= RAW_ATOL
                and float(maximum) <= float(tolerance),
                {"max_difference": maximum, "tolerance": tolerance},
            )


def compare_producer_result(
    producer: Mapping[str, Any],
    independent_records: list[Mapping[str, Any]],
    animal_summary: Mapping[str, Any],
    args: argparse.Namespace,
    bindings: Mapping[str, Any],
    ledger: Ledger,
) -> dict[str, Any]:
    starting_checks = ledger.checks
    starting_failures = len(ledger.failures)
    starting_omitted_failures = ledger.omitted_failures
    producer_path = Path(args.producer_result).resolve()
    if not producer_path.is_file():
        raise AuditError(f"producer result is missing: {producer_path}")
    if producer.get("phase") != args.mode:
        raise AuditError("producer result phase does not match the requested audit phase")
    expected_ids = [str(record["sample_id"]) for record in independent_records]
    expected_status = (
        "COMPLETED_NATIVE_ARCHIVE_SMOKE" if args.mode == "smoke" else "COMPLETED_FULL_COHORT"
    )
    ledger.exact("producer.schema", producer.get("schema"),
                 "toyoshima_recency_error_decomposition_result_v1")
    ledger.exact("producer.status", producer.get("status"), expected_status)
    ledger.exact("producer.phase", producer.get("phase"), args.mode)
    ledger.exact("producer.parent_go_acknowledged", producer.get("parent_go_acknowledged"), True)
    ledger.exact("producer.freeze_manifest_sha256",
                 producer.get("freeze_manifest_sha256"), bindings["freeze_manifest_sha256"])
    ledger.exact("producer.preflight_report_sha256",
                 producer.get("preflight_report_sha256"), bindings["preflight_report_sha256"])
    ledger.exact("producer.source_hashes", producer.get("source_hashes"), bindings["source_hashes"])
    ledger.exact("producer.workstream_hashes",
                 producer.get("workstream_hashes"), bindings["workstream_hashes"])
    ledger.exact("producer.archive_sha256", producer.get("archive_sha256"), EXPECTED_ARCHIVE_SHA256)
    ledger.exact("producer.receipt_sha256", producer.get("receipt_sha256"), EXPECTED_RECEIPT_SHA256)
    producer_sample_ids = producer.get("sample_ids")
    if not isinstance(producer_sample_ids, list):
        raise AuditError("producer result lacks a sample-ID list")
    normalized_producer_ids = [str(value) for value in producer_sample_ids]
    ledger.exact("producer.unique_sample_ids",
                 len(set(normalized_producer_ids)), len(normalized_producer_ids))
    if args.mode == "smoke":
        ledger.exact("producer.sample_ids", normalized_producer_ids, expected_ids)
    else:
        ledger.exact("producer.sample_id_set",
                     sorted(set(normalized_producer_ids)), sorted(set(expected_ids)))
    producer_records = producer.get("records")
    if not isinstance(producer_records, list):
        raise AuditError("producer result lacks a records array")
    ledger.exact("producer.record_count", len(producer_records), len(expected_ids))
    ledger.exact("producer.record_arm_case_count",
                 producer.get("record_arm_case_count"), len(expected_ids) * 3)
    ledger.exact("producer.gain_e5_R_bridge_pair_count",
                 producer.get("gain_e5_R_bridge_pair_count"), len(expected_ids))
    producer_by_id = {str(row.get("sample_id")): row for row in producer_records}
    ledger.exact("producer.unique_record_ids", len(producer_by_id), len(producer_records))

    def sort_id(value: str) -> tuple[int, int | str]:
        return (0, int(value)) if value.isdigit() else (1, value)

    ledger.exact("producer.record_id_set",
                 sorted(producer_by_id, key=sort_id), sorted(expected_ids, key=sort_id))
    record_contexts = (
        ("common_four_prediction_mask", "gain_phase_common", "common"),
        ("gain_e5_R_bridge", "gain_own_R_bridge", "bridge"),
        ("offset_procedural_control", "offset_own", "offset"),
    )
    expected_arms = {
        "common_four_prediction_mask": (GAIN, PHASE),
        "gain_e5_R_bridge": (GAIN,),
        "offset_procedural_control": (OFFSET,),
    }
    for own_record in independent_records:
        sid = str(own_record["sample_id"])
        actual_record = producer_by_id.get(sid)
        if not isinstance(actual_record, Mapping):
            ledger.condition(f"producer.record_{sid}_present", False)
            continue
        for field in (
            "animal", "stratum", "N", "late_cells", "late_geometry_status",
            "record_json_sha256", "record_npz_sha256", "record_arm_case_count",
        ):
            ledger.exact(f"record_{sid}.{field}", actual_record.get(field), own_record.get(field))
        ledger.exact(f"record_{sid}.status", actual_record.get("status"), own_record.get("status"))
        for producer_context, internal_context, context_kind in record_contexts:
            if context_kind == "common":
                own_case = own_record["record_arm_cases"]["gain_phase_common"]
            elif context_kind == "offset":
                own_case = own_record["record_arm_cases"]["offset_own"]
            else:
                own_case = own_record["gain_own_R_bridge"]
            own_support = own_case["support"]
            expected_context = actual_record.get(producer_context)
            if not isinstance(expected_context, Mapping):
                ledger.condition(f"record_{sid}.{producer_context}_present", False)
                continue
            for field, own_value in (
                ("status", own_support.get("status")),
                ("matched_channels", own_support.get("matched_channel_names", [])),
                ("mask_sha256", own_support.get("mask_sha256")),
                ("expected_channels", own_support.get("expected_channels")),
                ("observed_channels", own_support.get("observed_channels")),
                ("matched_count", len(own_support.get("matched_channel_names", []))),
                ("coverage_fraction_of_expected", own_support.get("coverage_fraction_of_expected")),
            ):
                ledger.exact(
                    f"record_{sid}.{producer_context}.{field}",
                    expected_context.get(field), own_value,
                )
            expected_arm_map = expected_context.get("arms")
            if not isinstance(expected_arm_map, Mapping):
                raise AuditError(f"producer record {sid} context {producer_context} lacks arms")
            ledger.exact(
                f"record_{sid}.{producer_context}.arm_names",
                sorted(expected_arm_map), sorted(expected_arms[producer_context]),
            )
            if context_kind == "common":
                own_metrics = own_case.get("by_arm") or {}
            elif context_kind == "offset":
                own_metrics = own_case.get("by_arm") or {}
            else:
                own_metrics = {GAIN: own_case.get("metrics")} if own_case.get("metrics") else {}
            for arm in expected_arms[producer_context]:
                metrics = own_metrics.get(arm)
                own_mapped = independent_record_accounting(metrics)
                if not isinstance(metrics, Mapping) and own_support.get("status") != "scored":
                    own_mapped = {"status": own_support.get("status")}
                compare_accounting_result(
                    ledger, f"record_{sid}.{producer_context}.{arm}",
                    own_mapped, expected_arm_map[arm],
                )
            if context_kind == "offset" and own_support.get("status") == "scored":
                own_control = (own_case.get("contrasts") or {}).get("offset_procedural_control")
                compare_offset_control(
                    ledger, f"record_{sid}.offset_procedural_check",
                    own_control, expected_context.get("offset_procedural_check"),
                )
            elif context_kind == "offset":
                compare_offset_control(
                    ledger, f"record_{sid}.offset_procedural_check", None,
                    expected_context.get("offset_procedural_check"),
                )

    producer_animals = producer.get("animals")
    independent_animals = animal_summary.get("animals")
    if not isinstance(producer_animals, list) or not isinstance(independent_animals, list):
        raise AuditError("producer or independent animal result list is missing")
    producer_by_animal = {
        (str(row.get("stratum")), str(row.get("animal"))): row
        for row in producer_animals if isinstance(row, Mapping)
    }
    independent_by_animal = {
        (str(row.get("stratum")), str(row.get("animal"))): row
        for row in independent_animals if isinstance(row, Mapping)
    }
    ledger.exact("producer.unique_animal_rows", len(producer_by_animal), len(producer_animals))
    ledger.exact("producer.animal_ids",
                 sorted(producer_by_animal), sorted(independent_by_animal))
    context_arms = {
        "common_four_prediction_mask": (GAIN, PHASE),
        "gain_e5_R_bridge": (GAIN,),
        "offset_procedural_control": (OFFSET,),
    }
    for identity, own_animal in independent_by_animal.items():
        actual_animal = producer_by_animal.get(identity)
        label = f"animal_{identity[0]}_{identity[1]}"
        if not isinstance(actual_animal, Mapping):
            ledger.condition(label + ".present", False)
            continue
        for field in ("stratum", "animal", "status"):
            ledger.exact(label + "." + field, actual_animal.get(field), own_animal.get(field))
        actual_record_ids = [str(value) for value in actual_animal.get("record_ids", [])]
        own_record_ids = [str(value) for value in own_animal.get("record_ids", [])]
        ledger.exact(label + ".record_ids",
                     sorted(actual_record_ids), sorted(own_record_ids))
        ledger.exact(label + ".unique_record_ids",
                     len(set(actual_record_ids)), len(actual_record_ids))
        own_contexts = own_animal.get("contexts", {})
        actual_contexts = actual_animal.get("contexts", {})
        ledger.exact(label + ".context_names",
                     sorted(actual_contexts), sorted(context_arms))
        for context, arms in context_arms.items():
            for arm in arms:
                own_case = own_contexts[context][arm]
                actual_case = actual_contexts[context][arm]
                compare_accounting_result(
                    ledger, f"{label}.{context}.{arm}", own_case, actual_case,
                    include_m=context != "offset_procedural_control",
                    include_ratios=context != "offset_procedural_control",
                )
        own_b = own_animal.get("B_centered_gain_minus_phase", {})
        actual_b = actual_animal.get("B_centered_gain_minus_phase", {})
        ledger.exact(label + ".B_status", own_b.get("status"), actual_b.get("status"))
        if own_b.get("status") == "scored":
            b_scale = (
                accounting_scale(
                    own_contexts["common_four_prediction_mask"][GAIN],
                    own_contexts["common_four_prediction_mask"][PHASE],
                ) + [float(own_b["value"]), float(actual_b["value"])]
            )
            ledger.compare(
                "raw_loss_component", label + ".B_centered_gain_minus_phase",
                float(own_b["value"]), float(actual_b["value"]), b_scale,
                atol=RAW_ATOL, rtol=RAW_RTOL,
            )
            ledger.exact(label + ".B_units", own_b.get("units"), actual_b.get("units"))
            ledger.exact(label + ".B_pairing", own_b.get("pairing"), actual_b.get("pairing"))
            own_residual = float(own_b["identity_residual"])
            actual_residual = float(actual_b["identity_residual"])
            ledger.compare(
                "raw_loss_component", label + ".B_identity_residual",
                own_residual, actual_residual, b_scale,
                atol=RAW_ATOL, rtol=RAW_RTOL,
            )

    producer_summaries = producer.get("animal_summaries_by_stratum")
    own_summaries = animal_summary.get("animal_summaries_by_stratum")
    if not isinstance(producer_summaries, Mapping) or not isinstance(own_summaries, Mapping):
        raise AuditError("producer or independent per-stratum summaries are missing")
    for stratum in ("AN0", "AN1"):
        actual_summary = producer_summaries.get(stratum)
        own_summary = own_summaries.get(stratum)
        if not isinstance(actual_summary, Mapping) or not isinstance(own_summary, Mapping):
            raise AuditError(f"missing animal summary for {stratum}")
        for field in ("fixed_animal_denominator", "animals_in_this_run"):
            ledger.exact(f"{stratum}.summary.{field}",
                         actual_summary.get(field), own_summary.get(field))
        actual_dominance = actual_summary.get("arm_dominance_counts")
        own_dominance = own_summary.get("arm_dominance_counts")
        if not isinstance(actual_dominance, Mapping) or not isinstance(own_dominance, Mapping):
            raise AuditError(f"missing dominance counts for {stratum}")
        ledger.exact(f"{stratum}.dominance_keys",
                     sorted(actual_dominance), sorted(own_dominance))
        for key, own_counts in own_dominance.items():
            actual_counts = actual_dominance.get(key)
            if not isinstance(actual_counts, Mapping):
                ledger.condition(f"{stratum}.{key}.dominance_present", False)
                continue
            for field in (
                "fixed_animal_denominator",
                "defined_animals_in_this_run",
                "positive_delta_animals_in_this_run",
                "mean_dominant_among_positive_delta",
                "center_dominant_among_positive_delta",
                "exact_absolute_magnitude_ties_among_positive_delta",
                "signed_M_reported_for_all_supported_animals",
                "partial_smoke_only",
            ):
                ledger.exact(f"{stratum}.{key}.{field}",
                             actual_counts.get(field), own_counts.get(field))
        actual_b_summary = actual_summary.get("B_centered_gain_minus_phase")
        own_b_summary = own_summary.get("B_centered_gain_minus_phase")
        if not isinstance(actual_b_summary, Mapping) or not isinstance(own_b_summary, Mapping):
            raise AuditError(f"missing paired centered-component summary for {stratum}")
        for field in (
            "defined_paired_animals_in_this_run",
            "units",
            "reported_as_paired_animal_values_not_difference_of_group_medians",
            "partial_smoke_only",
            "no_population_inference",
        ):
            ledger.exact(f"{stratum}.B_summary.{field}",
                         actual_b_summary.get(field), own_b_summary.get(field))
        own_range = own_b_summary.get("range_of_paired_animal_B_values")
        actual_range = actual_b_summary.get("range_of_paired_animal_B_values")
        ledger.exact(f"{stratum}.B_summary.range_null",
                     actual_range is None, own_range is None)
        b_scale: list[float] = []
        for row in independent_by_animal.values():
            if row.get("stratum") != stratum or row.get("B_centered_gain_minus_phase", {}).get("status") != "scored":
                continue
            b_scale.extend(accounting_scale(
                row["contexts"]["common_four_prediction_mask"][GAIN],
                row["contexts"]["common_four_prediction_mask"][PHASE],
            ))
            b_scale.append(float(row["B_centered_gain_minus_phase"]["value"]))
        own_median = own_b_summary.get("median_of_paired_animal_B_values")
        actual_median = actual_b_summary.get("median_of_paired_animal_B_values")
        ledger.exact(f"{stratum}.B_summary.median_null",
                     actual_median is None, own_median is None)
        if own_range is not None and actual_range is not None:
            if len(own_range) != 2 or len(actual_range) != 2:
                raise AuditError(f"invalid B range for {stratum}")
            for index in range(2):
                ledger.compare(
                    "raw_loss_component", f"{stratum}.B_range_{index}",
                    float(own_range[index]), float(actual_range[index]), b_scale,
                    atol=RAW_ATOL, rtol=RAW_RTOL,
                )
        if own_median is not None and actual_median is not None:
            ledger.compare(
                "raw_loss_component", f"{stratum}.B_median",
                float(own_median), float(actual_median), b_scale,
                atol=RAW_ATOL, rtol=RAW_RTOL,
            )
    adapter_failed = (
        len(ledger.failures) != starting_failures
        or ledger.omitted_failures != starting_omitted_failures
    )
    return {
        "status": "FAIL_PRODUCER_RESULT_ADAPTER" if adapter_failed else "PASS_PRODUCER_RESULT_ADAPTER",
        "producer_result_path": str(producer_path),
        "producer_result_sha256": sha256_file(producer_path),
        "records_compared": len(independent_records),
        "record_arm_cases_compared": len(independent_records) * 3,
        "gain_e5_R_bridge_pairs_compared": len(independent_records),
        "animal_stratum_rows_compared": len(independent_animals),
        "checks_added": ledger.checks - starting_checks,
        "failures_added": len(ledger.failures) - starting_failures,
        "omitted_failures_added": ledger.omitted_failures - starting_omitted_failures,
        "animal_units": 17 if args.mode == "full" else "partial_smoke",
        "all_20_records_required_in_full_mode": args.mode != "full" or len(independent_records) == 20,
    }


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    ledger = Ledger()
    plan_path = Path(args.plan).resolve()
    plan_sha = sha256_file(plan_path)
    if plan_sha != args.expected_plan_sha256:
        raise AuditError("audit plan digest does not match the parent-frozen digest")
    code_sha = sha256_file(Path(__file__).resolve())
    if code_sha != args.expected_code_sha256:
        raise AuditError("independent checker digest does not match the parent-frozen digest")
    bindings = validate_parent_bindings(args, plan_sha)
    producer_path = args.producer_result
    if producer_path is None:
        producer_path = (
            REPO_ROOT / "experiments/toyoshima_recency_error_decomposition/smoke_results.json"
            if args.mode == "smoke"
            else REPO_ROOT / "experiments/toyoshima_recency_error_decomposition/results.json"
        )
    args.producer_result = Path(producer_path).resolve()
    if not args.producer_result.is_file():
        raise AuditError(f"producer result is missing: {args.producer_result}")
    producer = read_json(args.producer_result)
    if not isinstance(producer, Mapping):
        raise AuditError("producer result JSON is not an object")
    archive_path = Path(args.archive).resolve()
    receipt_path = Path(args.receipt).resolve()
    if not archive_path.is_file() or not receipt_path.is_file():
        raise AuditError("portable archive or receipt is missing")
    archive_sha = sha256_file(archive_path)
    receipt_sha = sha256_file(receipt_path)
    if archive_sha != EXPECTED_ARCHIVE_SHA256:
        raise AuditError("portable E5 archive SHA-256 differs from the frozen archive")
    if archive_path.stat().st_size != EXPECTED_ARCHIVE_BYTES:
        raise AuditError("portable E5 archive size differs from the frozen archive")
    if receipt_sha != EXPECTED_RECEIPT_SHA256:
        raise AuditError("portable E5 receipt SHA-256 differs from the frozen receipt")
    receipt = read_json(receipt_path)
    archive_info = receipt.get("archive", {})
    ledger.exact("receipt.archive_sha256", archive_info.get("sha256"), EXPECTED_ARCHIVE_SHA256)
    ledger.exact("receipt.archive_bytes", archive_info.get("bytes"), EXPECTED_ARCHIVE_BYTES)
    ledger.exact("receipt.member_count", archive_info.get("member_count"), EXPECTED_MEMBER_COUNT)
    with ReadOnlyArchive(archive_path, receipt, ledger) as reader:
        manifest_bytes = reader.bytes("run_manifest.json")
        if sha256_bytes(manifest_bytes) != EXPECTED_RUN_MANIFEST_SHA256:
            raise AuditError("archived run manifest digest mismatch")
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if manifest.get("schema") != "toyoshima_e5_run_manifest_v1":
            raise AuditError("archived run manifest schema mismatch")
        ledger.exact("run_manifest.freeze_sha256",
                     manifest.get("freeze_manifest_sha256"), EXPECTED_E5_FREEZE_SHA256)
        entries = manifest.get("records")
        if not isinstance(entries, list) or len(entries) != EXPECTED_RECORD_COUNT:
            raise AuditError("archived run manifest does not contain exactly 20 records")
        entry_by_id = {str(item.get("sample_id")): item for item in entries}
        if len(entry_by_id) != EXPECTED_RECORD_COUNT:
            raise AuditError("archived run manifest has duplicate/missing sample IDs")
        all_ids = list(entry_by_id)
        if args.mode == "smoke":
            # Match the producer's native-archive smoke subset; this reads only
            # the complete portable E5 archive, never the missing old bundle.
            selected_ids = ["9", "1", "23", "24"]
            if args.sample_ids and list(map(str, args.sample_ids)) != selected_ids:
                raise AuditError("smoke mode sample IDs must match the producer smoke order")
        else:
            if args.sample_ids:
                raise AuditError("full mode does not accept a sample subset")
            selected_ids = all_ids
        if args.mode == "full" and len(selected_ids) != EXPECTED_RECORD_COUNT:
            raise AuditError("full mode selection is not the complete 20-record cohort")
        rollup_path = str(manifest.get("rollup_path", "animal_rollups.json"))
        rollup_bytes = reader.bytes(rollup_path)
        if sha256_bytes(rollup_bytes) != EXPECTED_ROLLUP_SHA256:
            raise AuditError("archived animal rollup digest mismatch")
        saved_rollup = json.loads(rollup_bytes.decode("utf-8"))
        if saved_rollup.get("schema") != "toyoshima_e5_animal_rollup_v1":
            raise AuditError("archived animal rollup schema mismatch")
        run_state_name = "run_state.json"
        run_state_bytes = reader.bytes(run_state_name)
        ledger.exact("run_state.sha256", sha256_bytes(run_state_bytes), EXPECTED_RUN_STATE_SHA256)
        output_records = []
        for sid in selected_ids:
            entry = entry_by_id[sid]
            record = process_record(entry, reader, ledger)
            output_records.append(record)
        verify_cohort(output_records, ledger, args.mode)
        animal_summary = summarize_animals(
            output_records, ledger, saved_rollup, args.mode
        )
    producer_comparison = compare_producer_result(
        producer, output_records, animal_summary, args, bindings, ledger
    )
    supported_record_arm_cases = 0
    zero_counts: Counter[str] = Counter()
    for record in output_records:
        for case_name, case in record["record_arm_cases"].items():
            if case.get("support", {}).get("status") != "scored":
                continue
            for arm, metrics in (case.get("by_arm") or {}).items():
                supported_record_arm_cases += 1
                for metric_name in ("L5", "L1", "delta_L", "C_mean", "C_center"):
                    if float(metrics[metric_name]) == 0.0:
                        zero_counts[f"{case_name}.{arm}.{metric_name}"] += 1
        bridge = record["gain_own_R_bridge"]
        if bridge.get("support", {}).get("status") == "scored":
            for metric_name in ("L5", "L1", "delta_L"):
                if float(bridge["metrics"][metric_name]) == 0.0:
                    zero_counts[f"gain_own_R_bridge.{metric_name}"] += 1
    finite_bridge_pairs = sum(
        record["gain_own_R_bridge"].get("support", {}).get("status") == "scored"
        for record in output_records
    )
    if supported_record_arm_cases == 0 and finite_bridge_pairs == 0:
        status = "INDETERMINATE_NO_FINITE_SUPPORTED_CASES"
    elif ledger.failures or ledger.omitted_failures:
        status = "FAIL_NUMERICAL_AUDIT"
    else:
        status = "PASS_NUMERICAL_AUDIT" if args.mode == "full" else "SMOKE_NUMERICAL_AUDIT"
    check_summary = ledger.summary()
    comparison_rows = check_summary["comparisons"]
    record_status_totals = build_status_totals(output_records)
    support_status_counts = {
        key: value for key, value in record_status_totals.items()
        if ":" in key and key != "numerical_failure_channel_causes"
    }
    comparison_summary = {
        "finite_numeric_pairs": sum(
            int(item["finite_pairs"]) for item in comparison_rows.values()
        ),
        "matching_nan_pairs": sum(
            int(item["matching_nan_pairs"]) for item in comparison_rows.values()
        ),
        "mismatching_nonfinite_pairs": sum(
            int(item["mismatching_nonfinite_pairs"]) for item in comparison_rows.values()
        ),
        "failed_pairs": sum(
            int(item["failed_pairs"]) for item in comparison_rows.values()
        ),
        "categories_without_finite_pairs": sorted(
            key for key, item in comparison_rows.items() if item["finite_pairs"] == 0
        ),
        "max_absolute_difference_by_category": {
            key: item["max_absolute_difference"] for key, item in comparison_rows.items()
        },
        "max_scaled_difference_by_category": {
            key: item["max_scaled_difference"] for key, item in comparison_rows.items()
        },
        "support_status_counts": support_status_counts,
        "unsupported_record_contexts": sum(
            int(count) for key, count in support_status_counts.items()
            if key.rsplit(":", 1)[-1] != "scored"
        ),
    }
    return {
        "schema": "toyoshima_recency_error_independent_archive_audit_v1",
        "status": status,
        "scientific_acceptance": False,
        "scope": {
            "mode": args.mode,
            "records_processed": len(output_records),
            "record_arm_cases_per_record": [
                "gain and phase on common four-prediction mask",
                "offset-only on its own paired mask",
            ],
            "decomposition_case_count": len(output_records) * 3,
            "supported_record_arm_cases": supported_record_arm_cases,
            "gain_own_R_bridge_pair_count": len(output_records),
            "supported_gain_own_R_bridge_pairs": finite_bridge_pairs,
            "primary_group_only": list(PRIMARY_CHANNELS),
            "eligible_anesthesia_animal_stratum_units": 19,
            "eligible_distinct_animals": 17,
            "fixed_animal_denominators_by_stratum": {"AN0": 11, "AN1": 8},
            "old_E5_full_audit_performed": False,
            "source_beta_refits": 0,
            "new_model_fits": 0,
            "new_predictions_generated": 0,
            "all_220_cells_reconstructed": False,
        },
        "source_binding": {
            "archive_path": str(archive_path),
            "archive_sha256": archive_sha,
            "archive_bytes": archive_path.stat().st_size,
            "receipt_sha256": receipt_sha,
            "run_manifest_sha256": EXPECTED_RUN_MANIFEST_SHA256,
            "animal_rollups_sha256": EXPECTED_ROLLUP_SHA256,
            "run_state_sha256": EXPECTED_RUN_STATE_SHA256,
            "revision_2_freeze_sha256": EXPECTED_E5_FREEZE_SHA256,
            "audit_plan_sha256": plan_sha,
            "checker_sha256": code_sha,
            "official_freeze_manifest_path": bindings["freeze_manifest_path"],
            "official_freeze_manifest_sha256": bindings["freeze_manifest_sha256"],
            "official_preflight_report_path": bindings["preflight_report_path"],
            "official_preflight_report_sha256": bindings["preflight_report_sha256"],
            "producer_result_path": producer_comparison["producer_result_path"],
            "producer_result_sha256": producer_comparison["producer_result_sha256"],
        },
        "numerical_contract": {
            "raw_loss_component": {
                "atol": RAW_ATOL,
                "rtol": RAW_RTOL,
                "scale": "underlying raw losses, signed components, their sum, and compared raw differences",
            },
            "dimensionless": {
                "atol": DIM_ATOL,
                "rtol": DIM_RTOL,
                "scale": "compared dimensionless values only; R identity compares R with component-ratio sum",
            },
            "mean_prediction_difference_identity": {
                "atol": PRED_ATOL,
                "rtol": PRED_RTOL,
                "scale": "maximum absolute prediction difference d",
            },
            "offset_centered_vectors": {
                "atol": RAW_ATOL,
                "rtol": RAW_RTOL,
                "scale": "centered residual vector operands; vectors are checked for agreement, not zero",
            },
        },
        "exact_zero_counts_by_record_case": dict(sorted(zero_counts.items())),
        "record_status_counts": record_status_totals,
        "numerical_comparison_summary": comparison_summary,
        "records": output_records,
        "animal_summary": animal_summary,
        "producer_output_comparison": producer_comparison,
        "checks": check_summary,
        "interpretation_limits": [
            "Descriptive same-target accounting on the exposed, processed E5 cohort; not blinded, externally preregistered, causal, mechanistic, or independent biological replication.",
            "Cmean and Ccenter are signed finite-window accounting terms, not estimator bias/variance or measured noise/neuronal variance.",
            "M=Cmean-Ccenter is reported with its sign for every supported animal/context; magnitude dominance is counted only among strictly positive DeltaL animals, with exact ties retained.",
            "Positive total recency (DeltaL>0) and positive-component magnitude dominance are distinct descriptive directions; no DeltaL shares are calculated.",
            "B_centered_gain_minus_phase is a paired descriptive contrast in normalized Y-squared MSE units, not a physical input-specific effect or difference of group medians.",
            "Offset centered residual vectors are expected to agree with each other, not to be zero; Ccenter and centered prediction difference are the near-zero checks.",
            "No component is divided by DeltaL; R and component/L5 ratios are defined only when animal L5 is positive and finite.",
            "No population p-values, confidence intervals, or unified scientific acceptance rule are estimated.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go", action="store_true", help="required parent execution authorization")
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--sample-ids", nargs="*", default=[])
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--freeze-manifest", type=Path, default=REPO_ROOT / "experiments/toyoshima_recency_error_decomposition/freeze_manifest.json")
    parser.add_argument("--preflight", type=Path, default=REPO_ROOT / "experiments/toyoshima_recency_error_decomposition/preflight_report_latest.json")
    parser.add_argument("--producer-result", type=Path)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--expected-code-sha256", required=True)
    parser.add_argument("--expected-freeze-sha256", required=True)
    parser.add_argument("--expected-preflight-sha256", required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.go:
        parser.error("no archive or numeric work is allowed until explicit parent --go")
    required_environment = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    wrong = {key: os.environ.get(key) for key, value in required_environment.items()
             if os.environ.get(key) != value}
    if wrong:
        parser.error(f"set bytecode/native-thread environment before startup: {wrong}")
    global np
    import numpy as np  # noqa: PLC0415 - after GO and environment checks by design

    output_path = args.output.resolve()
    owned_root = HERE.resolve()
    if not output_path.is_relative_to(owned_root):
        parser.error("output must remain inside this worker's independent/ directory")
    if output_path.exists():
        parser.error("refusing to overwrite an existing audit receipt")
    try:
        result = run_audit(args)
    except (AuditError, OSError, ValueError, TypeError, KeyError, tarfile.TarError) as error:
        result = {
            "schema": "toyoshima_recency_error_independent_archive_audit_v1",
            "status": "AUDIT_ABORTED",
            "scientific_acceptance": False,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "execution_gate": "explicit_parent_GO_was_supplied",
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(jsonable(result), indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({
        "status": result.get("status"),
        "output": str(output_path),
        "records_processed": result.get("scope", {}).get("records_processed"),
        "failed_checks": result.get("checks", {}).get("failed"),
    }, ensure_ascii=False))
    return 0 if result.get("status") in ("PASS_NUMERICAL_AUDIT", "SMOKE_NUMERICAL_AUDIT") else 1


if __name__ == "__main__":
    raise SystemExit(main())
