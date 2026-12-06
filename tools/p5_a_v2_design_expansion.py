#!/usr/bin/env python3
"""Authorization-gated P5-A-v2 design-expansion runner.

This implementation is pinned to docs/p5_a_v2_design_expansion_protocol_v1.md.
Neither the resource benchmark nor the statistical design expansion runs without
an explicit --authorized-expansion flag, matching independent-review evidence,
and the prescribed input/resource gates. This module never generates process
paths, refits N4SID, selects a confirmatory sample size, or runs confirmatory work.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import platform
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

# Set before NumPy/SciPy load so every spawned worker inherits the nominated cap.
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from tools import p5_a_v2_inference_repair as repair

PROTOCOL_PATH = ROOT / "docs/p5_a_v2_design_expansion_protocol_v1.md"
REPAIR_DOC_PATH = ROOT / "docs/p5_a_v2_inference_repair.md"
REPAIR_RESULT_PATH = ROOT / "results/blocker_b/p5_a_v2_inference_repair_v1_result.json"
REPAIR_ARRAYS_PATH = ROOT / "results/blocker_b/p5_a_v2_inference_repair_v1_arrays.npz"
RUNNER_REVIEW_PATH = ROOT / "results/blocker_b/p5_a_v2_design_expansion_runner_review.json"
REPAIR_REVIEW_PATH = ROOT / "results/blocker_b/p5_a_v2_inference_repair_review.json"
TEST_PATH = ROOT / "tests/test_p5_a_v2_design_expansion.py"
RESULTS_DIR = ROOT / "results/blocker_b"
BENCHMARK_REPORT_PATH = RESULTS_DIR / "p5_a_v2_design_expansion_v1_benchmark.json"
RUN_DIR = RESULTS_DIR / "p5_a_v2_design_expansion_v1"

RUNNER_REVIEW_SCHEMA = "p5_a_v2_design_expansion_runner_review_v1"
BENCHMARK_SCHEMA = "p5_a_v2_design_expansion_resource_benchmark_v1"
RUN_SCHEMA = "p5_a_v2_design_expansion_run_manifest_v1"
RUNTIME_STATE_SCHEMA = "p5_a_v2_design_expansion_runtime_state_v1"
OUTER_SCHEMA = "p5_a_v2_design_expansion_outer_manifest_v1"
SUMMARY_SCHEMA = "p5_a_v2_design_expansion_summary_v1"
LEDGER_SCHEMA = "p5_a_v2_design_expansion_run_ledger_v1"

PROTOCOL_SHA256 = "1f3a92d5529c395b653367fe2a0b49a38c5cd049da30d77a969a406320bfab48"
REPAIR_DOC_SHA256 = "c095860066a6f7ade0fbbe899429516a146c17912bd1cd0dbc83a7fdd7d1acfb"
REPAIR_SOURCE_SHA256 = "f7d27f2d2ffd4c8ee68c46b9e67b16cd18d8d4a05cf2fe0141c2968481e63099"
REPAIR_RESULT_SHA256 = "440f71b78ba2dab3dd0c04703e923286f078d6bc0eb949f019de977737b83f80"
REPAIR_ARRAYS_SHA256 = "385d218d17810e485c88b660197a6aa41d107a51a46d4718b543b0a3b3b13090"
V2_PROTOCOL_SHA256 = "95e0928f9a8ce5d08c4d7d0618641e6bd216d21a993ad9a6284c3b426dd10535"
DELTA_REFERENCE = 0.07875613491316606
HALF_WIDTH_TARGET = 0.25 * DELTA_REFERENCE
SEED_ENTROPY = 20500623

R_GRID = (12, 16, 20, 24, 28, 32)
T_GRID = (32, 40, 48, 56, 64)
BATCHES = 8
OUTER_REPLICATES = 1000
DECILES = 10
INNER_STUDIES = 5000
BOOTSTRAP_REPLICATES = 5000
CHUNK_SIZE = 100
WORKERS = 6
RUNTIME_LIMIT_SECONDS = 24 * 60 * 60
GIB = 1024**3
MIN_FREE_SCRATCH_BYTES = 8 * GIB
MAX_PEAK_RSS_BYTES = 6 * GIB
MAX_SCRATCH_AND_LEDGER_BYTES = 8 * GIB
ALPHA_MC = 0.05 / 1200
COVERAGE_TARGET = 0.95
PRECISION_TARGET = 0.90

PROJECTION_METHODS = (
    "nearest_psd_positive_part",
    "minimum_diagonal_loading",
)
PROJECTION_INDEX = {name: index for index, name in enumerate(PROJECTION_METHODS)}
COMPONENT_NAMES = (
    "training_bundle",
    "test_path",
    "bundle_by_path_interaction",
    "shared_path_by_batch",
    "bundle_specific_monte_carlo_residual",
)
UNAVAILABLE_INDEX = int(np.iinfo(np.uint16).max)
ROW_DTYPE = np.dtype(
    [
        ("inner_index", "<u2"),
        ("selected_outer_index", "<u2"),
        ("L1", "<f8"),
        ("U1", "<f8"),
        ("L2", "<f8"),
        ("U2", "<f8"),
        ("coverage_1", "u1"),
        ("coverage_2", "u1"),
        ("joint_coverage", "u1"),
        ("precision_1", "u1"),
        ("precision_2", "u1"),
        ("joint_precision", "u1"),
        ("status", "u1"),
    ],
    align=False,
)

EXPECTED_STATIC_HASHES = {
    "docs/p5_a_v2_design_expansion_protocol_v1.md": PROTOCOL_SHA256,
    "docs/p5_a_v2_inference_repair.md": REPAIR_DOC_SHA256,
    "tools/p5_a_v2_inference_repair.py": REPAIR_SOURCE_SHA256,
    "results/blocker_b/p5_a_v2_protocol.json": V2_PROTOCOL_SHA256,
    "results/blocker_b/p5_a_v2_inference_repair_v1_result.json": REPAIR_RESULT_SHA256,
    "results/blocker_b/p5_a_v2_inference_repair_v1_arrays.npz": REPAIR_ARRAYS_SHA256,
}


class NonEstimableError(Exception):
    """A numerical failure; inner-study failures become status-1 ledger rows."""


class RunnerIntegrityError(RuntimeError):
    """An artifact or persistence state violates a frozen runner contract."""


class ResourceLimitError(RunnerIntegrityError):
    """The runtime or measured resource budget was exceeded."""


@dataclass
class OuterEnsemble:
    raw_components: dict[str, np.ndarray]
    projected_components: dict[str, dict[str, np.ndarray]]
    projection_diagnostics: dict[str, list[dict[str, Any]]]
    resample_indices: list[dict[str, Any]]
    largest_eigenvalues: dict[tuple[int, int, str], np.ndarray]
    sorted_outer_indices: dict[tuple[int, int, str], np.ndarray]


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()




def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_new_bytes(path: Path, payload: bytes) -> None:
    """Atomically publish one new file; an existing destination is never replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, path)
        _fsync_directory(path.parent)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _write_new_json(path: Path, payload: Mapping[str, Any]) -> int:
    content = _canonical_json(payload) + b"\n"
    _write_new_bytes(path, content)
    return len(content)


def _rng_for_key(spawn_key: Sequence[int]) -> np.random.Generator:
    seed = np.random.SeedSequence(entropy=SEED_ENTROPY, spawn_key=tuple(int(x) for x in spawn_key))
    return np.random.Generator(np.random.PCG64(seed))


def _outer_spawn_key(outer_index: int, *, resource_only: bool) -> tuple[int, ...]:
    return (4, 0, outer_index) if resource_only else (1, outer_index)


def _inner_spawn_key(
    decile_index: int,
    inner_index: int,
    projection: str,
    *,
    resource_only: bool,
) -> tuple[int, ...]:
    if resource_only:
        return (4, 1, decile_index, PROJECTION_INDEX[projection], inner_index)
    return (2, decile_index, inner_index)


def _bootstrap_spawn_key(
    decile_index: int,
    inner_index: int,
    bootstrap_index: int,
    projection: str,
    *,
    resource_only: bool,
) -> tuple[int, ...]:
    if resource_only:
        return (4, 2, decile_index, PROJECTION_INDEX[projection], inner_index, bootstrap_index)
    return (3, decile_index, inner_index, bootstrap_index)


def _draw_maximum_inner_normals(
    rng: np.random.Generator,
) -> tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Consume the frozen inner RNG in its exact rank-then-arrays order."""
    selected_rank = int(rng.integers(100))
    normals = (
        rng.standard_normal((32, 2), dtype=np.float64),
        rng.standard_normal((64, 2), dtype=np.float64),
        rng.standard_normal((32, 64, 2), dtype=np.float64),
        rng.standard_normal((64, 8, 2), dtype=np.float64),
        rng.standard_normal((32, 64, 8, 2), dtype=np.float64),
    )
    if any(not array.flags.c_contiguous for array in normals):
        raise RunnerIntegrityError("NumPy returned a non-C-order base normal array")
    return selected_rank, normals


def _draw_crossed_bootstrap_weights(
    rng: np.random.Generator,
    bundles: int,
    paths: int,
    batches: int = BATCHES,
) -> np.ndarray:
    """Map the prescribed uniform index arrays to the exact crossed weights."""
    bundle_uniform = rng.random((32,), dtype=np.float64)
    path_uniform = rng.random((64,), dtype=np.float64)
    batch_uniform = rng.random((64, 8), dtype=np.float64)
    bundle_indices = np.floor(bundle_uniform * bundles).astype(np.int64)[:bundles]
    path_indices = np.floor(path_uniform * paths).astype(np.int64)[:paths]
    batch_indices = np.floor(batch_uniform * batches).astype(np.int64)[:paths, :batches]

    weights = np.zeros((bundles, paths, batches), dtype=np.uint16)
    bundle_counts = np.bincount(bundle_indices, minlength=bundles).astype(np.uint16)
    for path_draw, path_index in enumerate(path_indices):
        batch_counts = np.bincount(batch_indices[path_draw], minlength=batches).astype(np.uint16)
        weights[:, path_index, :] += bundle_counts[:, None] * batch_counts[None, :]
    if int(weights.sum(dtype=np.uint64)) != bundles * paths * batches:
        raise RunnerIntegrityError("crossed bootstrap weights do not preserve the resample size")
    return weights


def _failed_row(inner_index: int, selected_outer_index: int = UNAVAILABLE_INDEX) -> tuple[Any, ...]:
    return (
        inner_index,
        selected_outer_index,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        255,
        255,
        255,
        255,
        255,
        255,
        1,
    )


def _complete_row(
    inner_index: int,
    selected_outer_index: int,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[Any, ...]:
    if lower.shape != (2,) or upper.shape != (2,) or not np.all(np.isfinite((lower, upper))):
        raise NonEstimableError("interval endpoints are not finite two-outcome vectors")
    if np.any(lower > upper):
        raise NonEstimableError("interval lower endpoint exceeds its upper endpoint")
    covered = (lower <= 0.0) & (0.0 <= upper)
    half_width = (upper - lower) / 2.0
    precise = half_width <= HALF_WIDTH_TARGET
    return (
        inner_index,
        selected_outer_index,
        float(lower[0]),
        float(upper[0]),
        float(lower[1]),
        float(upper[1]),
        int(covered[0]),
        int(covered[1]),
        int(np.all(covered)),
        int(precise[0]),
        int(precise[1]),
        int(np.all(precise)),
        0,
    )


def _simulate_one_study(
    *,
    inner_index: int,
    decile_index: int,
    projection: str,
    bundles: int,
    paths: int,
    resource_only: bool,
    context: Mapping[str, Any],
) -> tuple[Any, ...]:
    selected_outer_index = UNAVAILABLE_INDEX
    inner_rng = _rng_for_key(
        _inner_spawn_key(decile_index, inner_index, projection, resource_only=resource_only),
    )
    try:
        selected_rank, normals = _draw_maximum_inner_normals(inner_rng)
        rank_key = (bundles, paths, projection)
        selected_outer_index = int(
            context["sorted_outer_indices"][rank_key][decile_index, selected_rank]
        )
        component_factors: dict[str, np.ndarray] = {}
        for component_name in COMPONENT_NAMES:
            covariance = context["projected_components"][projection][component_name][selected_outer_index]
            if not np.all(np.isfinite(covariance)):
                raise NonEstimableError("selected projected covariance is non-finite")
            try:
                factor = repair._covariance_factor(covariance)
            except (ValueError, np.linalg.LinAlgError) as exc:
                raise NonEstimableError("selected covariance cannot be factored") from exc
            if not np.all(np.isfinite(factor)):
                raise NonEstimableError("selected covariance factor is non-finite")
            component_factors[component_name] = factor

        z_bundle, z_path, z_interaction, z_shared_batch, z_residual = normals
        a = z_bundle[:bundles] @ component_factors["training_bundle"].T
        p = z_path[:paths] @ component_factors["test_path"].T
        interaction = z_interaction[:bundles, :paths] @ component_factors[
            "bundle_by_path_interaction"
        ].T
        shared_batch = z_shared_batch[:paths, :BATCHES] @ component_factors[
            "shared_path_by_batch"
        ].T
        residual = z_residual[:bundles, :paths, :BATCHES] @ component_factors[
            "bundle_specific_monte_carlo_residual"
        ].T
        study = np.ascontiguousarray(
            a[:, None, None, :]
            + p[None, :, None, :]
            + interaction[:, :, None, :]
            + shared_batch[None, :, :, :]
            + residual,
            dtype=np.float64,
        )
        if study.shape != (bundles, paths, BATCHES, 2) or not np.all(np.isfinite(study)):
            raise NonEstimableError("synthetic crossed study is not finite or has the wrong shape")

        bootstrap_means = np.empty((BOOTSTRAP_REPLICATES, 2), dtype=np.float64, order="C")
        flattened_study = study.reshape((bundles * paths * BATCHES, 2), order="C")
        denominator = float(bundles * paths * BATCHES)
        for bootstrap_index in range(BOOTSTRAP_REPLICATES):
            bootstrap_rng = _rng_for_key(
                _bootstrap_spawn_key(
                    decile_index,
                    inner_index,
                    bootstrap_index,
                    projection,
                    resource_only=resource_only,
                ),
            )
            weights = _draw_crossed_bootstrap_weights(bootstrap_rng, bundles, paths)
            bootstrap_means[bootstrap_index] = (
                weights.reshape(-1).astype(np.float64) @ flattened_study / denominator
            )
        if not np.all(np.isfinite(bootstrap_means)):
            raise NonEstimableError("bootstrap interval draws contain non-finite values")
        endpoints = np.quantile(
            bootstrap_means,
            (0.0125, 0.9875),
            axis=0,
            method="linear",
        )
        if endpoints.shape != (2, 2) or not np.all(np.isfinite(endpoints)):
            raise NonEstimableError("percentile interval endpoints are non-finite")
        return _complete_row(inner_index, selected_outer_index, endpoints[0], endpoints[1])
    except NonEstimableError:
        return _failed_row(inner_index, selected_outer_index)


def _validate_chunk_key(chunk_key: Mapping[str, Any]) -> None:
    expected_fields = {
        "protocol_hash", "source_hashes", "runner_hash", "environment_digest", "entropy",
        "projection", "R", "T", "decile", "inner_start", "inner_stop",
    }
    if set(chunk_key) != expected_fields:
        raise RunnerIntegrityError("chunk key fields differ from the frozen schema")
    for field in ("protocol_hash", "runner_hash", "environment_digest"):
        value = chunk_key[field]
        if not isinstance(value, str) or len(value) != 64:
            raise RunnerIntegrityError(f"chunk key has an invalid {field}")
        try:
            int(value, 16)
        except ValueError as exc:
            raise RunnerIntegrityError(f"chunk key has a non-hexadecimal {field}") from exc
    sources = chunk_key["source_hashes"]
    if not isinstance(sources, dict):
        raise RunnerIntegrityError("chunk key source hashes are malformed")
    for name, value in sources.items():
        if not isinstance(name, str) or not isinstance(value, str) or len(value) != 64:
            raise RunnerIntegrityError("chunk key source hashes are malformed")
        try:
            int(value, 16)
        except ValueError as exc:
            raise RunnerIntegrityError("chunk key source hashes are non-hexadecimal") from exc
    if chunk_key["protocol_hash"] != PROTOCOL_SHA256 or chunk_key["entropy"] != SEED_ENTROPY:
        raise RunnerIntegrityError("chunk key protocol or seed entropy mismatch")
    if chunk_key["projection"] not in PROJECTION_METHODS:
        raise RunnerIntegrityError("chunk key projection is outside protocol v1")
    if chunk_key["R"] not in R_GRID or chunk_key["T"] not in T_GRID:
        raise RunnerIntegrityError("chunk key grid cell is outside protocol v1")
    if type(chunk_key["decile"]) is not int or not 0 <= chunk_key["decile"] < DECILES:
        raise RunnerIntegrityError("chunk key decile is outside protocol v1")
    start = chunk_key["inner_start"]
    stop = chunk_key["inner_stop"]
    if (
        type(start) is not int
        or type(stop) is not int
        or start not in range(0, INNER_STUDIES, CHUNK_SIZE)
        or stop != start + CHUNK_SIZE
    ):
        raise RunnerIntegrityError("chunk key range is not a frozen 100-study interval")


def _validate_chunk_array(array: np.ndarray, chunk_key: Mapping[str, Any]) -> None:
    _validate_chunk_key(chunk_key)
    if array.dtype != ROW_DTYPE or array.shape != (CHUNK_SIZE,):
        raise RunnerIntegrityError("chunk dtype/shape does not match the fixed ledger schema")
    start = int(chunk_key["inner_start"])
    stop = int(chunk_key["inner_stop"])
    expected = np.arange(start, stop, dtype=np.uint16)
    if stop - start != CHUNK_SIZE or not np.array_equal(array["inner_index"], expected):
        raise RunnerIntegrityError("chunk rows do not match the exact contiguous inner-index range")
    statuses = array["status"]
    if not np.all(np.isin(statuses, (0, 1))):
        raise RunnerIntegrityError("chunk contains an undefined status code")
    complete = statuses == 0
    failed = statuses == 1
    indicators = (
        "coverage_1", "coverage_2", "joint_coverage", "precision_1", "precision_2", "joint_precision",
    )
    if np.any(complete):
        if np.any(array["selected_outer_index"][complete] >= OUTER_REPLICATES):
            raise RunnerIntegrityError("complete row has no valid selected outer index")
        for field in indicators:
            if not np.all(np.isin(array[field][complete], (0, 1))):
                raise RunnerIntegrityError("complete row has a non-binary indicator")
        if not np.array_equal(
            array["joint_coverage"][complete],
            array["coverage_1"][complete] & array["coverage_2"][complete],
        ):
            raise RunnerIntegrityError("joint coverage does not equal the two marginal indicators")
        if not np.array_equal(
            array["joint_precision"][complete],
            array["precision_1"][complete] & array["precision_2"][complete],
        ):
            raise RunnerIntegrityError("joint precision does not equal the two marginal indicators")
        endpoints = np.column_stack(
            (array["L1"][complete], array["U1"][complete], array["L2"][complete], array["U2"][complete]),
        )
        if not np.all(np.isfinite(endpoints)):
            raise RunnerIntegrityError("complete row has non-finite interval endpoints")
        if np.any(array["L1"][complete] > array["U1"][complete]) or np.any(
            array["L2"][complete] > array["U2"][complete]
        ):
            raise RunnerIntegrityError("complete row has reversed interval endpoints")
        coverage_1 = (array["L1"][complete] <= 0.0) & (0.0 <= array["U1"][complete])
        coverage_2 = (array["L2"][complete] <= 0.0) & (0.0 <= array["U2"][complete])
        precision_1 = (
            (array["U1"][complete] - array["L1"][complete]) / 2.0 <= HALF_WIDTH_TARGET
        )
        precision_2 = (
            (array["U2"][complete] - array["L2"][complete]) / 2.0 <= HALF_WIDTH_TARGET
        )
        for field, expected_values in (
            ("coverage_1", coverage_1),
            ("coverage_2", coverage_2),
            ("precision_1", precision_1),
            ("precision_2", precision_2),
        ):
            if not np.array_equal(array[field][complete], expected_values):
                raise RunnerIntegrityError(f"complete row {field} disagrees with its interval endpoints")
    if np.any(failed):
        for field in indicators:
            if not np.all(array[field][failed] == 255):
                raise RunnerIntegrityError("status-1 row must use 255 indicator sentinels")
        failed_endpoints = np.column_stack(
            (array["L1"][failed], array["U1"][failed], array["L2"][failed], array["U2"][failed]),
        )
        if not np.all(np.isnan(failed_endpoints)):
            raise RunnerIntegrityError("status-1 row must use NaN endpoint sentinels")
        if np.any(
            (array["selected_outer_index"][failed] != UNAVAILABLE_INDEX)
            & (array["selected_outer_index"][failed] >= OUTER_REPLICATES)
        ):
            raise RunnerIntegrityError("status-1 row has an invalid selected outer index")


def _stage_chunk(
    rows: np.ndarray,
    staging_dir: Path,
    chunk_key: Mapping[str, Any],
) -> dict[str, Any]:
    _validate_chunk_array(rows, chunk_key)
    staging_dir.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=staging_dir, prefix="chunk-", suffix=".npy", delete=False,
        ) as handle:
            temporary_name = handle.name
            np.save(handle, rows, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        staged_path = Path(temporary_name)
        return {
            "staged_name": staged_path.name,
            "sha256": _sha256_file(staged_path),
            "byte_size": staged_path.stat().st_size,
            "status_1_present": bool(np.any(rows["status"] == 1)),
            "worker_pid": os.getpid(),
        }
    except BaseException:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
        raise


_WORKER_CONTEXT: Mapping[str, Any] | None = None


def _worker_main(
    task_queue: Any,
    result_queue: Any,
    context: Mapping[str, Any],
) -> None:
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context
    while True:
        message = task_queue.get()
        if message is None:
            return
        work_id, task = message
        try:
            if _WORKER_CONTEXT is None:
                raise RunnerIntegrityError("worker context was not initialized")
            rows = np.empty(CHUNK_SIZE, dtype=ROW_DTYPE)
            for row_index, inner_index in enumerate(range(task["inner_start"], task["inner_stop"])):
                rows[row_index] = _simulate_one_study(
                    inner_index=inner_index,
                    decile_index=task["decile"],
                    projection=task["projection"],
                    bundles=task["R"],
                    paths=task["T"],
                    resource_only=task["resource_only"],
                    context=_WORKER_CONTEXT,
                )
            result = _stage_chunk(rows, Path(task["staging_dir"]), task["chunk_key"])
            result_queue.put((work_id, "ok", result))
        except BaseException as exc:
            result_queue.put((work_id, "error", type(exc).__name__, str(exc)))


class WorkerPool:
    """Small explicit spawn pool with a hard-deadline termination path."""

    def __init__(self, context: Mapping[str, Any], workers: int = WORKERS):
        if workers != WORKERS:
            raise ValueError("protocol v1 requires exactly six workers")
        self.context = mp.get_context("spawn")
        self.task_queue = self.context.Queue()
        self.result_queue = self.context.Queue()
        self.processes = [
            self.context.Process(
                target=_worker_main,
                args=(self.task_queue, self.result_queue, context),
                name=f"p5a-v2-design-{index}",
            )
            for index in range(WORKERS)
        ]
        self._next_work_id = 0
        self._closed = False
        try:
            for process in self.processes:
                process.start()
        except BaseException:
            self.terminate()
            raise

    def run_wave(
        self,
        tasks: Sequence[Mapping[str, Any]],
        *,
        deadline: float,
        sampler: "ResourceSampler | None" = None,
    ) -> list[dict[str, Any]]:
        work_ids: list[int] = []
        for task in tasks:
            work_id = self._next_work_id
            self._next_work_id += 1
            work_ids.append(work_id)
            self.task_queue.put((work_id, dict(task)))
        received: dict[int, dict[str, Any]] = {}
        while len(received) < len(work_ids):
            if sampler is not None:
                if sampler.measurement_error is not None:
                    self.terminate()
                    raise ResourceLimitError(f"resource measurement failed: {sampler.measurement_error}")
                if sampler.peak_rss_bytes > MAX_PEAK_RSS_BYTES:
                    self.terminate()
                    raise ResourceLimitError("aggregate runner RSS exceeded the 6 GiB protocol cap")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.terminate()
                raise TimeoutError("the fixed 24-hour protocol runtime limit was reached")
            try:
                message = self.result_queue.get(timeout=min(1.0, remaining))
            except queue.Empty:
                exited = [process for process in self.processes if process.exitcode is not None]
                if exited:
                    self.terminate()
                    raise RuntimeError(
                        "design-expansion worker exited unexpectedly: "
                        + ", ".join(str(process.exitcode) for process in exited)
                    )
                continue
            work_id, status, *payload = message
            if status != "ok":
                self.terminate()
                raise RuntimeError(f"worker {payload[0]}: {payload[1]}")
            received[work_id] = payload[0]
        return [received[work_id] for work_id in work_ids]

    def close(self) -> None:
        if self._closed:
            return
        for _ in self.processes:
            self.task_queue.put(None)
        for process in self.processes:
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
                if process.is_alive():
                    process.kill()
                    process.join()
        self._close_queues()
        self._closed = True

    def terminate(self) -> None:
        if self._closed:
            return
        for process in self.processes:
            if process.pid is None:
                continue
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join()
        self._close_queues(abort=True)
        self._closed = True

    def _close_queues(self, *, abort: bool = False) -> None:
        for work_queue in (self.task_queue, self.result_queue):
            if abort:
                work_queue.cancel_join_thread()
            work_queue.close()
            if not abort:
                work_queue.join_thread()



class ResourceSampler:
    """Sample aggregate parent/worker RSS and the active staging high-water."""

    def __init__(self, processes: list[Any], staging_dir: Path, interval: float = 0.05):
        self.processes = processes
        self.staging_dir = staging_dir
        self.interval = interval
        self.peak_rss_bytes = 0
        self.peak_staging_bytes = 0
        self.measurement_error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="p5a-v2-resource-sampler", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                pids = [os.getpid()] + [process.pid for process in self.processes if process.pid]
                output = subprocess.run(
                    ["ps", "-o", "rss=", "-p", ",".join(str(pid) for pid in pids)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                rss_kib = [int(line.strip()) for line in output.splitlines() if line.strip()]
                if len(rss_kib) != len(pids):
                    raise RuntimeError("ps did not report every runner/worker process")
                self.peak_rss_bytes = max(self.peak_rss_bytes, sum(rss_kib) * 1024)
                staging_bytes = 0
                if self.staging_dir.is_dir():
                    with os.scandir(self.staging_dir) as entries:
                        for entry in entries:
                            if entry.is_file(follow_symlinks=False):
                                staging_bytes += entry.stat(follow_symlinks=False).st_size
                self.peak_staging_bytes = max(self.peak_staging_bytes, staging_bytes)
            except Exception as exc:  # measurements that cannot be made fail the resource gate
                self.measurement_error = f"{type(exc).__name__}: {exc}"
            self._stop.wait(self.interval)


def _environment_record() -> dict[str, Any]:
    import scipy

    config_stream = io.StringIO()
    with contextlib.redirect_stdout(config_stream):
        np.__config__.show()
    config_text = config_stream.getvalue().casefold()
    blas = "apple_accelerate" if "accelerate" in config_text else "unrecognized"
    return {
        "platform_system": platform.system(),
        "platform_release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "blas_backend": blas,
        "veclib_maximum_threads": os.environ.get("VECLIB_MAXIMUM_THREADS"),
        "worker_processes": WORKERS,
    }


def _validate_environment() -> tuple[dict[str, Any], str, int]:
    record = _environment_record()
    expected = {
        "platform_system": "Darwin",
        "platform_release": "27.0.0",
        "machine": "arm64",
        "python": "3.11.15",
        "numpy": "2.4.6",
        "scipy": "1.17.1",
        "blas_backend": "apple_accelerate",
        "veclib_maximum_threads": "1",
        "worker_processes": 6,
    }
    mismatches = {
        field: {"expected": value, "observed": record.get(field)}
        for field, value in expected.items()
        if record.get(field) != value
    }
    if mismatches:
        raise RunnerIntegrityError(f"nominated software/platform/thread environment mismatch: {mismatches}")
    digest = _sha256_bytes(_canonical_json(record))
    free_scratch = shutil.disk_usage(RESULTS_DIR).free
    if free_scratch < MIN_FREE_SCRATCH_BYTES:
        raise RunnerIntegrityError("less than 8 GiB of free scratch space is available")
    return record, digest, free_scratch


def _verify_runner_review() -> dict[str, Any]:
    if not RUNNER_REVIEW_PATH.is_file():
        raise PermissionError("independent runner review manifest is required before execution")
    review = json.loads(RUNNER_REVIEW_PATH.read_text(encoding="utf-8"))
    if review.get("schema") != RUNNER_REVIEW_SCHEMA or review.get("verdict") != "APPROVE":
        raise PermissionError("independent runner review has not approved this version")
    reviewed_paths = {
        "tools/p5_a_v2_design_expansion.py": Path(__file__).resolve(),
        "tests/test_p5_a_v2_design_expansion.py": TEST_PATH,
        "docs/p5_a_v2_design_expansion_protocol_v1.md": PROTOCOL_PATH,
        "docs/p5_a_v2_inference_repair.md": REPAIR_DOC_PATH,
        "tools/p5_a_v2_inference_repair.py": Path(repair.__file__).resolve(),
    }
    recorded = review.get("reviewed_sha256", {})
    for relative, path in reviewed_paths.items():
        if not path.is_file() or recorded.get(relative) != _sha256_file(path):
            raise PermissionError(f"runner review manifest does not cover the current file: {relative}")
    return review


def _verify_sources() -> tuple[dict[str, str], dict[str, Any]]:
    for relative, expected in EXPECTED_STATIC_HASHES.items():
        path = ROOT / relative
        if not path.is_file() or _sha256_file(path) != expected:
            raise RunnerIntegrityError(f"frozen design-expansion source hash mismatch: {relative}")
    _, source_hashes = repair._verify_pilot_pins()
    repair_review = repair._verify_review_manifest()
    runner_review = _verify_runner_review()
    source_hashes = dict(source_hashes)
    source_hashes["docs/p5_a_v2_design_expansion_protocol_v1.md"] = _sha256_file(PROTOCOL_PATH)
    source_hashes["docs/p5_a_v2_inference_repair.md"] = _sha256_file(REPAIR_DOC_PATH)
    source_hashes["tools/p5_a_v2_inference_repair.py"] = _sha256_file(Path(repair.__file__).resolve())
    source_hashes["results/blocker_b/p5_a_v2_inference_repair_v1_result.json"] = _sha256_file(
        REPAIR_RESULT_PATH,
    )
    source_hashes["results/blocker_b/p5_a_v2_inference_repair_v1_arrays.npz"] = _sha256_file(
        REPAIR_ARRAYS_PATH,
    )
    source_hashes["results/blocker_b/p5_a_v2_inference_repair_review.json"] = _sha256_file(
        REPAIR_REVIEW_PATH,
    )
    source_hashes["results/blocker_b/p5_a_v2_design_expansion_runner_review.json"] = _sha256_file(
        RUNNER_REVIEW_PATH,
    )

    reviewed_result = json.loads(REPAIR_RESULT_PATH.read_text(encoding="utf-8"))
    if (
        reviewed_result.get("schema") != repair.RESULT_SCHEMA
        or reviewed_result.get("status") != "complete_transparent_pilot_reanalysis"
        or reviewed_result.get("execution_scope", {}).get("generated_new_paths") is not False
        or reviewed_result.get("execution_scope", {}).get("refit_n4sid") is not False
        or reviewed_result.get("execution_scope", {}).get("confirmatory_fitting_run") is not False
        or reviewed_result.get("execution_scope", {}).get("confirmatory_authorized") is not False
    ):
        raise RunnerIntegrityError("reviewed repair artifact violates the frozen non-confirmatory scope")
    oracle_result = reviewed_result.get("oracle_path_bootstrap_gate", {}).get("result", {})
    if float(oracle_result.get("lower_95_percentile_bound", math.nan)) != DELTA_REFERENCE:
        raise RunnerIntegrityError("fixed precision reference no longer matches the reviewed oracle gate")
    if tuple(repair.PRECISION_METRICS) != (
        "delta_history_n4sid_N32/h1",
        "gap_reduction_4_to_32_n4sid/h1",
    ):
        raise RunnerIntegrityError("the two frozen design outcomes do not match the approved protocol")
    return source_hashes, {
        "repair_review_sha256": _sha256_file(REPAIR_REVIEW_PATH),
        "runner_review_sha256": _sha256_file(RUNNER_REVIEW_PATH),
        "repair_review": repair_review,
        "runner_review": runner_review,
    }


def _load_outcomes() -> np.ndarray:
    scores = repair._load_score_batches()
    metric_batches = repair.build_contrast_batches(scores)
    outcomes = np.stack([metric_batches[name] for name in repair.PRECISION_METRICS], axis=-1)
    if outcomes.shape != (12, 32, BATCHES, 2) or not np.all(np.isfinite(outcomes)):
        raise RunnerIntegrityError("the frozen two-outcome score array has an invalid shape or value")
    return np.asarray(outcomes, dtype=np.float64, order="C")


def _estimate_outer_ensemble(
    outcomes: np.ndarray,
    *,
    resource_only: bool,
    deadline: float | None = None,
) -> OuterEnsemble:
    raw_components = {
        name: np.empty((OUTER_REPLICATES, 2, 2), dtype=np.float64, order="C")
        for name in COMPONENT_NAMES
    }
    projected_components = {
        method: {
            name: np.empty((OUTER_REPLICATES, 2, 2), dtype=np.float64, order="C")
            for name in COMPONENT_NAMES
        }
        for method in PROJECTION_METHODS
    }
    projection_diagnostics: dict[str, list[dict[str, Any]]] = {
        method: [] for method in PROJECTION_METHODS
    }
    resample_indices: list[dict[str, Any]] = []

    for outer_index in range(OUTER_REPLICATES):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("the fixed 24-hour protocol runtime limit was reached during outer resampling")
        rng = _rng_for_key(_outer_spawn_key(outer_index, resource_only=resource_only))
        bundle_indices = rng.integers(12, size=12)
        path_indices = rng.integers(32, size=32)
        batch_indices = rng.integers(8, size=(32, 8))
        sample = outcomes[
            bundle_indices[:, None, None],
            path_indices[None, :, None],
            batch_indices[None, :, :],
            :,
        ]
        try:
            estimate = repair.estimate_shared_batch_components(sample)
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise NonEstimableError(
                f"outer component estimate {outer_index} failed numerically",
            ) from exc
        raw = {
            name: np.asarray(estimate["raw_component_covariances"][name], dtype=np.float64)
            for name in COMPONENT_NAMES
        }
        if any(matrix.shape != (2, 2) or not np.all(np.isfinite(matrix)) for matrix in raw.values()):
            raise NonEstimableError(f"outer component estimate {outer_index} is non-finite or malformed")
        for name, matrix in raw.items():
            raw_components[name][outer_index] = matrix
        resample_indices.append(
            {
                "outer_index": outer_index,
                "spawn_key": list(_outer_spawn_key(outer_index, resource_only=resource_only)),
                "bundle_indices": bundle_indices.tolist(),
                "path_indices": path_indices.tolist(),
                "shared_batch_indices": batch_indices.tolist(),
            },
        )
        for method in PROJECTION_METHODS:
            try:
                projected, diagnostics = repair.project_components(raw, method)
            except (ValueError, np.linalg.LinAlgError) as exc:
                raise NonEstimableError(
                    f"outer projection {outer_index}/{method} failed numerically",
                ) from exc
            try:
                _canonical_json(diagnostics)
            except (TypeError, ValueError) as exc:
                raise NonEstimableError(
                    f"outer projection {outer_index}/{method} diagnostics are invalid",
                ) from exc
            for name in COMPONENT_NAMES:
                covariance = np.asarray(projected[name], dtype=np.float64)
                if covariance.shape != (2, 2) or not np.all(np.isfinite(covariance)):
                    raise NonEstimableError(f"outer projection {outer_index}/{method}/{name} is invalid")
                try:
                    factor = repair._covariance_factor(covariance)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    raise NonEstimableError(
                        f"outer projection {outer_index}/{method}/{name} cannot be factored",
                    ) from exc
                if not np.all(np.isfinite(factor)):
                    raise NonEstimableError(f"outer projection {outer_index}/{method}/{name} factor is invalid")
                projected_components[method][name][outer_index] = covariance
            projection_diagnostics[method].append(
                {
                    name: diagnostics[name]
                    for name in COMPONENT_NAMES
                },
            )

    largest_eigenvalues: dict[tuple[int, int, str], np.ndarray] = {}
    sorted_outer_indices: dict[tuple[int, int, str], np.ndarray] = {}
    for bundles in R_GRID:
        for paths in T_GRID:
            for method in PROJECTION_METHODS:
                key = (bundles, paths, method)
                largest = np.empty(OUTER_REPLICATES, dtype=np.float64)
                for outer_index in range(OUTER_REPLICATES):
                    if deadline is not None and outer_index % 100 == 0 and time.monotonic() >= deadline:
                        raise TimeoutError("the fixed 24-hour protocol runtime limit was reached during rank construction")
                    components = {
                        name: projected_components[method][name][outer_index]
                        for name in COMPONENT_NAMES
                    }
                    try:
                        predicted = repair.mean_covariance(components, bundles, paths, BATCHES)
                        if predicted.shape != (2, 2) or not np.all(np.isfinite(predicted)):
                            raise NonEstimableError(f"predicted covariance is invalid for {key}/{outer_index}")
                        eigenvalues = np.linalg.eigvalsh(predicted)
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        raise NonEstimableError(
                            f"predicted covariance failed numerically for {key}/{outer_index}",
                        ) from exc
                    if not np.all(np.isfinite(eigenvalues)):
                        raise NonEstimableError(f"predicted covariance eigenvalues are invalid for {key}/{outer_index}")
                    largest[outer_index] = float(eigenvalues[-1])
                order = np.asarray(
                    sorted(range(OUTER_REPLICATES), key=lambda index: (float(largest[index]), index)),
                    dtype=np.uint16,
                ).reshape((DECILES, OUTER_REPLICATES // DECILES))
                largest_eigenvalues[key] = largest
                sorted_outer_indices[key] = order
    return OuterEnsemble(
        raw_components=raw_components,
        projected_components=projected_components,
        projection_diagnostics=projection_diagnostics,
        resample_indices=resample_indices,
        largest_eigenvalues=largest_eigenvalues,
        sorted_outer_indices=sorted_outer_indices,
    )


def _outer_manifest_payload(
    outer: OuterEnsemble,
    *,
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment_digest: str,
    resource_only: bool,
) -> dict[str, Any]:
    resamples: list[dict[str, Any]] = []
    for outer_index in range(OUTER_REPLICATES):
        resample = dict(outer.resample_indices[outer_index])
        resample["raw_component_covariances"] = {
            name: outer.raw_components[name][outer_index].tolist()
            for name in COMPONENT_NAMES
        }
        resample["projections"] = {
            method: {
                "projected_component_covariances": {
                    name: outer.projected_components[method][name][outer_index].tolist()
                    for name in COMPONENT_NAMES
                },
                "diagnostics": outer.projection_diagnostics[method][outer_index],
            }
            for method in PROJECTION_METHODS
        }
        resamples.append(resample)
    rankings: list[dict[str, Any]] = []
    for bundles in R_GRID:
        for paths in T_GRID:
            for method in PROJECTION_METHODS:
                key = (bundles, paths, method)
                order = outer.sorted_outer_indices[key].reshape(-1)
                rankings.append(
                    {
                        "R": bundles,
                        "T": paths,
                        "projection": method,
                        "largest_eigenvalue_by_outer_index": outer.largest_eigenvalues[key].tolist(),
                        "sorted_outer_indices": order.tolist(),
                        "sorted_largest_eigenvalues": outer.largest_eigenvalues[key][order].tolist(),
                        "decile_boundaries": list(range(0, OUTER_REPLICATES + 1, OUTER_REPLICATES // DECILES)),
                    },
                )
    return {
        "schema": OUTER_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "source_hashes": dict(source_hashes),
        "runner_sha256": runner_sha256,
        "environment_digest": environment_digest,
        "entropy": SEED_ENTROPY,
        "outer_spawn_namespace": [4, 0] if resource_only else [1],
        "resource_only": resource_only,
        "outer_replicates": OUTER_REPLICATES,
        "outer_resamples": resamples,
        "rankings": rankings,
    }


def _outer_from_manifest(payload: Mapping[str, Any]) -> OuterEnsemble:
    if payload.get("schema") != OUTER_SCHEMA or payload.get("resource_only") is not False:
        raise RunnerIntegrityError("outer manifest schema/resource namespace is invalid")
    resamples = payload.get("outer_resamples")
    if not isinstance(resamples, list) or len(resamples) != OUTER_REPLICATES:
        raise RunnerIntegrityError("outer manifest does not contain all 1,000 resamples")
    raw = {
        name: np.empty((OUTER_REPLICATES, 2, 2), dtype=np.float64)
        for name in COMPONENT_NAMES
    }
    projected = {
        method: {
            name: np.empty((OUTER_REPLICATES, 2, 2), dtype=np.float64)
            for name in COMPONENT_NAMES
        }
        for method in PROJECTION_METHODS
    }
    diagnostics = {method: [] for method in PROJECTION_METHODS}
    indices: list[dict[str, Any]] = []
    for expected_index, resample in enumerate(resamples):
        if resample.get("outer_index") != expected_index:
            raise RunnerIntegrityError("outer manifest indices are not contiguous and ordered")
        indices.append(
            {
                field: resample[field]
                for field in (
                    "outer_index", "spawn_key", "bundle_indices", "path_indices", "shared_batch_indices",
                )
            },
        )
        for name in COMPONENT_NAMES:
            raw[name][expected_index] = np.asarray(
                resample["raw_component_covariances"][name], dtype=np.float64,
            )
        for method in PROJECTION_METHODS:
            projection_payload = resample["projections"][method]
            for name in COMPONENT_NAMES:
                projected[method][name][expected_index] = np.asarray(
                    projection_payload["projected_component_covariances"][name], dtype=np.float64,
                )
            diagnostics[method].append(projection_payload["diagnostics"])
    rankings = payload.get("rankings")
    if not isinstance(rankings, list) or len(rankings) != len(R_GRID) * len(T_GRID) * len(PROJECTION_METHODS):
        raise RunnerIntegrityError("outer manifest ranking family is incomplete")
    largest: dict[tuple[int, int, str], np.ndarray] = {}
    ordered: dict[tuple[int, int, str], np.ndarray] = {}
    ranking_by_key = {
        (item.get("R"), item.get("T"), item.get("projection")): item
        for item in rankings
    }
    for bundles in R_GRID:
        for paths in T_GRID:
            for method in PROJECTION_METHODS:
                key = (bundles, paths, method)
                item = ranking_by_key.get(key)
                if item is None:
                    raise RunnerIntegrityError(f"outer manifest is missing ranking {key}")
                values = np.asarray(item["largest_eigenvalue_by_outer_index"], dtype=np.float64)
                order = np.asarray(item["sorted_outer_indices"], dtype=np.uint16)
                if values.shape != (OUTER_REPLICATES,) or order.shape != (OUTER_REPLICATES,):
                    raise RunnerIntegrityError(f"outer ranking shape is invalid for {key}")
                if not np.all(np.isfinite(values)) or set(order.tolist()) != set(range(OUTER_REPLICATES)):
                    raise RunnerIntegrityError(f"outer ranking values/order are invalid for {key}")
                expected_order = np.asarray(
                    sorted(range(OUTER_REPLICATES), key=lambda index: (float(values[index]), index)),
                    dtype=np.uint16,
                )
                if not np.array_equal(order, expected_order):
                    raise RunnerIntegrityError(f"outer ranking does not implement the frozen tie-break for {key}")
                if item.get("decile_boundaries") != list(
                    range(0, OUTER_REPLICATES + 1, OUTER_REPLICATES // DECILES),
                ):
                    raise RunnerIntegrityError(f"outer decile boundaries are invalid for {key}")
                largest[key] = values
                ordered[key] = order.reshape((DECILES, OUTER_REPLICATES // DECILES))
    for arrays in (raw, *(projected[method] for method in PROJECTION_METHODS)):
        if any(not np.all(np.isfinite(array)) for array in arrays.values()):
            raise RunnerIntegrityError("outer manifest contains non-finite covariance outputs")
    return OuterEnsemble(raw, projected, diagnostics, indices, largest, ordered)


def _outer_worker_context(outcomes: np.ndarray, outer: OuterEnsemble) -> dict[str, Any]:
    return {
        "outcomes": outcomes,
        "projected_components": outer.projected_components,
        "sorted_outer_indices": outer.sorted_outer_indices,
    }


def _chunk_key(
    *,
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment_digest: str,
    projection: str,
    bundles: int,
    paths: int,
    decile: int,
    inner_start: int,
    inner_stop: int,
) -> dict[str, Any]:
    return {
        "protocol_hash": PROTOCOL_SHA256,
        "source_hashes": dict(source_hashes),
        "runner_hash": runner_sha256,
        "environment_digest": environment_digest,
        "entropy": SEED_ENTROPY,
        "projection": projection,
        "R": bundles,
        "T": paths,
        "decile": decile,
        "inner_start": inner_start,
        "inner_stop": inner_stop,
    }


def _chunk_key_id(key: Mapping[str, Any]) -> str:
    return _sha256_bytes(_canonical_json(key))


def _chunk_filename(key: Mapping[str, Any]) -> str:
    projection = str(key["projection"])
    return (
        f"{projection}_R{key['R']}_T{key['T']}_d{key['decile']:02d}_"
        f"i{key['inner_start']:04d}-{key['inner_stop']:04d}.npy"
    )


def _all_chunk_specs(
    *,
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment_digest: str,
    staging_dir: Path,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for bundles in R_GRID:
        for paths in T_GRID:
            for decile in range(DECILES):
                for projection in PROJECTION_METHODS:
                    for start in range(0, INNER_STUDIES, CHUNK_SIZE):
                        stop = start + CHUNK_SIZE
                        key = _chunk_key(
                            source_hashes=source_hashes,
                            runner_sha256=runner_sha256,
                            environment_digest=environment_digest,
                            projection=projection,
                            bundles=bundles,
                            paths=paths,
                            decile=decile,
                            inner_start=start,
                            inner_stop=stop,
                        )
                        tasks.append(
                            {
                                "chunk_key": key,
                                "projection": projection,
                                "R": bundles,
                                "T": paths,
                                "decile": decile,
                                "inner_start": start,
                                "inner_stop": stop,
                                "resource_only": False,
                                "staging_dir": str(staging_dir),
                            },
                        )
    return tasks


class ChunkStore:
    """Append-only journal and atomically published fixed-width chunk files."""

    def __init__(self, run_dir: Path, identity: Mapping[str, Any]):
        if run_dir.is_symlink():
            raise RunnerIntegrityError("run directory must not be a symlink")
        self.run_dir = run_dir
        self.staging_dir = run_dir / ".staging"
        self.chunks_dir = run_dir / "chunks"
        self.journal_path = run_dir / "ledger.jsonl"
        self.identity = dict(identity)
        self.states: dict[str, dict[str, Any]] = {}
        self.committed_bytes = 0
        if self.staging_dir.is_symlink() or self.chunks_dir.is_symlink() or self.journal_path.is_symlink():
            raise RunnerIntegrityError("run storage paths must not be symlinks")
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self._load_and_recover()

    def _append(self, event: Mapping[str, Any]) -> None:
        remaining = memoryview(_canonical_json(event) + b"\n")
        created = not self.journal_path.exists()
        descriptor = os.open(self.journal_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            while remaining:
                written = os.write(descriptor, remaining)
                if written <= 0:
                    raise OSError("short write while appending the run ledger")
                remaining = remaining[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        if created:
            _fsync_directory(self.run_dir)

    def _read_events(self) -> list[dict[str, Any]]:
        if not self.journal_path.exists():
            return []
        content = self.journal_path.read_bytes()
        complete_end = content.rfind(b"\n") + 1
        if complete_end != len(content):
            with self.journal_path.open("r+b") as handle:
                handle.truncate(complete_end)
                handle.flush()
                os.fsync(handle.fileno())
            content = content[:complete_end]
        events: list[dict[str, Any]] = []
        for line in content.splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("schema") != LEDGER_SCHEMA:
                raise RunnerIntegrityError("ledger event schema mismatch")
            events.append(event)
        return events

    def _load_and_recover(self) -> None:
        events = self._read_events()
        for event in events:
            key = event.get("chunk_key")
            if not isinstance(key, dict) or event.get("chunk_key_id") != _chunk_key_id(key):
                raise RunnerIntegrityError("ledger event has an invalid chunk key")
            _validate_chunk_key(key)
            expected_identity = {
                "protocol_hash": self.identity["protocol_sha256"],
                "source_hashes": self.identity["source_hashes"],
                "runner_hash": self.identity["runner_sha256"],
                "environment_digest": self.identity["environment_digest"],
                "entropy": self.identity["entropy"],
            }
            if any(key.get(field) != value for field, value in expected_identity.items()):
                raise RunnerIntegrityError("ledger chunk key does not match its run identity")
            key_id = event["chunk_key_id"]
            previous = self.states.get(key_id)
            event_type = event.get("event")
            if event_type == "pending":
                if previous is not None and previous.get("event") not in ("abandoned",):
                    raise RunnerIntegrityError("duplicate pending/committed chunk key in ledger")
                self.states[key_id] = dict(event)
            elif event_type == "committed":
                if previous is None or previous.get("event") != "pending":
                    raise RunnerIntegrityError("committed chunk has no matching pending journal record")
                if previous.get("sha256") != event.get("sha256"):
                    raise RunnerIntegrityError("pending and committed chunk hashes disagree")
                self.states[key_id] = dict(event)
            elif event_type == "abandoned":
                if previous is None or previous.get("event") != "pending":
                    raise RunnerIntegrityError("abandoned chunk has no matching pending journal record")
                self.states[key_id] = dict(event)
            else:
                raise RunnerIntegrityError("unknown chunk journal event")

        for key_id, state in list(self.states.items()):
            if state.get("event") == "committed":
                key = state["chunk_key"]
                target = self.chunks_dir / _chunk_filename(key)
                if target.is_symlink() or not target.is_file() or _sha256_file(target) != state.get("sha256"):
                    raise RunnerIntegrityError("committed chunk is missing, symlinked, or its hash changed")
                self._validate_file(target, key)
            elif state.get("event") == "pending":
                self._recover_pending(state)

        committed_filenames = {
            _chunk_filename(state["chunk_key"])
            for state in self.states.values()
            if state.get("event") == "committed"
        }
        for entry in self.chunks_dir.iterdir():
            if entry.is_symlink() or not entry.is_file() or entry.name not in committed_filenames:
                raise RunnerIntegrityError(f"chunks directory contains an unregistered path: {entry.name}")
        self.committed_bytes = sum(
            (self.chunks_dir / _chunk_filename(state["chunk_key"])).stat().st_size
            for state in self.states.values()
            if state.get("event") == "committed"
        )

        referenced = {
            state.get("staged_name")
            for state in self.states.values()
            if state.get("event") == "pending"
        }
        for entry in self.staging_dir.iterdir():
            if entry.is_file() and entry.name.startswith("chunk-") and entry.name.endswith(".npy"):
                if entry.name not in referenced:
                    entry.unlink()

    def _validate_file(self, path: Path, key: Mapping[str, Any]) -> None:
        try:
            array = np.load(path, allow_pickle=False)
        except Exception as exc:
            raise RunnerIntegrityError(f"cannot read fixed-width chunk {path.name}") from exc
        _validate_chunk_array(array, key)

    def _recover_pending(self, pending: Mapping[str, Any]) -> None:
        key = pending["chunk_key"]
        target = self.chunks_dir / _chunk_filename(key)
        staged_name = pending.get("staged_name")
        if (
            not isinstance(staged_name, str)
            or Path(staged_name).name != staged_name
            or not staged_name.startswith("chunk-")
            or not staged_name.endswith(".npy")
        ):
            raise RunnerIntegrityError("pending chunk has an invalid staging filename")
        staged = self.staging_dir / staged_name
        if staged.is_symlink() or target.is_symlink():
            raise RunnerIntegrityError("pending or published chunk must not be a symlink")
        expected_hash = pending.get("sha256")
        if target.exists():
            if _sha256_file(target) != expected_hash:
                raise RunnerIntegrityError("published chunk conflicts with its pending hash")
            self._validate_file(target, key)
            self._append(
                {
                    "schema": LEDGER_SCHEMA,
                    "event": "committed",
                    "chunk_key_id": _chunk_key_id(key),
                    "chunk_key": key,
                    "sha256": expected_hash,
                    "byte_size": target.stat().st_size,
                    "filename": target.name,
                    "recovered": True,
                },
            )
            self.states[_chunk_key_id(key)] = {
                "schema": LEDGER_SCHEMA,
                "event": "committed",
                "chunk_key_id": _chunk_key_id(key),
                "chunk_key": key,
                "sha256": expected_hash,
                "filename": target.name,
            }
            staged.unlink(missing_ok=True)
            return
        if staged.is_file() and _sha256_file(staged) == expected_hash:
            self._validate_file(staged, key)
            os.link(staged, target)
            _fsync_directory(self.chunks_dir)
            self._append(
                {
                    "schema": LEDGER_SCHEMA,
                    "event": "committed",
                    "chunk_key_id": _chunk_key_id(key),
                    "chunk_key": key,
                    "sha256": expected_hash,
                    "byte_size": target.stat().st_size,
                    "filename": target.name,
                    "recovered": True,
                },
            )
            self.states[_chunk_key_id(key)] = {
                "schema": LEDGER_SCHEMA,
                "event": "committed",
                "chunk_key_id": _chunk_key_id(key),
                "chunk_key": key,
                "sha256": expected_hash,
                "filename": target.name,
            }
            staged.unlink(missing_ok=True)
            _fsync_directory(self.staging_dir)
            return
        self._append(
            {
                "schema": LEDGER_SCHEMA,
                "event": "abandoned",
                "chunk_key_id": _chunk_key_id(key),
                "chunk_key": key,
                "sha256": expected_hash,
                "reason": "staging artifact unavailable; deterministic inner indices will be rerun",
            },
        )
        self.states[_chunk_key_id(key)] = {
            "schema": LEDGER_SCHEMA,
            "event": "abandoned",
            "chunk_key_id": _chunk_key_id(key),
            "chunk_key": key,
        }
        staged.unlink(missing_ok=True)

    def is_committed(self, key: Mapping[str, Any]) -> bool:
        key_id = _chunk_key_id(key)
        state = self.states.get(key_id)
        target = self.chunks_dir / _chunk_filename(key)
        if state is None or state.get("event") == "abandoned":
            if target.exists() or target.is_symlink():
                raise RunnerIntegrityError("unregistered chunk file exists; refusing to adopt or overwrite it")
            return False
        if state.get("event") != "committed":
            raise RunnerIntegrityError("chunk has unresolved pending journal state")
        if target.is_symlink() or not target.is_file() or _sha256_file(target) != state.get("sha256"):
            raise RunnerIntegrityError("committed chunk changed after resume validation")
        return True

    def commit(self, key: Mapping[str, Any], staged_name: str, expected_hash: str) -> None:
        key = dict(key)
        key_id = _chunk_key_id(key)
        if self.is_committed(key):
            raise RunnerIntegrityError("attempted to count/publish an already committed chunk")
        if (
            not isinstance(staged_name, str)
            or Path(staged_name).name != staged_name
            or not staged_name.startswith("chunk-")
            or not staged_name.endswith(".npy")
        ):
            raise RunnerIntegrityError("worker returned an invalid staging filename")
        staged = self.staging_dir / staged_name
        target = self.chunks_dir / _chunk_filename(key)
        if staged.is_symlink() or target.is_symlink() or not staged.is_file():
            raise RunnerIntegrityError("staged or published chunk has an unsafe file type")
        if _sha256_file(staged) != expected_hash:
            raise RunnerIntegrityError("staged chunk is missing or its hash changed")
        self._validate_file(staged, key)
        target = self.chunks_dir / _chunk_filename(key)
        pending = {
            "schema": LEDGER_SCHEMA,
            "event": "pending",
            "chunk_key_id": key_id,
            "chunk_key": key,
            "sha256": expected_hash,
            "byte_size": staged.stat().st_size,
            "staged_name": staged_name,
        }
        self._append(pending)
        self.states[key_id] = pending
        os.link(staged, target)
        _fsync_directory(self.chunks_dir)
        committed = {
            "schema": LEDGER_SCHEMA,
            "event": "committed",
            "chunk_key_id": key_id,
            "chunk_key": key,
            "sha256": expected_hash,
            "byte_size": target.stat().st_size,
            "filename": target.name,
        }
        self._append(committed)
        self.states[key_id] = committed
        staged.unlink()
        _fsync_directory(self.staging_dir)
        self.committed_bytes += target.stat().st_size


    def committed_hashes(self) -> dict[str, str]:
        return {
            key_id: str(state["sha256"])
            for key_id, state in self.states.items()
            if state.get("event") == "committed"
        }
    def run_size_bytes(self) -> int:
        fixed_files = sum(
            path.stat().st_size
            for path in (
                self.run_dir / "manifest.json",
                self.run_dir / "outer_manifest.json",
                self.run_dir / "runtime.json",
                self.journal_path,
                self.run_dir / "summary.json",
            )
            if path.is_file()
        )
        staging_bytes = sum(
            path.stat().st_size
            for path in self.staging_dir.iterdir()
            if path.is_file()
        )
        return self.committed_bytes + fixed_files + staging_bytes




def _benchmark_chunk_specs(
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment_digest: str,
    staging_dir: Path,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for decile in (0, 4, 9):
        for projection in PROJECTION_METHODS:
            start, stop = 0, CHUNK_SIZE
            key = _chunk_key(
                source_hashes=source_hashes,
                runner_sha256=runner_sha256,
                environment_digest=environment_digest,
                projection=projection,
                bundles=32,
                paths=64,
                decile=decile,
                inner_start=start,
                inner_stop=stop,
            )
            tasks.append(
                {
                    "chunk_key": key,
                    "projection": projection,
                    "R": 32,
                    "T": 64,
                    "decile": decile,
                    "inner_start": start,
                    "inner_stop": stop,
                    "resource_only": True,
                    "staging_dir": str(staging_dir),
                },
            )
    return tasks


def _make_identity(
    *,
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment_record: Mapping[str, Any],
    environment_digest: str,
    benchmark_sha256: str | None,
) -> dict[str, Any]:
    return {
        "protocol_sha256": PROTOCOL_SHA256,
        "source_hashes": dict(source_hashes),
        "runner_sha256": runner_sha256,
        "environment": dict(environment_record),
        "environment_digest": environment_digest,
        "entropy": SEED_ENTROPY,
        "R_grid": list(R_GRID),
        "T_grid": list(T_GRID),
        "batches": BATCHES,
        "outer_replicates": OUTER_REPLICATES,
        "inner_studies_per_decile_cell_projection": INNER_STUDIES,
        "bootstrap_replicates_per_study": BOOTSTRAP_REPLICATES,
        "chunk_size": CHUNK_SIZE,
        "workers": WORKERS,
        "projection_methods": list(PROJECTION_METHODS),
        "benchmark_report_sha256": benchmark_sha256,
        "confirmatory_execution_authorized": False,
    }


def _runtime_state_payload(identity: Mapping[str, Any], started_at_epoch_seconds: int) -> dict[str, Any]:
    return {
        "schema": RUNTIME_STATE_SCHEMA,
        "run_identity_sha256": _sha256_bytes(_canonical_json(identity)),
        "started_at_epoch_seconds": started_at_epoch_seconds,
        "deadline_at_epoch_seconds": started_at_epoch_seconds + RUNTIME_LIMIT_SECONDS,
        "terminal_failure": False,
    }


def _prepare_run_directory(run_dir: Path) -> None:
    expected_names = {
        ".staging",
        "chunks",
        "ledger.jsonl",
        "manifest.json",
        "outer_manifest.json",
        "runtime.json",
        "summary.json",
    }
    temporary_targets = (
        "manifest.json",
        "outer_manifest.json",
        "runtime.json",
        "summary.json",
    )
    stale_temporaries: list[Path] = []
    for entry in run_dir.iterdir():
        if entry.name in expected_names:
            if entry.name in {".staging", "chunks"}:
                if entry.is_symlink() or not entry.is_dir():
                    raise RunnerIntegrityError("run storage directories must not be symlinks or special files")
            elif entry.is_symlink() or not entry.is_file():
                raise RunnerIntegrityError("run manifest, ledger, and state files must be regular files")
            continue
        is_target_temporary = any(
            entry.name.startswith(f".{target}.") and entry.name.endswith(".tmp")
            for target in temporary_targets
        )
        is_terminal_temporary = entry.name.startswith(".runtime-state-") and entry.name.endswith(".tmp")
        if is_terminal_temporary:
            raise RunnerIntegrityError("interrupted terminal-state marker; refusing resume")
        if not is_target_temporary:
            raise RunnerIntegrityError(f"run directory contains an unregistered path: {entry.name}")
        if entry.is_symlink() or not entry.is_file():
            raise RunnerIntegrityError("stale atomic-write artifact is not a regular file")
        stale_temporaries.append(entry)
    for entry in stale_temporaries:
        entry.unlink()
    if stale_temporaries:
        _fsync_directory(run_dir)


def _run_directory_size_bytes(run_dir: Path) -> int:
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise RunnerIntegrityError("run directory must be a real directory")
    total = 0
    for entry in run_dir.rglob("*"):
        if entry.is_symlink():
            raise RunnerIntegrityError("run directory contains a symlink")
        if entry.is_file():
            total += entry.stat().st_size
        elif not entry.is_dir():
            raise RunnerIntegrityError("run directory contains a special file")
    return total


def _load_or_create_runtime_state(run_dir: Path, identity: Mapping[str, Any]) -> dict[str, Any]:
    path = run_dir / "runtime.json"
    if path.is_symlink():
        raise RunnerIntegrityError("run runtime state must not be a symlink")
    if path.exists():
        if not path.is_file():
            raise RunnerIntegrityError("run runtime state is not a regular file")
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RunnerIntegrityError("run runtime state is unreadable") from exc
        if not isinstance(state, dict):
            raise RunnerIntegrityError("run runtime state must be a JSON object")
        if (
            state.get("schema") != RUNTIME_STATE_SCHEMA
            or state.get("run_identity_sha256") != _sha256_bytes(_canonical_json(identity))
            or type(state.get("started_at_epoch_seconds")) is not int
            or type(state.get("deadline_at_epoch_seconds")) is not int
            or state["deadline_at_epoch_seconds"] - state["started_at_epoch_seconds"]
            != RUNTIME_LIMIT_SECONDS
        ):
            raise RunnerIntegrityError("run runtime state does not match the frozen identity or deadline")
        if state.get("terminal_failure") is not False:
            raise RunnerIntegrityError("run is terminal after a runtime or resource failure")
        return state
    state = _runtime_state_payload(identity, int(time.time()))
    _write_new_json(path, state)
    return state


def _mark_runtime_terminal(run_dir: Path, runtime_state: Mapping[str, Any]) -> dict[str, Any]:
    path = run_dir / "runtime.json"
    if path.is_symlink() or not path.is_file():
        raise RunnerIntegrityError("cannot mark a missing or symlinked runtime state terminal")
    terminal_state = dict(runtime_state)
    terminal_state["terminal_failure"] = True
    content = _canonical_json(terminal_state) + b"\n"
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=run_dir,
            prefix=".runtime-state-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
        _fsync_directory(run_dir)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    return terminal_state




def _verify_run_manifest(
    path: Path,
    expected_identity: Mapping[str, Any],
    runtime_state: Mapping[str, Any],
) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise RunnerIntegrityError("run manifest is missing or is a symlink")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise RunnerIntegrityError("run manifest must be a JSON object")
    if manifest.get("schema") != RUN_SCHEMA or manifest.get("identity") != dict(expected_identity):
        raise RunnerIntegrityError("resume identity does not match protocol/source/runner/environment/budget")
    if manifest.get("runtime_state_sha256") != _sha256_bytes(_canonical_json(runtime_state)):
        raise RunnerIntegrityError("run runtime state differs from the frozen run manifest")
    if manifest.get("ledger_schema") != LEDGER_SCHEMA:
        raise RunnerIntegrityError("run manifest ledger schema mismatch")
    if (
        not isinstance(manifest.get("outer_manifest_sha256"), str)
        or len(manifest["outer_manifest_sha256"]) != 64
        or type(manifest.get("outer_manifest_bytes")) is not int
        or manifest["outer_manifest_bytes"] <= 0
        or manifest.get("benchmark_report_sha256") != expected_identity.get("benchmark_report_sha256")
        or manifest.get("resource_projection") != expected_identity.get("resource_projection")
    ):
        raise RunnerIntegrityError("run manifest resource and outer-manifest fields are invalid")
    authorization = manifest.get("authorization")
    if (
        not isinstance(authorization, dict)
        or authorization.get("expansion_authorized") is not True
        or authorization.get("confirmatory_execution_authorized") is not False
        or manifest.get("confirmatory_execution_authorized") is not False
    ):
        raise RunnerIntegrityError("run manifest must preserve expansion authorization and confirmatory HOLD")
    return manifest


def _validate_benchmark_report(
    path: Path,
    *,
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment_digest: str,
) -> tuple[dict[str, Any], str]:
    if not path.is_file():
        raise PermissionError("a passing resource-benchmark report is required before design expansion")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != BENCHMARK_SCHEMA or report.get("status") != "PASS":
        raise PermissionError("resource-benchmark report is not passing")
    expected = {
        "protocol_sha256": PROTOCOL_SHA256,
        "source_hashes": dict(source_hashes),
        "runner_sha256": runner_sha256,
        "environment_digest": environment_digest,
        "confirmatory_execution_authorized": False,
        "expansion_benchmark_authorized": True,
        "resource_namespace": "(4,...)",
        "statistical_outputs_persisted": False,
        "coverage_or_precision_denominators_emitted": False,
    }
    for field, value in expected.items():
        if report.get(field) != value:
            raise PermissionError(f"resource benchmark does not match current run input: {field}")
    if _sha256_bytes(_canonical_json(report.get("environment"))) != environment_digest:
        raise PermissionError("resource benchmark environment record does not match its digest")
    expected_cells = [
        {
            "R": 32,
            "T": 64,
            "decile": decile,
            "projection": projection,
            "inner_start": 0,
            "inner_stop": CHUNK_SIZE,
        }
        for decile in (0, 4, 9)
        for projection in PROJECTION_METHODS
    ]
    if report.get("benchmark_cells") != expected_cells:
        raise PermissionError("resource benchmark did not execute the six frozen maximum-cell chunks")
    measured = report.get("measured")
    measured_names = (
        "outer_stage_seconds",
        "six_chunk_wave_seconds",
        "fixed_setup_seconds",
        "manifest_serialization_seconds",
        "peak_aggregate_rss_bytes",
        "transient_staging_high_water_bytes",
        "maximum_chunk_bytes",
        "complete_manifest_and_ledger_bytes",
        "free_scratch_bytes_before_launch",
    )
    if not isinstance(measured, dict) or any(
        not isinstance(measured.get(name), (int, float))
        or isinstance(measured.get(name), bool)
        for name in measured_names
    ):
        raise PermissionError("resource benchmark measurements are incomplete")
    if report.get("error") is not None:
        raise PermissionError("passing resource benchmark contains an error record")
    if measured.get("all_benchmark_rows_estimable") is not True:
        raise PermissionError("resource benchmark contains a non-estimable ledger row")
    if any(
        not math.isfinite(float(measured[name])) or float(measured[name]) <= 0
        for name in measured_names
    ):
        raise PermissionError("resource benchmark contains a non-finite or non-positive measurement")
    if measured["free_scratch_bytes_before_launch"] < MIN_FREE_SCRATCH_BYTES:
        raise PermissionError("resource benchmark did not have the required free scratch space")
    expected_limits = {
        "runtime_seconds": RUNTIME_LIMIT_SECONDS,
        "peak_rss_bytes": MAX_PEAK_RSS_BYTES,
        "scratch_and_ledger_bytes": MAX_SCRATCH_AND_LEDGER_BYTES,
        "minimum_free_scratch_bytes": MIN_FREE_SCRATCH_BYTES,
        "safety_factor": 2,
    }
    if report.get("limits") != expected_limits:
        raise PermissionError("resource benchmark limits do not match protocol v1")
    expected_projection = {
        "runtime_seconds": 2.0 * (
            measured["outer_stage_seconds"]
            + 5000 * measured["six_chunk_wave_seconds"]
            + measured["fixed_setup_seconds"]
            + measured["manifest_serialization_seconds"]
        ),
        "peak_rss_bytes": 2 * int(measured["peak_aggregate_rss_bytes"]),
        "scratch_and_ledger_bytes": 2 * (
            30000 * int(measured["maximum_chunk_bytes"])
            + int(measured["complete_manifest_and_ledger_bytes"])
            + int(measured["transient_staging_high_water_bytes"])
        ),
    }
    projected = report.get("projection", {})
    if any(
        not math.isclose(float(projected.get(field, math.nan)), float(expected_value), rel_tol=1e-12, abs_tol=1e-9)
        for field, expected_value in expected_projection.items()
    ):
        raise PermissionError("resource benchmark projections do not match the frozen safety formula")
    if (
        expected_projection["runtime_seconds"] > RUNTIME_LIMIT_SECONDS
        or expected_projection["peak_rss_bytes"] > MAX_PEAK_RSS_BYTES
        or expected_projection["scratch_and_ledger_bytes"] > MAX_SCRATCH_AND_LEDGER_BYTES
    ):
        raise PermissionError("resource benchmark projected limits are absent or exceed protocol caps")
    return report, _sha256_file(path)


def _clopper_pearson_lower(successes: int, trials: int, alpha: float = ALPHA_MC) -> float:
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("binomial counts are invalid")
    if successes == 0:
        return 0.0
    from scipy.special import betaincinv

    return float(betaincinv(successes, trials - successes + 1, alpha))


def _summarize_run(run_dir: Path, specs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_gate: dict[tuple[int, int, int, str], list[Path]] = {}
    spec_by_filename: dict[str, Mapping[str, Any]] = {}
    for spec in specs:
        key = spec["chunk_key"]
        filename = _chunk_filename(key)
        spec_by_filename[filename] = spec
        group = (key["R"], key["T"], key["decile"], key["projection"])
        by_gate.setdefault(group, []).append(run_dir / "chunks" / filename)

    summaries: list[dict[str, Any]] = []
    run_has_inconclusive = False
    for bundles in R_GRID:
        for paths in T_GRID:
            for decile in range(DECILES):
                for projection in PROJECTION_METHODS:
                    group = (bundles, paths, decile, projection)
                    chunk_paths = by_gate[group]
                    chunk_paths.sort(key=lambda path: int(path.name.rsplit("i", 1)[1].split("-", 1)[0]))
                    all_rows: list[np.ndarray] = []
                    expected_start = 0
                    for chunk_path in chunk_paths:
                        if not chunk_path.is_file():
                            raise RunnerIntegrityError(f"run is missing required chunk {chunk_path.name}")
                        array = np.load(chunk_path, allow_pickle=False)
                        matching = spec_by_filename.get(chunk_path.name)
                        if matching is None:
                            raise RunnerIntegrityError("run contains a chunk outside the frozen task family")
                        matching_key = matching["chunk_key"]
                        _validate_chunk_array(array, matching_key)
                        if int(matching_key["inner_start"]) != expected_start:
                            raise RunnerIntegrityError("run chunk indices have a gap or duplicate")
                        expected_start = int(matching_key["inner_stop"])
                        all_rows.append(array)
                    rows = np.concatenate(all_rows)
                    if expected_start != INNER_STUDIES or not np.array_equal(
                        rows["inner_index"], np.arange(INNER_STUDIES, dtype=np.uint16),
                    ):
                        raise RunnerIntegrityError("gate does not contain exactly 5,000 ordered studies")
                    invalid_count = int(np.count_nonzero(rows["status"] == 1))
                    record: dict[str, Any] = {
                        "R": bundles,
                        "T": paths,
                        "decile": decile,
                        "projection": projection,
                        "declared_M": INNER_STUDIES,
                        "status_1_rows": invalid_count,
                    }
                    if invalid_count:
                        run_has_inconclusive = True
                        record.update(
                            {
                                "status": "inconclusive",
                                "valid_denominator": None,
                                "S_joint_coverage": None,
                                "S_joint_precision": None,
                                "joint_coverage_lower_bound": None,
                                "joint_precision_lower_bound": None,
                            },
                        )
                    else:
                        record.update(
                            {
                                "status": "complete",
                                "valid_denominator": INNER_STUDIES,
                                "S_coverage_1": int(rows["coverage_1"].sum(dtype=np.uint64)),
                                "S_coverage_2": int(rows["coverage_2"].sum(dtype=np.uint64)),
                                "S_joint_coverage": int(rows["joint_coverage"].sum(dtype=np.uint64)),
                                "S_precision_1": int(rows["precision_1"].sum(dtype=np.uint64)),
                                "S_precision_2": int(rows["precision_2"].sum(dtype=np.uint64)),
                                "S_joint_precision": int(rows["joint_precision"].sum(dtype=np.uint64)),
                            },
                        )
                        record["marginal_coverage_rates"] = [
                            record["S_coverage_1"] / INNER_STUDIES,
                            record["S_coverage_2"] / INNER_STUDIES,
                        ]
                        record["marginal_precision_rates"] = [
                            record["S_precision_1"] / INNER_STUDIES,
                            record["S_precision_2"] / INNER_STUDIES,
                        ]
                        record["joint_coverage_lower_bound"] = _clopper_pearson_lower(
                            record["S_joint_coverage"], INNER_STUDIES,
                        )
                        record["joint_precision_lower_bound"] = _clopper_pearson_lower(
                            record["S_joint_precision"], INNER_STUDIES,
                        )
                    summaries.append(record)

    if run_has_inconclusive:
        candidate = None
        overall_status = "inconclusive"
        selection_status = "no_candidate_due_to_nonestimable_record"
    else:
        pass_by_cell: dict[tuple[int, int], bool] = {}
        for record in summaries:
            key = (record["R"], record["T"])
            passes = (
                record["joint_coverage_lower_bound"] >= COVERAGE_TARGET
                and record["joint_precision_lower_bound"] >= PRECISION_TARGET
            )
            pass_by_cell[key] = pass_by_cell.get(key, True) and passes
        qualifying = [
            (bundles, paths)
            for (bundles, paths), passes in pass_by_cell.items()
            if passes
        ]
        candidate = None
        if qualifying:
            bundles, paths = min(qualifying, key=lambda pair: (pair[0] * pair[1], pair[0], pair[1]))
            candidate = {
                "R": bundles,
                "T": paths,
                "cost_R_times_T": bundles * paths,
                "status": "precision_planning_candidate_only",
                "confirmatory_sample_size": False,
            }
            selection_status = "candidate_for_independent_result_review_only"
        else:
            selection_status = "no_qualifying_design_on_v1_grid"
        overall_status = "complete"
    return {
        "schema": SUMMARY_SCHEMA,
        "status": overall_status,
        "selection_status": selection_status,
        "precision_planning_candidate": candidate,
        "gate_summaries": summaries,
        "alpha_MC": ALPHA_MC,
        "familywise_MC_error_budget": 0.05,
        "number_of_one_sided_bounds": 1200,
        "coverage_lower_bound_target": COVERAGE_TARGET,
        "precision_lower_bound_target": PRECISION_TARGET,
        "half_width_target": HALF_WIDTH_TARGET,
        "delta_reference": DELTA_REFERENCE,
        "confirmatory_sample_size_selected": False,
        "confirmatory_execution_authorized": False,
        "three_contrast_claim_power_assessment": "not_run",
        "P5B_P5C_G4_192D_MAGI": "gated",
    }


def _outer_failure_summary(
    exc: NonEstimableError,
    *,
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment_digest: str,
    benchmark_sha256: str,
    elapsed_seconds: float,
) -> dict[str, Any]:
    return {
        "schema": SUMMARY_SCHEMA,
        "status": "inconclusive",
        "selection_status": "no_candidate_due_to_outer_nonestimable_record",
        "precision_planning_candidate": None,
        "gate_summaries": [],
        "failure_stage": "outer_covariance_ensemble",
        "failure_type": type(exc).__name__,
        "failure_message": str(exc),
        "protocol_sha256": PROTOCOL_SHA256,
        "source_hashes": dict(source_hashes),
        "runner_sha256": runner_sha256,
        "environment_digest": environment_digest,
        "benchmark_report_sha256": benchmark_sha256,
        "outer_manifest_sha256": None,
        "elapsed_seconds": elapsed_seconds,
        "committed_chunk_count": None,
        "alpha_MC": ALPHA_MC,
        "familywise_MC_error_budget": 0.05,
        "number_of_one_sided_bounds": 1200,
        "coverage_lower_bound_target": COVERAGE_TARGET,
        "precision_lower_bound_target": PRECISION_TARGET,
        "half_width_target": HALF_WIDTH_TARGET,
        "delta_reference": DELTA_REFERENCE,
        "confirmatory_sample_size_selected": False,
        "confirmatory_execution_authorized": False,
        "three_contrast_claim_power_assessment": "not_run",
        "P5B_P5C_G4_192D_MAGI": "gated",
    }

def _incomplete_run_summary(
    exc: Exception,
    *,
    failure_stage: str,
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment_digest: str,
    benchmark_sha256: str,
    runtime_state: Mapping[str, Any],
    outer_manifest_sha256: str | None,
    elapsed_seconds: float,
) -> dict[str, Any]:
    return {
        "schema": SUMMARY_SCHEMA,
        "status": "incomplete",
        "selection_status": "no_candidate_due_to_runtime_or_resource_limit",
        "precision_planning_candidate": None,
        "gate_summaries": [],
        "failure_stage": failure_stage,
        "failure_type": type(exc).__name__,
        "failure_message": str(exc),
        "protocol_sha256": PROTOCOL_SHA256,
        "source_hashes": dict(source_hashes),
        "runner_sha256": runner_sha256,
        "environment_digest": environment_digest,
        "benchmark_report_sha256": benchmark_sha256,
        "runtime_state_sha256": _sha256_bytes(_canonical_json(runtime_state)),
        "outer_manifest_sha256": outer_manifest_sha256,
        "elapsed_seconds": elapsed_seconds,
        "committed_chunk_count": None,
        "alpha_MC": ALPHA_MC,
        "familywise_MC_error_budget": 0.05,
        "number_of_one_sided_bounds": 1200,
        "coverage_lower_bound_target": COVERAGE_TARGET,
        "precision_lower_bound_target": PRECISION_TARGET,
        "half_width_target": HALF_WIDTH_TARGET,
        "delta_reference": DELTA_REFERENCE,
        "confirmatory_sample_size_selected": False,
        "confirmatory_execution_authorized": False,
        "three_contrast_claim_power_assessment": "not_run",
        "P5B_P5C_G4_192D_MAGI": "gated",
    }


def _projected_ledger_bytes(
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment_digest: str,
) -> int:
    total = 0
    zero_hash = "0" * 64
    projected_chunk_bytes = CHUNK_SIZE * ROW_DTYPE.itemsize + 1024
    for bundles in R_GRID:
        for paths in T_GRID:
            for decile in range(DECILES):
                for projection in PROJECTION_METHODS:
                    for start in range(0, INNER_STUDIES, CHUNK_SIZE):
                        stop = start + CHUNK_SIZE
                        key = _chunk_key(
                            source_hashes=source_hashes,
                            runner_sha256=runner_sha256,
                            environment_digest=environment_digest,
                            projection=projection,
                            bundles=bundles,
                            paths=paths,
                            decile=decile,
                            inner_start=start,
                            inner_stop=stop,
                        )
                        key_id = _chunk_key_id(key)
                        pending = {
                            "schema": LEDGER_SCHEMA,
                            "event": "pending",
                            "chunk_key_id": key_id,
                            "chunk_key": key,
                            "sha256": zero_hash,
                            "byte_size": projected_chunk_bytes,
                            "staged_name": "chunk-" + "0" * 32 + ".npy",
                        }
                        committed = {
                            "schema": LEDGER_SCHEMA,
                            "event": "committed",
                            "chunk_key_id": key_id,
                            "chunk_key": key,
                            "sha256": zero_hash,
                            "byte_size": projected_chunk_bytes,
                            "filename": _chunk_filename(key),
                        }
                        total += len(_canonical_json(pending)) + 1
                        total += len(_canonical_json(committed)) + 1
    return total
def _projected_summary_bytes(
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment_digest: str,
) -> int:
    zero_hash = "0" * 64
    float_size_proxy = 0.12345678901234568
    gate_summaries = [
        {
            "R": bundles,
            "T": paths,
            "decile": decile,
            "projection": projection,
            "declared_M": INNER_STUDIES,
            "status_1_rows": 0,
            "status": "complete",
            "valid_denominator": INNER_STUDIES,
            "S_coverage_1": INNER_STUDIES,
            "S_coverage_2": INNER_STUDIES,
            "S_joint_coverage": INNER_STUDIES,
            "S_precision_1": INNER_STUDIES,
            "S_precision_2": INNER_STUDIES,
            "S_joint_precision": INNER_STUDIES,
            "marginal_coverage_rates": [float_size_proxy, float_size_proxy],
            "marginal_precision_rates": [float_size_proxy, float_size_proxy],
            "joint_coverage_lower_bound": float_size_proxy,
            "joint_precision_lower_bound": float_size_proxy,
        }
        for bundles in R_GRID
        for paths in T_GRID
        for decile in range(DECILES)
        for projection in PROJECTION_METHODS
    ]
    payload = {
        "schema": SUMMARY_SCHEMA,
        "status": "complete",
        "selection_status": "candidate_for_independent_result_review_only",
        "precision_planning_candidate": None,
        "gate_summaries": gate_summaries,
        "alpha_MC": ALPHA_MC,
        "familywise_MC_error_budget": 0.05,
        "number_of_one_sided_bounds": 1200,
        "coverage_lower_bound_target": COVERAGE_TARGET,
        "precision_lower_bound_target": PRECISION_TARGET,
        "half_width_target": HALF_WIDTH_TARGET,
        "delta_reference": DELTA_REFERENCE,
        "confirmatory_sample_size_selected": False,
        "confirmatory_execution_authorized": False,
        "three_contrast_claim_power_assessment": "not_run",
        "P5B_P5C_G4_192D_MAGI": "gated",
        "protocol_sha256": PROTOCOL_SHA256,
        "source_hashes": dict(source_hashes),
        "runner_sha256": runner_sha256,
        "environment_digest": environment_digest,
        "benchmark_report_sha256": zero_hash,
        "outer_manifest_sha256": zero_hash,
        "runtime_state_sha256": zero_hash,
        "elapsed_seconds": float(RUNTIME_LIMIT_SECONDS),
        "committed_chunk_count": 30000,
    }
    # Reserve per-record room for float formatting and the optional candidate object.
    return len(_canonical_json(payload)) + 256 * len(gate_summaries) + 1



def _resource_benchmark_report(
    *,
    status: str,
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment: Mapping[str, Any],
    environment_digest: str,
    free_scratch_bytes: int,
    outer_seconds: float | None,
    wave_seconds: float | None,
    setup_seconds: float | None,
    manifest_seconds: float | None,
    measured_peak_rss: int | None,
    measured_staging_bytes: int | None,
    maximum_chunk_bytes: int | None,
    complete_manifest_bytes: int | None,
    all_rows_estimable: bool | None,
    error: str | None,
) -> dict[str, Any]:
    projections: dict[str, int | float | None] = {
        "runtime_seconds": None,
        "peak_rss_bytes": None,
        "scratch_and_ledger_bytes": None,
    }
    if None not in (outer_seconds, wave_seconds, setup_seconds, manifest_seconds):
        projections["runtime_seconds"] = 2.0 * (
            float(outer_seconds) + 5000 * float(wave_seconds)
            + float(setup_seconds) + float(manifest_seconds)
        )
    if measured_peak_rss is not None:
        projections["peak_rss_bytes"] = 2 * int(measured_peak_rss)
    if None not in (maximum_chunk_bytes, complete_manifest_bytes, measured_staging_bytes):
        projections["scratch_and_ledger_bytes"] = 2 * (
            30000 * int(maximum_chunk_bytes)
            + int(complete_manifest_bytes)
            + int(measured_staging_bytes)
        )
    passes = (
        status == "MEASURED"
        and all_rows_estimable is True
        and all(
            value is not None and math.isfinite(float(value)) and float(value) > 0
            for value in (
                outer_seconds,
                wave_seconds,
                setup_seconds,
                manifest_seconds,
                measured_peak_rss,
                measured_staging_bytes,
                maximum_chunk_bytes,
                complete_manifest_bytes,
            )
        )
        and projections["runtime_seconds"] is not None
        and projections["runtime_seconds"] <= RUNTIME_LIMIT_SECONDS
        and projections["peak_rss_bytes"] is not None
        and projections["peak_rss_bytes"] <= MAX_PEAK_RSS_BYTES
        and projections["scratch_and_ledger_bytes"] is not None
        and projections["scratch_and_ledger_bytes"] <= MAX_SCRATCH_AND_LEDGER_BYTES
        and free_scratch_bytes >= MIN_FREE_SCRATCH_BYTES
    )
    return {
        "schema": BENCHMARK_SCHEMA,
        "status": "PASS" if passes else "FAIL",
        "protocol_sha256": PROTOCOL_SHA256,
        "source_hashes": dict(source_hashes),
        "runner_sha256": runner_sha256,
        "environment": dict(environment),
        "environment_digest": environment_digest,
        "expansion_benchmark_authorized": True,
        "confirmatory_execution_authorized": False,
        "resource_namespace": "(4,...)",
        "benchmark_cells": [
            {"R": 32, "T": 64, "decile": decile, "projection": projection, "inner_start": 0, "inner_stop": 100}
            for decile in (0, 4, 9)
            for projection in PROJECTION_METHODS
        ],
        "measured": {
            "outer_stage_seconds": outer_seconds,
            "six_chunk_wave_seconds": wave_seconds,
            "fixed_setup_seconds": setup_seconds,
            "manifest_serialization_seconds": manifest_seconds,
            "peak_aggregate_rss_bytes": measured_peak_rss,
            "transient_staging_high_water_bytes": measured_staging_bytes,
            "maximum_chunk_bytes": maximum_chunk_bytes,
            "complete_manifest_and_ledger_bytes": complete_manifest_bytes,
            "all_benchmark_rows_estimable": all_rows_estimable,
            "free_scratch_bytes_before_launch": free_scratch_bytes,
        },
        "projection": projections,
        "limits": {
            "runtime_seconds": RUNTIME_LIMIT_SECONDS,
            "peak_rss_bytes": MAX_PEAK_RSS_BYTES,
            "scratch_and_ledger_bytes": MAX_SCRATCH_AND_LEDGER_BYTES,
            "minimum_free_scratch_bytes": MIN_FREE_SCRATCH_BYTES,
            "safety_factor": 2,
        },
        "statistical_outputs_persisted": False,
        "coverage_or_precision_denominators_emitted": False,
        "error": error,
    }


def run_resource_benchmark(
    *,
    authorized_expansion: bool = False,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Run the separately authorized, resource-only production-path benchmark."""
    if not authorized_expansion:
        raise PermissionError("resource benchmark requires separate explicit expansion authorization")
    report_path = BENCHMARK_REPORT_PATH if report_path is None else Path(report_path)
    if report_path.exists():
        raise FileExistsError("benchmark report already exists; refusing to replace it")
    started = time.monotonic()
    source_hashes, _reviews = _verify_sources()
    runner_sha256 = _sha256_file(Path(__file__).resolve())
    environment, environment_digest, free_scratch = _validate_environment()
    deadline = started + RUNTIME_LIMIT_SECONDS
    setup_started = started
    outcomes = _load_outcomes()
    scratch_parent = RESULTS_DIR
    scratch_context = tempfile.TemporaryDirectory(prefix="p5a_v2_resource_benchmark_", dir=scratch_parent)
    scratch = Path(scratch_context.name)
    staging_dir = scratch / ".staging"
    staging_dir.mkdir()
    sampler = ResourceSampler([], staging_dir)
    sampler.start()
    pool: WorkerPool | None = None
    outer_seconds: float | None = None
    wave_seconds: float | None = None
    setup_seconds: float | None = None
    manifest_seconds: float | None = None
    maximum_chunk_bytes: int | None = None
    manifest_bytes: int | None = None
    all_rows_estimable: bool | None = None
    error: str | None = None
    status = "FAILED"
    try:
        setup_seconds = time.monotonic() - setup_started
        outer_start = time.monotonic()
        outer = _estimate_outer_ensemble(outcomes, resource_only=True, deadline=deadline)
        outer_seconds = time.monotonic() - outer_start
        if sampler.measurement_error is not None:
            raise RunnerIntegrityError(f"resource measurement failed: {sampler.measurement_error}")
        if sampler.peak_rss_bytes > MAX_PEAK_RSS_BYTES:
            raise RunnerIntegrityError("outer stage exceeded the 6 GiB aggregate RSS limit")
        manifest_start = time.monotonic()
        outer_payload = _outer_manifest_payload(
            outer,
            source_hashes=source_hashes,
            runner_sha256=runner_sha256,
            environment_digest=environment_digest,
            resource_only=True,
        )
        outer_manifest_path = scratch / "outer_manifest.json"
        outer_manifest_bytes = _write_new_json(outer_manifest_path, outer_payload)
        temporary_identity = _make_identity(
            source_hashes=source_hashes,
            runner_sha256=runner_sha256,
            environment_record=environment,
            environment_digest=environment_digest,
            benchmark_sha256="0" * 64,
        )
        temporary_identity["resource_projection"] = {
            "runtime_seconds": float(RUNTIME_LIMIT_SECONDS),
            "peak_rss_bytes": MAX_PEAK_RSS_BYTES,
            "scratch_and_ledger_bytes": MAX_SCRATCH_AND_LEDGER_BYTES,
        }
        runtime_state = _runtime_state_payload(temporary_identity, 1_700_000_000)
        runtime_state_bytes = _write_new_json(scratch / "runtime.json", runtime_state)
        projected_outer_manifest_bytes = outer_manifest_bytes + 1
        outer_manifest_sha256 = _sha256_file(outer_manifest_path)
        run_manifest = _write_run_manifest(
            temporary_identity,
            outer_manifest_sha256,
            projected_outer_manifest_bytes,
            runtime_state,
        )
        run_manifest_bytes = _write_new_json(scratch / "manifest.json", run_manifest)
        manifest_bytes = (
            projected_outer_manifest_bytes
            + run_manifest_bytes
            + runtime_state_bytes
            + _projected_ledger_bytes(source_hashes, runner_sha256, environment_digest)
            + _projected_summary_bytes(source_hashes, runner_sha256, environment_digest)
        )
        manifest_seconds = time.monotonic() - manifest_start

        context = _outer_worker_context(outcomes, outer)
        pool = WorkerPool(context)
        sampler.processes.extend(pool.processes)
        task_specs = _benchmark_chunk_specs(
            source_hashes, runner_sha256, environment_digest, staging_dir,
        )
        if len(task_specs) != WORKERS:
            raise RunnerIntegrityError("resource benchmark must contain exactly six fixed chunks")
        chunk_store = ChunkStore(scratch, temporary_identity)
        wave_start = time.monotonic()
        staged_results = pool.run_wave(task_specs, deadline=deadline, sampler=sampler)
        for task, result in zip(task_specs, staged_results, strict=True):
            chunk_store.commit(task["chunk_key"], result["staged_name"], result["sha256"])
        wave_seconds = time.monotonic() - wave_start
        maximum_chunk_bytes = max(
            (scratch / "chunks" / _chunk_filename(task["chunk_key"])).stat().st_size
            for task in task_specs
        )
        all_rows_estimable = not any(
            result["status_1_present"] for result in staged_results
        )
        if sampler.measurement_error is not None:
            raise RunnerIntegrityError(f"resource measurement failed: {sampler.measurement_error}")
        if sampler.peak_rss_bytes > MAX_PEAK_RSS_BYTES:
            raise RunnerIntegrityError("benchmark wave exceeded the 6 GiB aggregate RSS limit")
        status = "MEASURED"
    except (NonEstimableError, RunnerIntegrityError, RuntimeError, TimeoutError, OSError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        sampler.stop()
        if pool is not None and not pool._closed:
            pool.close()
        measured_peak_rss = sampler.peak_rss_bytes if sampler.measurement_error is None else None
        measured_staging_bytes = sampler.peak_staging_bytes if sampler.measurement_error is None else None
        if sampler.measurement_error is not None:
            error = f"resource measurement failed: {sampler.measurement_error}"
            status = "FAILED"
        scratch_context.cleanup()
    report = _resource_benchmark_report(
        status=status,
        source_hashes=source_hashes,
        runner_sha256=runner_sha256,
        environment=environment,
        environment_digest=environment_digest,
        free_scratch_bytes=free_scratch,
        outer_seconds=outer_seconds,
        wave_seconds=wave_seconds,
        setup_seconds=setup_seconds,
        manifest_seconds=manifest_seconds,
        measured_peak_rss=measured_peak_rss,
        measured_staging_bytes=measured_staging_bytes,
        maximum_chunk_bytes=maximum_chunk_bytes,
        complete_manifest_bytes=manifest_bytes,
        all_rows_estimable=all_rows_estimable,
        error=error,
    )
    _write_new_json(report_path, report)
    return report


def _run_identity_for_simulation(
    *,
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment: Mapping[str, Any],
    environment_digest: str,
    benchmark_report: Mapping[str, Any],
    benchmark_sha256: str,
) -> dict[str, Any]:
    identity = _make_identity(
        source_hashes=source_hashes,
        runner_sha256=runner_sha256,
        environment_record=environment,
        environment_digest=environment_digest,
        benchmark_sha256=benchmark_sha256,
    )
    identity["resource_projection"] = dict(benchmark_report["projection"])
    return identity


def _write_run_manifest(
    identity: Mapping[str, Any],
    outer_manifest_sha256: str,
    outer_manifest_bytes: int,
    runtime_state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema": RUN_SCHEMA,
        "identity": dict(identity),
        "ledger_schema": LEDGER_SCHEMA,
        "outer_manifest_sha256": outer_manifest_sha256,
        "outer_manifest_bytes": outer_manifest_bytes,
        "runtime_state_sha256": _sha256_bytes(_canonical_json(runtime_state)),
        "benchmark_report_sha256": identity["benchmark_report_sha256"],
        "resource_projection": identity["resource_projection"],
        "authorization": {
            "expansion_authorized": True,
            "confirmatory_execution_authorized": False,
        },
        "confirmatory_execution_authorized": False,
    }


def _load_or_create_outer(
    run_dir: Path,
    *,
    outcomes: np.ndarray,
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment_digest: str,
    existing_manifest: Mapping[str, Any] | None,
    deadline: float | None = None,
) -> tuple[OuterEnsemble, str]:
    outer_path = run_dir / "outer_manifest.json"
    if outer_path.is_symlink():
        raise RunnerIntegrityError("outer manifest must not be a symlink")
    if outer_path.is_file():
        digest = _sha256_file(outer_path)
        if existing_manifest is None:
            outer = _estimate_outer_ensemble(outcomes, resource_only=False, deadline=deadline)
            payload = _outer_manifest_payload(
                outer,
                source_hashes=source_hashes,
                runner_sha256=runner_sha256,
                environment_digest=environment_digest,
                resource_only=False,
            )
            if _sha256_bytes(_canonical_json(payload) + b"\n") != digest:
                raise RunnerIntegrityError("orphan outer manifest differs from deterministic output")
            return outer, digest
        if existing_manifest.get("outer_manifest_sha256") != digest:
            raise RunnerIntegrityError("outer manifest hash differs from the frozen run identity")
        payload = json.loads(outer_path.read_text(encoding="utf-8"))
        if (
            payload.get("protocol_sha256") != PROTOCOL_SHA256
            or payload.get("source_hashes") != dict(source_hashes)
            or payload.get("runner_sha256") != runner_sha256
            or payload.get("environment_digest") != environment_digest
            or payload.get("resource_only") is not False
        ):
            raise RunnerIntegrityError("outer manifest source identity mismatch")
        return _outer_from_manifest(payload), digest

    outer = _estimate_outer_ensemble(outcomes, resource_only=False, deadline=deadline)
    payload = _outer_manifest_payload(
        outer,
        source_hashes=source_hashes,
        runner_sha256=runner_sha256,
        environment_digest=environment_digest,
        resource_only=False,
    )
    content = _canonical_json(payload) + b"\n"
    digest = _sha256_bytes(content)
    if existing_manifest is not None:
        if existing_manifest.get("outer_manifest_sha256") != digest:
            raise RunnerIntegrityError("recomputed outer manifest differs from the frozen run identity")
        _write_new_bytes(outer_path, content)
    return outer, digest


def _publish_outer_and_run_manifests(
    run_dir: Path,
    *,
    identity: Mapping[str, Any],
    outer: OuterEnsemble,
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment_digest: str,
    expected_outer_hash: str,
    runtime_state: Mapping[str, Any],
) -> dict[str, Any]:
    outer_payload = _outer_manifest_payload(
        outer,
        source_hashes=source_hashes,
        runner_sha256=runner_sha256,
        environment_digest=environment_digest,
        resource_only=False,
    )
    outer_bytes = _canonical_json(outer_payload) + b"\n"
    if _sha256_bytes(outer_bytes) != expected_outer_hash:
        raise RunnerIntegrityError("reconstructed outer manifest is not deterministic")
    outer_path = run_dir / "outer_manifest.json"
    if outer_path.exists():
        if _sha256_file(outer_path) != expected_outer_hash:
            raise RunnerIntegrityError("orphan outer manifest does not match deterministic output")
    else:
        _write_new_bytes(outer_path, outer_bytes)
    manifest = _write_run_manifest(identity, expected_outer_hash, len(outer_bytes), runtime_state)
    _write_new_json(run_dir / "manifest.json", manifest)
    return manifest




def _build_resume_specs(
    run_dir: Path,
    source_hashes: Mapping[str, str],
    runner_sha256: str,
    environment_digest: str,
) -> list[dict[str, Any]]:
    return _all_chunk_specs(
        source_hashes=source_hashes,
        runner_sha256=runner_sha256,
        environment_digest=environment_digest,
        staging_dir=run_dir / ".staging",
    )


def run_design_expansion(
    *,
    authorized_expansion: bool = False,
    benchmark_report_path: Path | None = None,
    output_dir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run only the frozen design simulation after both authorization and resource gates."""
    if not authorized_expansion:
        raise PermissionError("design-expansion simulation requires separate explicit authorization")
    benchmark_report_path = BENCHMARK_REPORT_PATH if benchmark_report_path is None else Path(benchmark_report_path)
    output_dir = RUN_DIR if output_dir is None else Path(output_dir)
    source_hashes, _reviews = _verify_sources()
    runner_sha256 = _sha256_file(Path(__file__).resolve())
    environment, environment_digest, _free_scratch = _validate_environment()
    benchmark_report, benchmark_sha256 = _validate_benchmark_report(
        benchmark_report_path,
        source_hashes=source_hashes,
        runner_sha256=runner_sha256,
        environment_digest=environment_digest,
    )
    identity = _run_identity_for_simulation(
        source_hashes=source_hashes,
        runner_sha256=runner_sha256,
        environment=environment,
        environment_digest=environment_digest,
        benchmark_report=benchmark_report,
        benchmark_sha256=benchmark_sha256,
    )
    if output_dir.is_symlink():
        raise RunnerIntegrityError("run output directory must not be a symlink")
    if output_dir.exists() and not resume:
        raise FileExistsError("run output directory exists; pass --resume only for the matching incomplete run")
    if not output_dir.exists() and resume:
        raise FileNotFoundError("cannot resume because the run output directory does not exist")

    existing_manifest: dict[str, Any] | None = None
    runtime_state: dict[str, Any] | None = None
    if output_dir.exists():
        summary_path = output_dir / "summary.json"
        if summary_path.is_symlink() or summary_path.exists():
            raise FileExistsError("run already has a terminal summary or symlink; refusing to rerun it")
        _prepare_run_directory(output_dir)
        runtime_path = output_dir / "runtime.json"
        if runtime_path.is_symlink():
            raise RunnerIntegrityError("run runtime state must not be a symlink")
        if runtime_path.exists():
            runtime_state = _load_or_create_runtime_state(output_dir, identity)
        manifest_path = output_dir / "manifest.json"
        if manifest_path.is_symlink():
            raise RunnerIntegrityError("run manifest must not be a symlink")
        if manifest_path.is_file():
            if runtime_state is None:
                raise RunnerIntegrityError("run manifest has no persisted runtime deadline")
            existing_manifest = _verify_run_manifest(manifest_path, identity, runtime_state)
        else:
            if (output_dir / "outer_manifest.json").exists() and runtime_state is None:
                raise RunnerIntegrityError("orphan outer manifest has no persisted runtime deadline")
            ledger_path = output_dir / "ledger.jsonl"
            if ledger_path.exists() or ledger_path.is_symlink():
                raise RunnerIntegrityError("run ledger exists without its run identity manifest")
            for name in (".staging", "chunks"):
                child = output_dir / name
                if child.is_symlink():
                    raise RunnerIntegrityError("run storage directories must not be symlinks")
                if child.exists() and any(child.iterdir()):
                    raise RunnerIntegrityError("unmanifested run contains uncommitted chunk files")
                child.mkdir(exist_ok=True)
    else:
        output_dir.mkdir(parents=False, exist_ok=False)
        (output_dir / ".staging").mkdir()
        (output_dir / "chunks").mkdir()

    if runtime_state is None:
        runtime_state = _load_or_create_runtime_state(output_dir, identity)
    remaining_seconds = runtime_state["deadline_at_epoch_seconds"] - time.time()
    deadline = time.monotonic() + max(0.0, remaining_seconds)
    if remaining_seconds <= 0:
        runtime_state = _mark_runtime_terminal(output_dir, runtime_state)
        timeout_error = TimeoutError("the fixed 24-hour protocol runtime limit was reached")
        expired_summary = _incomplete_run_summary(
            timeout_error,
            failure_stage="runtime_limit",
            source_hashes=source_hashes,
            runner_sha256=runner_sha256,
            environment_digest=environment_digest,
            benchmark_sha256=benchmark_sha256,
            runtime_state=runtime_state,
            outer_manifest_sha256=(
                _sha256_file(output_dir / "outer_manifest.json")
                if (output_dir / "outer_manifest.json").is_file()
                else None
            ),
            elapsed_seconds=max(0.0, time.time() - runtime_state["started_at_epoch_seconds"]),
        )
        existing_size = _run_directory_size_bytes(output_dir)
        if existing_size + len(_canonical_json(expired_summary)) + 1 > MAX_SCRATCH_AND_LEDGER_BYTES:
            raise ResourceLimitError("runtime-limit summary would exceed the 8 GiB protocol cap")
        _write_new_json(output_dir / "summary.json", expired_summary)
        return expired_summary

    sampler = ResourceSampler([], output_dir / ".staging")
    sampler.start()
    pool: WorkerPool | None = None
    outer_hash: str | None = None
    try:
        outcomes = _load_outcomes()
        try:
            outer, outer_hash = _load_or_create_outer(
                output_dir,
                outcomes=outcomes,
                source_hashes=source_hashes,
                runner_sha256=runner_sha256,
                environment_digest=environment_digest,
                existing_manifest=existing_manifest,
                deadline=deadline,
            )
        except NonEstimableError as exc:
            if sampler.measurement_error is not None:
                raise ResourceLimitError(
                    f"resource measurement failed: {sampler.measurement_error}",
                ) from exc
            if sampler.peak_rss_bytes > MAX_PEAK_RSS_BYTES:
                raise ResourceLimitError("outer stage exceeded the 6 GiB aggregate RSS limit") from exc
            failure_summary = _outer_failure_summary(
                exc,
                source_hashes=source_hashes,
                runner_sha256=runner_sha256,
                environment_digest=environment_digest,
                benchmark_sha256=benchmark_sha256,
                elapsed_seconds=max(0.0, time.time() - runtime_state["started_at_epoch_seconds"]),
            )
            failure_size = len(_canonical_json(failure_summary)) + 1
            existing_size = _run_directory_size_bytes(output_dir)
            if existing_size + failure_size > MAX_SCRATCH_AND_LEDGER_BYTES:
                raise ResourceLimitError("inconclusive summary would exceed the 8 GiB protocol cap") from exc
            _write_new_json(output_dir / "summary.json", failure_summary)
            return failure_summary
        if sampler.measurement_error is not None:
            raise ResourceLimitError(f"resource measurement failed: {sampler.measurement_error}")
        if sampler.peak_rss_bytes > MAX_PEAK_RSS_BYTES:
            raise ResourceLimitError("outer stage exceeded the 6 GiB aggregate RSS limit")
        if existing_manifest is None:
            _publish_outer_and_run_manifests(
                output_dir,
                identity=identity,
                outer=outer,
                source_hashes=source_hashes,
                runner_sha256=runner_sha256,
                environment_digest=environment_digest,
                expected_outer_hash=outer_hash,
                runtime_state=runtime_state,
            )
        elif existing_manifest.get("outer_manifest_sha256") != outer_hash:
            raise RunnerIntegrityError("resume outer manifest hash mismatch")

        chunk_store = ChunkStore(output_dir, identity)
        specs = _build_resume_specs(output_dir, source_hashes, runner_sha256, environment_digest)
        expected_key_ids = {_chunk_key_id(spec["chunk_key"]) for spec in specs}
        if not set(chunk_store.states).issubset(expected_key_ids):
            raise RunnerIntegrityError("resume ledger contains a chunk outside the frozen task family")
        missing = [spec for spec in specs if not chunk_store.is_committed(spec["chunk_key"])]
        pool = WorkerPool(_outer_worker_context(outcomes, outer))
        sampler.processes.extend(pool.processes)
        for wave_start in range(0, len(missing), WORKERS):
            if time.monotonic() >= deadline:
                raise TimeoutError("the fixed 24-hour protocol runtime limit was reached")
            wave_specs = missing[wave_start:wave_start + WORKERS]
            staged_results = pool.run_wave(wave_specs, deadline=deadline, sampler=sampler)
            for spec, result in zip(wave_specs, staged_results, strict=True):
                chunk_store.commit(
                    spec["chunk_key"],
                    result["staged_name"],
                    result["sha256"],
                )
            if chunk_store.run_size_bytes() + sampler.peak_staging_bytes > MAX_SCRATCH_AND_LEDGER_BYTES:
                raise ResourceLimitError("combined chunk ledger and transient scratch exceeded the 8 GiB protocol cap")
        if sampler.measurement_error is not None:
            raise ResourceLimitError(f"resource measurement failed: {sampler.measurement_error}")
        if sampler.peak_rss_bytes > MAX_PEAK_RSS_BYTES:
            raise ResourceLimitError("aggregate runner RSS exceeded the 6 GiB protocol cap")
        sampler.stop()
        pool.close()
        pool = None

        if len(chunk_store.committed_hashes()) != len(specs):
            raise RunnerIntegrityError("fixed design run ended without all 30,000 committed chunks")
        summary = _summarize_run(output_dir, specs)
        summary.update(
            {
                "protocol_sha256": PROTOCOL_SHA256,
                "source_hashes": source_hashes,
                "runner_sha256": runner_sha256,
                "environment_digest": environment_digest,
                "benchmark_report_sha256": benchmark_sha256,
                "outer_manifest_sha256": outer_hash,
                "runtime_state_sha256": _sha256_bytes(_canonical_json(runtime_state)),
                "elapsed_seconds": max(0.0, time.time() - runtime_state["started_at_epoch_seconds"]),
                "committed_chunk_count": len(specs),
                "confirmatory_execution_authorized": False,
            },
        )
        summary_bytes = len(_canonical_json(summary)) + 1
        if chunk_store.run_size_bytes() + summary_bytes > MAX_SCRATCH_AND_LEDGER_BYTES:
            raise ResourceLimitError("complete output ledger would exceed the 8 GiB protocol cap")
        if time.monotonic() >= deadline:
            raise TimeoutError("the fixed 24-hour protocol runtime limit was reached")
        _write_new_json(output_dir / "summary.json", summary)
        return summary
    except (TimeoutError, ResourceLimitError) as exc:
        runtime_state = _mark_runtime_terminal(output_dir, runtime_state)
        incomplete_summary = _incomplete_run_summary(
            exc,
            failure_stage="runtime_limit" if isinstance(exc, TimeoutError) else "resource_limit",
            source_hashes=source_hashes,
            runner_sha256=runner_sha256,
            environment_digest=environment_digest,
            benchmark_sha256=benchmark_sha256,
            runtime_state=runtime_state,
            outer_manifest_sha256=(
                outer_hash
                if outer_hash is not None
                else (
                    _sha256_file(output_dir / "outer_manifest.json")
                    if (output_dir / "outer_manifest.json").is_file()
                    else None
                )
            ),
            elapsed_seconds=max(0.0, time.time() - runtime_state["started_at_epoch_seconds"]),
        )
        existing_size = _run_directory_size_bytes(output_dir)
        if existing_size + len(_canonical_json(incomplete_summary)) + 1 <= MAX_SCRATCH_AND_LEDGER_BYTES:
            _write_new_json(output_dir / "summary.json", incomplete_summary)
        return incomplete_summary
    finally:
        sampler.stop()
        if pool is not None and not pool._closed:
            pool.terminate()


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    benchmark = subparsers.add_parser("benchmark", help="run the separately authorized resource-only benchmark")
    benchmark.add_argument("--authorized-expansion", action="store_true")
    benchmark.add_argument("--report", type=Path, default=BENCHMARK_REPORT_PATH)
    simulate = subparsers.add_parser("simulate", help="run the separately authorized frozen design expansion")
    simulate.add_argument("--authorized-expansion", action="store_true")
    simulate.add_argument("--benchmark-report", type=Path, default=BENCHMARK_REPORT_PATH)
    simulate.add_argument("--output-dir", type=Path, default=RUN_DIR)
    simulate.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "benchmark":
            report = run_resource_benchmark(
                authorized_expansion=args.authorized_expansion,
                report_path=args.report,
            )
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            summary = run_design_expansion(
                authorized_expansion=args.authorized_expansion,
                benchmark_report_path=args.benchmark_report,
                output_dir=args.output_dir,
                resume=args.resume,
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
    except Exception as exc:
        parser.exit(2, f"error: {type(exc).__name__}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
