#!/usr/bin/env python3
"""Authorization-gated inference repair for the saved P5-A-v2 pilot arrays.

This module never imports or invokes the frozen pilot runner. It reads the
original score batches only after a matching independent-review manifest and
explicit reanalysis authorization are present. It does not generate paths or
fit models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PILOT_RESULT_PATH = ROOT / "results/blocker_b/p5_a_v2_pilot_result.json"
PILOT_ARRAYS_PATH = ROOT / "results/blocker_b/p5_a_v2_pilot_arrays.npz"
V2_PROTOCOL_PATH = ROOT / "results/blocker_b/p5_a_v2_protocol.json"
V2_RELEASE_PATH = ROOT / "results/blocker_b/p5_a_v2_release.json"
FROZEN_P5A_RUNNER_PATH = ROOT / "tools/p5_a_pilot.py"
V2_PILOT_RUNNER_PATH = ROOT / "tools/p5_a_v2_pilot.py"
REPAIR_DOC_PATH = ROOT / "docs/p5_a_v2_inference_repair.md"
REPAIR_TEST_PATH = ROOT / "tests/test_p5_a_v2_inference_repair.py"
REVIEW_MANIFEST_PATH = ROOT / "results/blocker_b/p5_a_v2_inference_repair_review.json"
OUTPUT_RESULT_PATH = ROOT / "results/blocker_b/p5_a_v2_inference_repair_v1_result.json"
OUTPUT_ARRAYS_PATH = ROOT / "results/blocker_b/p5_a_v2_inference_repair_v1_arrays.npz"

RESULT_SCHEMA = "magi_p5a_v2_inference_repair_v1"
REVIEW_SCHEMA = "magi_p5a_v2_inference_repair_review_v1"
EXPECTED_HASHES = {
    "results/blocker_b/p5_a_v2_pilot_result.json": "6af2843380efd94dca0f2ecd5d9abe2b9e5a6bdab4f85534b536fc6b09fbd44b",
    "results/blocker_b/p5_a_v2_pilot_arrays.npz": "fbc40ee3edd0e0ce85b4b7d94821f6451afedad028ef2cf2ef1b2a5b99f57e7f",
    "results/blocker_b/p5_a_v2_protocol.json": "95e0928f9a8ce5d08c4d7d0618641e6bd216d21a993ad9a6284c3b426dd10535",
    "results/blocker_b/p5_a_v2_release.json": "19ad0419a788b9798f0b182c4dc1c86657fd4b7b68053f72da6fb580cf7a7551",
    "tools/p5_a_v2_pilot.py": "6c5f5d0514be3452bb0ac9254d73310313968058bcc9e266a765b905b28e03a0",
    "tools/p5_a_pilot.py": "084afdd94dc71b1ccba2e3360f72c77fcdd7f72d5eb694c4035e1e6c0d8c2e6c",
}

TRAINING_SIZES = (4, 16, 32)
R_GRID = (12, 16, 20, 24, 28, 32)
T_GRID = (32, 40, 48, 56, 64)
BATCHES = 8
BOOTSTRAP_REPLICATES = 5000
PLANNING_REPLICATES = 5000
CROSSED_BOOTSTRAP_SEED_BASE = 32_010_000
PLANNING_SIMULATION_SEED_BASE = 42_000_000
PLANNING_WEIGHT_SEED_BASE = 43_000_000
WILSON_LEVELS = (0.90, 0.95, 0.99)
PRIMARY_METRICS = (
    "delta_history_oracle/h1",
    "delta_history_n4sid_N32/h1",
    "gap_reduction_4_to_32_n4sid/h1",
)
PRECISION_METRICS = (
    "delta_history_n4sid_N32/h1",
    "gap_reduction_4_to_32_n4sid/h1",
)


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sym(matrix: np.ndarray) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.float64)
    return (value + value.T) * 0.5


def _sum_outer(values: np.ndarray) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float64).reshape(-1, values.shape[-1])
    return flat.T @ flat


def estimate_shared_batch_components(batch_outcomes: np.ndarray) -> dict[str, Any]:
    """Estimate covariance components for D_rtb = mu+a_r+p_t+i_rt+c_tb+e_rtb.

    Outcomes are vectors; every mean-square is a full covariance matrix, so
    cross-covariance between the two planning contrasts is retained.
    """
    values = np.asarray(batch_outcomes, dtype=np.float64)
    if values.ndim != 4 or not np.all(np.isfinite(values)):
        raise ValueError("batch outcomes must be finite with shape (bundles, paths, batches, outcomes)")
    bundles, paths, batches, dimensions = values.shape
    if min(bundles, paths, batches) < 2 or dimensions < 1:
        raise ValueError("at least two bundles, paths, and batches are required")

    grand = values.mean(axis=(0, 1, 2))
    row_mean = values.mean(axis=(1, 2))
    path_mean = values.mean(axis=(0, 2))
    row_path_mean = values.mean(axis=2)
    path_batch_mean = values.mean(axis=0)

    row_centered = row_mean - grand
    path_centered = path_mean - grand
    row_path_residual = (
        row_path_mean - row_mean[:, None, :] - path_mean[None, :, :] + grand
    )
    path_batch_effect = path_batch_mean - path_mean[:, None, :]
    residual = (
        values - grand
        - row_centered[:, None, None, :]
        - path_centered[None, :, None, :]
        - row_path_residual[:, :, None, :]
        - path_batch_effect[None, :, :, :]
    )

    ms_row = paths * batches * _sum_outer(row_centered) / (bundles - 1)
    ms_path = bundles * batches * _sum_outer(path_centered) / (paths - 1)
    ms_row_path = (
        batches * _sum_outer(row_path_residual)
        / ((bundles - 1) * (paths - 1))
    )
    ms_path_batch = (
        bundles * _sum_outer(path_batch_effect)
        / (paths * (batches - 1))
    )
    residual_df = paths * (bundles - 1) * (batches - 1)
    ms_residual = _sum_outer(residual) / residual_df

    raw = {
        "training_bundle": _sym((ms_row - ms_row_path) / (paths * batches)),
        "test_path": _sym(
            (ms_path - ms_row_path - ms_path_batch + ms_residual)
            / (bundles * batches)
        ),
        "bundle_by_path_interaction": _sym((ms_row_path - ms_residual) / batches),
        "shared_path_by_batch": _sym((ms_path_batch - ms_residual) / bundles),
        "bundle_specific_monte_carlo_residual": _sym(ms_residual),
    }
    mean_squares = {
        "bundle": _sym(ms_row),
        "path": _sym(ms_path),
        "bundle_by_path": _sym(ms_row_path),
        "path_by_batch": _sym(ms_path_batch),
        "bundle_by_path_by_batch_residual": _sym(ms_residual),
    }
    return {
        "model": "balanced multivariate method-of-moments for mu+a_r+p_t+i_rt+c_tb+e_rtb",
        "shape": {"bundles": bundles, "paths": paths, "batches": batches, "outcomes": dimensions},
        "residual_degrees_of_freedom": residual_df,
        "pilot_mean_vector": grand.tolist(),
        "mean_square_covariances": {key: value.tolist() for key, value in mean_squares.items()},
        "raw_component_covariances": {key: value.tolist() for key, value in raw.items()},
        "raw_component_eigenvalues": {
            key: np.linalg.eigvalsh(value).tolist() for key, value in raw.items()
        },
        "mean_covariance_formula": (
            "Sigma_a/R + Sigma_p/T + Sigma_i/(R*T) + Sigma_c/(T*B) + Sigma_e/(R*T*B)"
        ),
    }


def project_covariance(matrix: np.ndarray, method: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Return a PSD covariance and auditable diagnostics for one declared projection."""
    raw = _sym(matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(raw)
    if method == "nearest_psd_positive_part":
        projected = (eigenvectors * np.maximum(eigenvalues, 0.0)) @ eigenvectors.T
        shift = 0.0
    elif method == "minimum_diagonal_loading":
        shift = max(0.0, -float(eigenvalues[0]))
        projected = raw + shift * np.eye(raw.shape[0], dtype=np.float64)
    else:
        raise ValueError(f"unknown PSD projection method: {method}")
    projected = _sym(projected)
    final_eigenvalues = np.linalg.eigvalsh(projected)
    diagnostics = {
        "method": method,
        "raw_eigenvalues": eigenvalues.tolist(),
        "projected_eigenvalues": final_eigenvalues.tolist(),
        "minimum_diagonal_loading": shift,
        "frobenius_change": float(np.linalg.norm(projected - raw, ord="fro")),
        "relative_frobenius_change": float(
            np.linalg.norm(projected - raw, ord="fro") / max(np.linalg.norm(raw, ord="fro"), 1e-15)
        ),
    }
    return projected, diagnostics


def project_components(
    raw_components: Mapping[str, np.ndarray], method: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    projected: dict[str, np.ndarray] = {}
    diagnostics: dict[str, Any] = {}
    for name, matrix in raw_components.items():
        projected[name], diagnostics[name] = project_covariance(matrix, method)
    return projected, diagnostics


def mean_covariance(
    components: Mapping[str, np.ndarray], bundles: int, paths: int, batches: int,
) -> np.ndarray:
    if min(bundles, paths, batches) <= 0:
        raise ValueError("R, T, and B must be positive")
    return _sym(
        np.asarray(components["training_bundle"], dtype=np.float64) / bundles
        + np.asarray(components["test_path"], dtype=np.float64) / paths
        + np.asarray(components["bundle_by_path_interaction"], dtype=np.float64) / (bundles * paths)
        + np.asarray(components["shared_path_by_batch"], dtype=np.float64) / (paths * batches)
        + np.asarray(components["bundle_specific_monte_carlo_residual"], dtype=np.float64)
        / (bundles * paths * batches)
    )


def _covariance_factor(covariance: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(_sym(covariance))
    if values[0] < -1e-10:
        raise ValueError("simulation covariance is not PSD")
    return vectors * np.sqrt(np.maximum(values, 0.0))


def draw_random_effects(
    rng: np.random.Generator,
    bundles: int,
    paths: int,
    batches: int,
    components: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Draw independent factors with c_tb shared across bundle rows."""
    if min(bundles, paths, batches) <= 0:
        raise ValueError("R, T, and B must be positive")
    dimensions = np.asarray(components["training_bundle"]).shape[0]
    shapes = {
        "training_bundle": (bundles,),
        "test_path": (paths,),
        "bundle_by_path_interaction": (bundles, paths),
        "shared_path_by_batch": (paths, batches),
        "bundle_specific_monte_carlo_residual": (bundles, paths, batches),
    }
    draws: dict[str, np.ndarray] = {}
    for name, prefix in shapes.items():
        factor = _covariance_factor(np.asarray(components[name], dtype=np.float64))
        standard = rng.standard_normal((*prefix, dimensions))
        draws[name] = standard @ factor.T
    return draws


def assemble_random_effects(effects: Mapping[str, np.ndarray]) -> np.ndarray:
    return (
        effects["training_bundle"][:, None, None, :]
        + effects["test_path"][None, :, None, :]
        + effects["bundle_by_path_interaction"][:, :, None, :]
        + effects["shared_path_by_batch"][None, :, :, :]
        + effects["bundle_specific_monte_carlo_residual"]
    )


def draw_crossed_indices(
    rng: np.random.Generator, bundles: int, paths: int, batches: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw independent row/path clusters and one batch resample per path draw.

    The returned batch indices have shape (paths, batches), without a bundle
    axis. Broadcasting that table over bundles preserves shared random draws.
    """
    row_indices = rng.integers(bundles, size=bundles)
    path_indices = rng.integers(paths, size=paths)
    batch_indices = rng.integers(batches, size=(paths, batches))
    return row_indices, path_indices, batch_indices


def crossed_resample_mean(
    values: np.ndarray,
    row_indices: np.ndarray,
    path_indices: np.ndarray,
    batch_indices: np.ndarray,
) -> np.ndarray:
    """Apply one paired crossed bootstrap draw to (R,T,B[,D]) outcomes."""
    array = np.asarray(values, dtype=np.float64)
    scalar_outcome = array.ndim == 3
    if scalar_outcome:
        array = array[..., None]
    if array.ndim != 4:
        raise ValueError("values must have shape (bundles, paths, batches[, outcomes])")
    rows = np.asarray(row_indices, dtype=np.int64)
    paths = np.asarray(path_indices, dtype=np.int64)
    batches = np.asarray(batch_indices, dtype=np.int64)
    if batches.shape != (paths.size, array.shape[2]):
        raise ValueError("batch indices must have one shared row per sampled path draw")
    selected = array[rows[:, None], paths[None, :], :, :]
    shared_batch_indices = np.broadcast_to(batches[None, :, :], selected.shape[:3])
    chosen = np.take_along_axis(selected, shared_batch_indices[..., None], axis=2)
    mean = chosen.mean(axis=(0, 1, 2))
    return mean[0] if scalar_outcome else mean


def crossed_bootstrap_weight_table(
    bundles: int,
    paths: int,
    batches: int,
    replicates: int,
    seed_base: int,
) -> np.ndarray:
    """Build common-batch bootstrap weights, shape (replicates,R,T,B)."""
    if min(bundles, paths, batches, replicates) <= 0:
        raise ValueError("all bootstrap dimensions must be positive")
    total_count = bundles * paths * batches
    dtype = np.uint16 if total_count <= np.iinfo(np.uint16).max else np.uint32
    weights = np.zeros((replicates, bundles, paths, batches), dtype=dtype)
    for replicate in range(replicates):
        rng = np.random.default_rng(seed_base + replicate)
        rows, sampled_paths, sampled_batches = draw_crossed_indices(
            rng, bundles, paths, batches,
        )
        row_counts = np.bincount(rows, minlength=bundles).astype(dtype)
        for path_draw, path_id in enumerate(sampled_paths):
            batch_counts = np.bincount(
                sampled_batches[path_draw], minlength=batches,
            ).astype(dtype)
            weights[replicate, :, path_id, :] += row_counts[:, None] * batch_counts[None, :]
    if not np.all(weights.sum(axis=(1, 2, 3)) == total_count):
        raise RuntimeError("crossed bootstrap weights do not preserve the sample size")
    return weights



def v2_metric_name(name: str) -> str:
    return (
        name.replace("learned", "n4sid")
        .replace("remaining_history_gap_N", "remaining_history_gap_n4sid_N")
        .replace("gap_reduction_4_to_32/", "gap_reduction_4_to_32_n4sid/")
    )


def build_contrast_batches(score_batches: np.ndarray) -> dict[str, np.ndarray]:
    """Build all paired contrast cells from the saved v2 score array."""
    scores = np.asarray(score_batches, dtype=np.float64)
    if scores.ndim != 6 or scores.shape[0] != 8 or not np.all(np.isfinite(scores)):
        raise ValueError("energy scores must be finite with shape (8,R,T,origins,horizons,batches)")
    conditions, bundles, paths, origins, horizons, batches = scores.shape
    if conditions != 8 or horizons != 5 or batches != BATCHES:
        raise ValueError("saved pilot score dimensions do not match the v2 contract")
    metrics: dict[str, np.ndarray] = {}
    for horizon_index, horizon in enumerate((1, 2, 4, 8, 16)):
        oracle_delta = (
            scores[0, 0, :, :, horizon_index, :] - scores[1, 0, :, :, horizon_index, :]
        ).mean(axis=1)
        metrics[f"delta_history_oracle/h{horizon}"] = np.broadcast_to(
            oracle_delta[None, :, :], (bundles, paths, batches),
        ).copy()
        for size_index, size in enumerate(TRAINING_SIZES):
            current_index = 2 + size_index
            history_index = 5 + size_index
            learned_delta = (
                scores[current_index, :, :, :, horizon_index, :]
                - scores[history_index, :, :, :, horizon_index, :]
            ).mean(axis=2)
            remaining_gap = (
                scores[history_index, :, :, :, horizon_index, :]
                - scores[1, :, :, :, horizon_index, :]
            ).mean(axis=2)
            metrics[v2_metric_name(f"delta_history_learned_N{size}/h{horizon}")] = learned_delta
            metrics[v2_metric_name(f"remaining_history_gap_N{size}/h{horizon}")] = remaining_gap
        gap_reduction = (
            scores[5, :, :, :, horizon_index, :] - scores[7, :, :, :, horizon_index, :]
        ).mean(axis=2)
        metrics[v2_metric_name(f"gap_reduction_4_to_32/h{horizon}")] = gap_reduction
    return metrics


def crossed_bootstrap(
    metric_batches: Mapping[str, np.ndarray],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed_base: int = CROSSED_BOOTSTRAP_SEED_BASE,
) -> dict[str, np.ndarray]:
    if not metric_batches:
        raise ValueError("at least one metric is required")
    first = np.asarray(next(iter(metric_batches.values())), dtype=np.float64)
    if first.ndim != 3:
        raise ValueError("metric arrays must have shape (bundles, paths, batches)")
    bundles, paths, batches = first.shape
    weights = crossed_bootstrap_weight_table(
        bundles, paths, batches, replicates, seed_base,
    ).reshape(replicates, -1).astype(np.float64)
    denominator = float(bundles * paths * batches)
    draws: dict[str, np.ndarray] = {}
    for name, values in metric_batches.items():
        array = np.asarray(values, dtype=np.float64)
        if array.shape != first.shape or not np.all(np.isfinite(array)):
            raise ValueError(f"metric {name} has invalid shape or non-finite values")
        draws[name] = weights @ array.reshape(-1) / denominator
    return draws


def summarize_bootstrap(
    metric_batches: Mapping[str, np.ndarray],
    bootstrap_draws: Mapping[str, np.ndarray],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, values in metric_batches.items():
        point = float(np.asarray(values, dtype=np.float64).mean())
        lower, upper = np.quantile(bootstrap_draws[name], [0.025, 0.975])
        result[name] = {
            "mean": point,
            "two_sided_95_crossed_bootstrap_interval": [float(lower), float(upper)],
            "crossed_bootstrap_replicates": int(bootstrap_draws[name].size),
            "bootstrap_seed_formula": f"{CROSSED_BOOTSTRAP_SEED_BASE} + replicate_index",
            "batch_resampling": "one batch-index resample per sampled test-path draw, shared across bundles and all paired metrics",
        }
    return result


def wilson_interval(successes: int, trials: int, z: float) -> list[float]:
    if trials <= 0 or successes < 0 or successes > trials or z <= 0:
        raise ValueError("invalid Wilson interval inputs")
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2.0 * trials)) / denominator
    half = z * math.sqrt(
        proportion * (1.0 - proportion) / trials + z * z / (4.0 * trials * trials)
    ) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def _wilson_z(level: float) -> float:
    if not 0.0 < level < 1.0:
        raise ValueError("Wilson confidence level must be between zero and one")
    return NormalDist().inv_cdf(0.5 + level * 0.5)


def _selection_for_level(
    grid_results: list[dict[str, Any]], level: float,
) -> dict[str, Any]:
    key = f"{level:.2f}"
    candidates = []
    for item in grid_results:
        half_interval = item["half_width_0.25"]["wilson_intervals_by_confidence_level"][key]
        half_ok = half_interval[0] >= 0.90
        coverage_ok = all(
            intervals[key][0] <= 0.95 <= intervals[key][1]
            for intervals in item["null_coverage_wilson_intervals_by_level"].values()
        )
        if half_ok and coverage_ok:
            candidates.append(item)
    candidates.sort(key=lambda item: (item["R"] * item["T"], item["R"], item["T"]))
    selected = candidates[0] if candidates else None
    return {
        "wilson_confidence_level": level,
        "candidate_R_T": None if selected is None else {"R": selected["R"], "T": selected["T"]},
        "candidate_count": len(candidates),
        "selection_is_not_an_authorized_confirmatory_design": True,
    }




def _draw_weight_table_for_grid(
    bundles: int, paths: int, batches: int, replicates: int, grid_index: int,
) -> np.ndarray:
    # Grid-specific stream, common across PSD sensitivity variants.
    return crossed_bootstrap_weight_table(
        bundles, paths, batches, replicates,
        seed_base=PLANNING_WEIGHT_SEED_BASE + grid_index,
    )


def _grid_result(
    bundles: int,
    paths: int,
    delta_reference: float,
    half_widths: np.ndarray,
    null_coverage: np.ndarray,
) -> dict[str, Any]:
    simulations, dimensions = half_widths.shape
    if dimensions != 2 or null_coverage.shape != (simulations, 2):
        raise ValueError("precision simulations must contain both primary contrasts")
    z_by_level = {f"{level:.2f}": _wilson_z(level) for level in WILSON_LEVELS}
    sensitivity: dict[str, Any] = {}
    for fraction in (0.25, 0.5, 1.0):
        target = fraction * delta_reference
        attained = np.all(half_widths <= target, axis=1)
        successes = int(attained.sum())
        intervals = {
            level: wilson_interval(successes, simulations, z)
            for level, z in z_by_level.items()
        }
        sensitivity[f"{fraction:.2f}"] = {
            "half_width_target": target,
            "successes": successes,
            "trials": simulations,
            "attainment_rate": successes / simulations,
            "wilson_intervals_by_confidence_level": intervals,
        }
    coverage = {}
    for index, name in enumerate(PRECISION_METRICS):
        successes = int(null_coverage[:, index].sum())
        intervals = {
            level: wilson_interval(successes, simulations, z)
            for level, z in z_by_level.items()
        }
        coverage[name] = {
            "successes": successes,
            "trials": simulations,
            "null_interval_coverage": successes / simulations,
            "wilson_intervals_by_confidence_level": intervals,
            "distance_of_95_percent_from_nearest_interval_edge": min(
                abs(intervals["0.95"][0] - 0.95),
                abs(intervals["0.95"][1] - 0.95),
            ),
            "signed_distance_of_nearest_95_percent_interval_edge": min(
                intervals["0.95"][0] - 0.95,
                intervals["0.95"][1] - 0.95,
                key=abs,
            ),
        }
    item = {
        "R": bundles,
        "T": paths,
        "cost_R_times_T": bundles * paths,
        "half_width_0.25": sensitivity["0.25"],
        "half_width_sensitivity": sensitivity,
        "null_coverage_wilson_intervals_by_level": {
            name: value["wilson_intervals_by_confidence_level"] for name, value in coverage.items()
        },
        "null_coverage": coverage,
    }
    item["selected_by_legacy_95_percent_wilson_rule"] = (
        sensitivity["0.25"]["wilson_intervals_by_confidence_level"]["0.95"][0] >= 0.90
        and all(value["wilson_intervals_by_confidence_level"]["0.95"][0] <= 0.95
                <= value["wilson_intervals_by_confidence_level"]["0.95"][1]
                for value in coverage.values())
    )
    return item


def run_precision_projection(
    components: Mapping[str, np.ndarray],
    delta_reference: float,
    *,
    simulations: int = PLANNING_REPLICATES,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    r_grid: tuple[int, ...] = R_GRID,
    t_grid: tuple[int, ...] = T_GRID,
    seed_base: int = PLANNING_SIMULATION_SEED_BASE,
    temp_root: Path | None = None,
) -> dict[str, Any]:
    """Run one synthetic null precision grid under the explicit c_tb/e_rtb model."""
    if simulations <= 0 or bootstrap_replicates <= 0 or delta_reference <= 0:
        raise ValueError("simulation counts and precision reference must be positive")
    if not r_grid or not t_grid or min((*r_grid, *t_grid, BATCHES)) < 2:
        raise ValueError("precision grids require at least two bundles, paths, and batches")
    maximum_bundles, maximum_paths = max(r_grid), max(t_grid)
    dimensions = np.asarray(components["training_bundle"]).shape[0]
    shape = (simulations, maximum_bundles, maximum_paths, BATCHES, dimensions)
    directory = tempfile.TemporaryDirectory(prefix="p5a_v2_repair_", dir=temp_root)
    draws: np.memmap | None = None
    try:
        memmap_path = Path(directory.name) / "null_simulations.dat"
        draws = np.memmap(memmap_path, mode="w+", dtype=np.float64, shape=shape)
        for index in range(simulations):
            rng = np.random.default_rng(seed_base + index)
            effects = draw_random_effects(
                rng, maximum_bundles, maximum_paths, BATCHES, components,
            )
            draws[index] = assemble_random_effects(effects)
        draws.flush()

        grid_results: list[dict[str, Any]] = []
        grid_index = 0
        for bundles in r_grid:
            for paths in t_grid:
                weights = _draw_weight_table_for_grid(
                    bundles, paths, BATCHES, bootstrap_replicates, grid_index,
                )
                flat_weights = weights.reshape(bootstrap_replicates, -1)
                denominator = float(bundles * paths * BATCHES)
                half_widths = np.empty((simulations, dimensions), dtype=np.float64)
                null_coverage = np.empty((simulations, dimensions), dtype=np.bool_)
                for simulation_start in range(0, simulations, 8):
                    simulation_stop = min(simulation_start + 8, simulations)
                    outcomes = np.asarray(
                        draws[simulation_start:simulation_stop, :bundles, :paths],
                        dtype=np.float64,
                    )
                    simulation_count = simulation_stop - simulation_start
                    matrix = outcomes.transpose(1, 2, 3, 0, 4).reshape(
                        -1, simulation_count * dimensions,
                    )
                    bootstrap_means = np.empty(
                        (bootstrap_replicates, simulation_count, dimensions),
                        dtype=np.float64,
                    )
                    for start in range(0, bootstrap_replicates, 128):
                        stop = min(start + 128, bootstrap_replicates)
                        chunk = flat_weights[start:stop].astype(np.float64)
                        bootstrap_means[start:stop] = (
                            (chunk @ matrix).reshape(stop - start, simulation_count, dimensions)
                            / denominator
                        )
                    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975], axis=0)
                    half_widths[simulation_start:simulation_stop] = (upper - lower) * 0.5
                    null_coverage[simulation_start:simulation_stop] = (
                        (lower <= 0.0) & (upper >= 0.0)
                    )
                grid_item = _grid_result(
                    bundles, paths, delta_reference, half_widths, null_coverage,
                )
                grid_item["predicted_mean_covariance"] = mean_covariance(
                    components, bundles, paths, BATCHES,
                ).tolist()
                grid_results.append(grid_item)
                grid_index += 1
        selections = {
            f"{level:.2f}": _selection_for_level(grid_results, level)
            for level in WILSON_LEVELS
        }
        legacy = selections["0.95"]["candidate_R_T"]
        return {
            "status": "completed",
            "simulation_replicates": simulations,
            "bootstrap_replicates_per_interval": bootstrap_replicates,
            "seed_formula": f"{seed_base} + simulation_index; common standard-normal streams across projection variants",
            "weight_seed_formula": f"{PLANNING_WEIGHT_SEED_BASE} + grid_index + replicate_index; common weights across projection variants",
            "delta_reference": delta_reference,
            "variance_component_uncertainty": "projected pilot moment estimates are treated as fixed; estimation uncertainty is not propagated",
            "grid_results": grid_results,
            "selection_sensitivity_by_wilson_confidence_level": selections,
            "candidate_by_legacy_95_percent_rule": legacy,
            "candidate_is_not_an_authorized_confirmatory_design": True,
            "interpretation": (
                "Wilson containment of 0.95 is reproduced as the legacy rule; it is a compatibility check, "
                "not evidence that coverage is at least 0.95. The candidate is descriptive planning output only."
            ),
        }
    finally:
        try:
            if draws is not None:
                draws.flush()
                del draws
        finally:
            directory.cleanup()


def _collect_file_hashes() -> dict[str, str]:
    paths = (
        PILOT_RESULT_PATH, PILOT_ARRAYS_PATH, V2_PROTOCOL_PATH, V2_RELEASE_PATH,
        FROZEN_P5A_RUNNER_PATH, V2_PILOT_RUNNER_PATH,
        Path(__file__).resolve(), REPAIR_DOC_PATH, REPAIR_TEST_PATH,
    )
    return {str(path.relative_to(ROOT)): _sha256_file(path) for path in paths}


def _verify_pilot_pins() -> tuple[dict[str, Any], dict[str, str]]:
    hashes = _collect_file_hashes()
    for relative, expected in EXPECTED_HASHES.items():
        if hashes.get(relative) != expected:
            raise ValueError(f"frozen pilot artifact hash mismatch: {relative}")
    result = json.loads(PILOT_RESULT_PATH.read_text(encoding="utf-8"))
    if result.get("schema") != "magi_p5a_v2_n4sid_pilot_result_v1" or result.get("status") != "complete":
        raise ValueError("the original pilot result is not a complete v2 artifact")
    if result.get("authorization", {}).get("confirmatory_execution_authorized") is not False:
        raise ValueError("the original result does not preserve the confirmatory HOLD")
    if result.get("confirmatory", {}).get("status") != "not_run":
        raise ValueError("the original artifact reports confirmatory execution")
    if result.get("artifacts", {}).get("array_sidecar_sha256") != EXPECTED_HASHES[
        "results/blocker_b/p5_a_v2_pilot_arrays.npz"
    ]:
        raise ValueError("the original result does not pin the expected NPZ sidecar")
    fit_records = result.get("training_fits")
    if (
        not isinstance(fit_records, list)
        or len(fit_records) != 12
        or any(not isinstance(row, list) or len(row) != 3 for row in fit_records)
        or any(
            not isinstance(cell, dict) or cell.get("fit_succeeded") is not True
            for row in fit_records for cell in row
        )
        or result.get("fit_failure_count") != 0
    ):
        raise ValueError("the original artifact does not confirm 36 successful pilot fits")
    return result, hashes


def _verify_review_manifest() -> dict[str, Any]:
    if not REVIEW_MANIFEST_PATH.is_file():
        raise PermissionError("independent review manifest is required before real reanalysis")
    review = json.loads(REVIEW_MANIFEST_PATH.read_text(encoding="utf-8"))
    if review.get("schema") != REVIEW_SCHEMA or review.get("verdict") != "APPROVE":
        raise PermissionError("independent review has not approved this repair version")
    expected_paths = {
        "tools/p5_a_v2_inference_repair.py": Path(__file__).resolve(),
        "docs/p5_a_v2_inference_repair.md": REPAIR_DOC_PATH,
        "tests/test_p5_a_v2_inference_repair.py": REPAIR_TEST_PATH,
    }
    reviewed = review.get("reviewed_sha256", {})
    for relative, path in expected_paths.items():
        if reviewed.get(relative) != _sha256_file(path):
            raise PermissionError(f"review manifest does not cover the current file: {relative}")
    return review


def _old_interval(result: Mapping[str, Any], metric: str) -> list[float] | None:
    record = result.get("paired_contrast_summary", {}).get(metric)
    if record is None:
        return None
    interval = record.get("two_sided_95_crossed_bootstrap_interval")
    return None if interval is None else [float(interval[0]), float(interval[1])]


def _load_score_batches() -> np.ndarray:
    with np.load(PILOT_ARRAYS_PATH, allow_pickle=False) as archive:
        scores = np.asarray(archive["energy_score_batches"], dtype=np.float64)
    if scores.shape != (8, 12, 32, 32, 5, BATCHES) or not np.all(np.isfinite(scores)):
        raise ValueError("saved score batches do not match the complete 12×32 v2 pilot")
    return scores


def _build_repair_result(
    original: Mapping[str, Any],
    file_hashes: Mapping[str, str],
    review: Mapping[str, Any],
    summaries: Mapping[str, Any],
    variance: Mapping[str, Any],
    precision: Mapping[str, Any],
    bootstrap_draws: Mapping[str, np.ndarray],
    projected_arrays: Mapping[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    interval_comparison_all: dict[str, Any] = {}
    for metric, summary in summaries.items():
        old = _old_interval(original, metric)
        new = summary["two_sided_95_crossed_bootstrap_interval"]
        if old is not None:
            interval_comparison_all[metric] = {
                "original_interval_review_status": "failed_dependence_review_not_for_gating",
                "original_interval": old,
                "repaired_interval": new,
                "endpoint_difference_repaired_minus_original": [
                    new[0] - old[0], new[1] - old[1],
                ],
                "repaired_mean": summary["mean"],
            }
    primary_comparison = {
        metric: interval_comparison_all[metric] for metric in PRIMARY_METRICS
    }
    result = {
        "schema": RESULT_SCHEMA,
        "status": "complete_transparent_pilot_reanalysis",
        "analysis_type": "post hoc inference repair on frozen saved pilot arrays; not the original predeclared analysis",
        "execution_scope": {
            "generated_new_paths": False,
            "refit_n4sid": False,
            "confirmatory_fitting_run": False,
            "confirmatory_authorized": False,
            "original_result_or_arrays_overwritten": False,
        },
        "source_artifacts": {
            "pilot_result_path": str(PILOT_RESULT_PATH.relative_to(ROOT)),
            "pilot_result_sha256": file_hashes[str(PILOT_RESULT_PATH.relative_to(ROOT))],
            "pilot_arrays_path": str(PILOT_ARRAYS_PATH.relative_to(ROOT)),
            "pilot_arrays_sha256": file_hashes[str(PILOT_ARRAYS_PATH.relative_to(ROOT))],
            "frozen_protocol_sha256": file_hashes[str(V2_PROTOCOL_PATH.relative_to(ROOT))],
            "release_manifest_sha256": file_hashes[str(V2_RELEASE_PATH.relative_to(ROOT))],
        },
        "source_hashes": dict(file_hashes),
        "repair_implementation_sha256": file_hashes[str(Path(__file__).resolve().relative_to(ROOT))],
        "repair_document_sha256": file_hashes[str(REPAIR_DOC_PATH.relative_to(ROOT))],
        "repair_test_sha256": file_hashes[str(REPAIR_TEST_PATH.relative_to(ROOT))],
        "independent_review": {
            "manifest_path": str(REVIEW_MANIFEST_PATH.relative_to(ROOT)),
            "manifest_sha256": _sha256_file(REVIEW_MANIFEST_PATH),
            "verdict": review["verdict"],
        },
        "preserved_pilot_evidence": {
            "fit_succeeded": 36,
            "fit_total": 36,
            "point_estimates_recomputed_from_saved_score_batches": True,
            "historical_joint_pass_field_is_not_reused_as_a_stage_gate": True,
            "historical_recommended_R_T_is_not_accepted": True,
        },
        "oracle_path_bootstrap_gate": {
            "source": "original result's independent test-path bootstrap; not recomputed through bundle resampling",
            "result": original["oracle_gate"],
            "used_as_precision_reference": True,
        },
        "paired_contrast_summary": dict(summaries),
        "interval_comparison_all_metrics": interval_comparison_all,
        "primary_interval_comparison": primary_comparison,
        "corrected_primary_intervals_all_positive": all(
            summaries[name]["two_sided_95_crossed_bootstrap_interval"][0] > 0.0
            for name in PRIMARY_METRICS
        ),
        "corrected_primary_intervals_are_not_an_authorization_gate": True,
        "variance_components": variance,
        "precision_planning": precision,
        "selection_status": "candidate_for_independent_decision_only; no confirmatory sample size authorized",
        "original_pilot_result_sha256": file_hashes[str(PILOT_RESULT_PATH.relative_to(ROOT))],
    }
    arrays: dict[str, np.ndarray] = {
        f"repaired_bootstrap_{name.replace('/', '_')}": np.asarray(draws, dtype=np.float64)
        for name, draws in bootstrap_draws.items()
    }
    arrays.update(projected_arrays)
    return result, arrays


def _write_new_artifact_pair(
    result: Mapping[str, Any], arrays: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    if OUTPUT_RESULT_PATH.exists() or OUTPUT_ARRAYS_PATH.exists():
        raise FileExistsError("repair outputs already exist; refusing to overwrite")
    OUTPUT_RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_result: Path | None = None
    temp_arrays: Path | None = None
    payload = dict(result)
    try:
        with tempfile.NamedTemporaryFile("wb", dir=OUTPUT_RESULT_PATH.parent, delete=False) as stream:
            temp_arrays = Path(stream.name)
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        arrays_sha256 = _sha256_file(temp_arrays)
        payload["artifacts"] = {
            "array_sidecar": str(OUTPUT_ARRAYS_PATH.relative_to(ROOT)),
            "array_sidecar_sha256": arrays_sha256,
            "result_json": str(OUTPUT_RESULT_PATH.relative_to(ROOT)),
        }
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=OUTPUT_RESULT_PATH.parent,
                                         delete=False) as stream:
            temp_result = Path(stream.name)
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        arrays_published = False
        result_published = False
        try:
            os.link(temp_arrays, OUTPUT_ARRAYS_PATH)
            arrays_published = True
            os.link(temp_result, OUTPUT_RESULT_PATH)
            result_published = True
        except Exception:
            if arrays_published and not result_published:
                OUTPUT_ARRAYS_PATH.unlink(missing_ok=True)
            raise
    finally:
        if temp_result is not None:
            temp_result.unlink(missing_ok=True)
        if temp_arrays is not None:
            temp_arrays.unlink(missing_ok=True)
    return payload


def run_reanalysis(*, authorized_reanalysis: bool = False) -> dict[str, Any]:
    """Run only after separate authorization and a matching review manifest."""
    if not authorized_reanalysis:
        raise PermissionError("real pilot reanalysis requires separate explicit authorization")
    if OUTPUT_RESULT_PATH.exists() or OUTPUT_ARRAYS_PATH.exists():
        raise FileExistsError("repair outputs already exist; refusing to recompute")
    review = _verify_review_manifest()
    original, file_hashes = _verify_pilot_pins()
    scores = _load_score_batches()
    metric_batches = build_contrast_batches(scores)
    bootstrap_draws = crossed_bootstrap(metric_batches)
    summaries = summarize_bootstrap(metric_batches, bootstrap_draws)
    for name, summary in summaries.items():
        old = original.get("paired_contrast_summary", {}).get(name)
        if old is not None and not np.isclose(summary["mean"], old["mean"], rtol=0.0, atol=1e-12):
            raise ValueError(f"point estimate changed when rebuilding metric {name}")

    precision_outcomes = np.stack(
        [metric_batches[name] for name in PRECISION_METRICS], axis=-1,
    )
    raw_variance = estimate_shared_batch_components(precision_outcomes)
    raw_matrices = {
        name: np.asarray(matrix, dtype=np.float64)
        for name, matrix in raw_variance["raw_component_covariances"].items()
    }
    projection_results = {}
    output_arrays: dict[str, np.ndarray] = {}
    delta_reference = float(original["oracle_gate"]["lower_95_percentile_bound"])
    for method in ("nearest_psd_positive_part", "minimum_diagonal_loading"):
        projected, diagnostics = project_components(raw_matrices, method)
        plan = run_precision_projection(projected, delta_reference)
        projection_results[method] = {
            "projected_component_covariances": {key: value.tolist() for key, value in projected.items()},
            "projection_diagnostics": diagnostics,
            "precision_plan": plan,
        }
        for key, value in raw_matrices.items():
            output_arrays[f"raw_component_{key}"] = value
        for key, value in projected.items():
            output_arrays[f"projected_{method}_{key}"] = value
    selection_sensitivity = {
        method: details["precision_plan"]["selection_sensitivity_by_wilson_confidence_level"]
        for method, details in projection_results.items()
    }
    precision = {
        "status": "completed",
        "confirmatory_fits_run": False,
        "variance_component_estimation": raw_variance,
        "projection_sensitivity": projection_results,
        "grid_selection_sensitivity": selection_sensitivity,
        "legacy_rule_interpretation": (
            "95% Wilson containment of nominal coverage is reproduced, not treated as proof of at-least-95% coverage; "
            "90% and 99% levels are reported only as Monte Carlo-boundary sensitivities."
        ),
    }
    result, arrays = _build_repair_result(
        original, file_hashes, review, summaries, raw_variance, precision,
        bootstrap_draws, output_arrays,
    )
    result = _write_new_artifact_pair(result, arrays)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--authorized-reanalysis", action="store_true",
        help="acknowledge separate authorization for saved-array inference repair only",
    )
    args = parser.parse_args()
    result = run_reanalysis(authorized_reanalysis=args.authorized_reanalysis)
    print(json.dumps({
        "status": result["status"],
        "result_path": str(OUTPUT_RESULT_PATH.relative_to(ROOT)),
        "result_sha256": _sha256_file(OUTPUT_RESULT_PATH),
        "arrays_path": str(OUTPUT_ARRAYS_PATH.relative_to(ROOT)),
        "arrays_sha256": result["artifacts"]["array_sidecar_sha256"],
        "confirmatory_fitting_run": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
