"""B1 synthetic verifier, metadata preflight, training preparation, and guarded runner."""
from __future__ import annotations

import os

# Must be set before NumPy/SciPy import: this workflow is intentionally single-process/BLAS-1.
for _thread_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_env] = "1"

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import scipy
from scipy.special import logsumexp, ndtr

from data import (
    EXPERIMENT_DIR, PreflightError, canonical_sha256, inspect_all_records,
    load_real_arrays, read_model_protocol, sha256_file, strict_json_loads,
)
from kernel_core import (
    ConditionalGMM, ConditionalMixture, GaussianRidge, NumericalFailure,
    PCAChart, WeightedScaler, _normalize_log_weights, fit_conditional_gmm,
)
from pipeline import (
    FIT_HEAD_IDS, H, TWO_H, _energy_distance_report, _select_temperature,
    driver_features, forecast_composed_from_record, origins_for_cycle_range,
    replay_fold, run_record, sample_composed_one, state_transition,
    synthetic_pipeline_profile,
)

ROOT = EXPERIMENT_DIR
SYNTHETIC_RECEIPT_SCHEMA = "toyoshima_b1_synthetic_verification_v1"
PREFLIGHT_SCHEMA = "toyoshima_b1_metadata_preflight_bundle_v1"
READINESS_SCHEMA = "toyoshima_b1_training_readiness_v1"
TRAINING_SCHEMA = "toyoshima_b1_training_run_v1"
REPLAY_SCHEMA = "toyoshima_b1_replay_cli_v1"
BLAS_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


class RunnerError(RuntimeError):
    """A CLI guard or artifact contract failed."""


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _atomic_create(path: Path, write_payload: Any) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            write_payload(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    except FileExistsError as error:
        raise RunnerError(f"create-only output already exists: {path}") from error
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _atomic_json(path: Path, value: Any) -> None:
    payload = _json_bytes(value)
    _atomic_create(path, lambda handle: handle.write(payload))


def _atomic_npz(path: Path, arrays: Mapping[str, Any]) -> None:
    if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
        raise RunnerError("object arrays are forbidden in replay artifacts")
    _atomic_create(path, lambda handle: np.savez_compressed(handle, **arrays))


def _new_directory(path: Path) -> Path:
    target = path.resolve()
    try:
        target.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise RunnerError(f"create-only output directory already exists: {target}") from error
    return target


def _read_json(path: Path) -> Any:
    try:
        return strict_json_loads(path.read_bytes())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise RunnerError(f"cannot read strict JSON from {path}: {error}") from error


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _runtime_identity() -> dict[str, Any]:
    return {
        "python": platform.python_version(), "python_implementation": platform.python_implementation(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "blas_thread_environment": {key: os.environ.get(key) for key in BLAS_ENV},
        "process_count": 1,
    }


def _implementation_hashes() -> dict[str, str]:
    return {name: sha256_file(ROOT / name) for name in ("kernel_core.py", "data.py", "pipeline.py", "runner.py")}


def _validate_synthetic_receipt(payload: Mapping[str, Any]) -> None:
    required = {
        "k1_var2_density_and_sampling", "k2_fitted_gating_and_analytic_conditioning",
        "rare_component_log_density_and_prefix_posterior", "temperature_scaled_prefix_posterior",
        "direct_target_permutation_oracle", "future_mutation_actual_record_adapter",
        "synthetic_nested_selection_refit_scoring_and_replay_cli",
        "support_driver_weights_transition_and_failures",
    }
    if payload.get("schema") != SYNTHETIC_RECEIPT_SCHEMA or payload.get("status") != "passed":
        raise RunnerError("synthetic verification receipt is not a passed B1 receipt")
    if payload.get("real_neural_payload_decoded") is not False or payload.get("real_fit_started") is not False:
        raise RunnerError("synthetic verification receipt crosses the real-data/training boundary")
    results = payload.get("proofs")
    if not isinstance(results, dict) or set(results) != required or any(item.get("status") != "passed" for item in results.values()):
        raise RunnerError("synthetic verification receipt is missing required observed proofs")
    identity = payload.get("tested_implementation_identity")
    if not isinstance(identity, Mapping):
        raise RunnerError("synthetic verification receipt lacks the implementation identity that produced its proof")
    _protocol, current_protocol_sha, _raw = read_model_protocol()
    if identity.get("implementation_code_sha256") != _implementation_hashes():
        raise RunnerError("synthetic proof was produced by different implementation sources; rerun verify-synthetic")
    if identity.get("model_protocol_sha256") != current_protocol_sha or payload.get("model_protocol_sha256") != current_protocol_sha:
        raise RunnerError("synthetic proof was produced against a different normative protocol; rerun verify-synthetic")
    if identity.get("runtime") != _runtime_identity() or payload.get("runtime") != _runtime_identity():
        raise RunnerError("synthetic proof runtime differs from the current runtime; rerun verify-synthetic")


def _normal_json_equal(first: Any, second: Any, path: str = "$") -> bool:
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        return set(first) == set(second) and all(_normal_json_equal(first[key], second[key], f"{path}.{key}") for key in first)
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(_normal_json_equal(left, right, f"{path}[{index}]") for index, (left, right) in enumerate(zip(first, second)))
    if isinstance(first, (int, float)) and not isinstance(first, bool) and isinstance(second, (int, float)) and not isinstance(second, bool):
        return math.isclose(float(first), float(second), rel_tol=1e-12, abs_tol=1e-12)
    return first == second


def _independent_gaussian_logpdf(value: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> float:
    delta = np.asarray(value, dtype=np.float64) - np.asarray(mean, dtype=np.float64)
    lower = np.linalg.cholesky(np.asarray(covariance, dtype=np.float64))
    whitened = np.linalg.solve(lower, delta)
    logdet = 2.0 * float(np.sum(np.log(np.diag(lower))))
    return -0.5 * (delta.size * math.log(2.0 * math.pi) + logdet + float(whitened @ whitened))


def _joint_gaussian_model(input_mean: np.ndarray, output_mean: np.ndarray, input_covariance: np.ndarray, cross_output_input: np.ndarray, output_covariance: np.ndarray) -> ConditionalGMM:
    input_mean = np.asarray(input_mean, dtype=np.float64)
    output_mean = np.asarray(output_mean, dtype=np.float64)
    joint_covariance = np.block([
        [input_covariance, cross_output_input.T],
        [cross_output_input, output_covariance],
    ])[None, :, :]
    scaler = WeightedScaler(np.zeros(input_mean.size), np.ones(input_mean.size), "variance")
    return ConditionalGMM(
        scaler, np.asarray([1.0]), np.concatenate((input_mean, output_mean))[None, :],
        joint_covariance, output_mean.size, 1, 0.25, None, (), 0.0,
    )


def _fixture_var2(protocol: Mapping[str, Any]) -> dict[str, Any]:
    fixture = protocol["future_implementation_verification"]["known_K1_VAR2_Gaussian6D_fixture"]
    recurrence = fixture["recurrence"]
    a = np.asarray(recurrence["A"], dtype=np.float64)
    b = np.asarray(recurrence["B"], dtype=np.float64)
    c1 = np.asarray(recurrence["c1"], dtype=np.float64)
    c2 = np.asarray(recurrence["c2"], dtype=np.float64)
    q = np.asarray(recurrence["Q"], dtype=np.float64)
    lq = np.asarray(recurrence["Q_lower_cholesky"], dtype=np.float64)
    if not np.allclose(lq @ lq.T, q, rtol=0.0, atol=1e-15):
        raise RunnerError("normative K=1 VAR2 lower-Cholesky witness does not reconstruct Q")
    x0 = np.asarray(fixture["query_input"]["x0"], dtype=np.float64)
    xminus = np.asarray(fixture["query_input"]["xminus"], dtype=np.float64)
    x2 = np.asarray(fixture["query_target"]["x2"], dtype=np.float64)
    x1 = np.asarray(fixture["query_target"]["x1"], dtype=np.float64)
    first_map = np.column_stack((a, b))
    second_map = np.column_stack((a, b))
    first_model = _joint_gaussian_model(np.zeros(6), c1, np.eye(6), first_map, q + first_map @ first_map.T)
    second_model = _joint_gaussian_model(np.zeros(6), c2, np.eye(6), second_map, q + second_map @ second_map.T)
    first_input = np.concatenate((x0, xminus))[None, :]
    second_input = np.concatenate((x1, x0))[None, :]
    first_mean = a @ x0 + b @ xminus + c1
    second_mean = a @ first_mean + b @ x0 + c2
    target_mean = np.concatenate((second_mean, first_mean))
    target_covariance = np.block([
        [q + a @ q @ a.T, a @ q],
        [q @ a.T, q],
    ])
    target = np.concatenate((x2, x1))
    factorized = float(first_model.logpdf(first_input, x1[None, :])[0] + second_model.logpdf(second_input, x2[None, :])[0])
    full_joint = _independent_gaussian_logpdf(target, target_mean, target_covariance)
    density_error = abs(factorized - full_joint)
    density_tolerance = float(fixture["independent_density_comparison"]["maximum_absolute_log_density_difference"])
    if density_error > density_tolerance:
        raise RunnerError(f"K=1 VAR2 factor density differs from independent full-joint oracle by {density_error}")
    if not np.allclose(target_mean, np.asarray(fixture["analytic_parameters"]["target_mean"]), rtol=0.0, atol=1e-12):
        raise RunnerError("K=1 VAR2 analytic mean does not match the normative fixture")

    sample_spec = fixture["sampling_moment_check"]
    sample_count = int(sample_spec["sample_count_per_sampler"])
    factorized_samples = np.empty((sample_count, 6), dtype=np.float64)
    first_distribution = first_model.conditional(first_input)
    factor_rng = np.random.Generator(np.random.PCG64(int(sample_spec["factorized_sampler"]["seed"])))
    for index in range(sample_count):
        factorized_samples[index] = sample_composed_one(
            first_model, first_input, second_model, x0, np.empty(0, dtype=np.float64), False,
            factor_rng, 1.0, 1.0, first_distribution,
        )
    full_rng = np.random.Generator(np.random.PCG64(int(sample_spec["full_joint_sampler"]["seed"])))
    full_lower = np.linalg.cholesky(target_covariance)
    full_samples = np.empty((sample_count, 6), dtype=np.float64)
    for index in range(sample_count):
        full_samples[index] = target_mean + full_lower @ full_rng.standard_normal(6)
    max_mean_error = max(
        float(np.max(np.abs(np.mean(factorized_samples, axis=0) - target_mean))),
        float(np.max(np.abs(np.mean(full_samples, axis=0) - target_mean))),
    )
    factor_covariance = np.cov(factorized_samples, rowvar=False, ddof=0)
    full_covariance = np.cov(full_samples, rowvar=False, ddof=0)
    max_covariance_error = max(
        float(np.max(np.abs(factor_covariance - target_covariance))),
        float(np.max(np.abs(full_covariance - target_covariance))),
    )
    mean_tolerance = float(sample_spec["maximum_absolute_mean_error_vs_analytic"])
    covariance_tolerance = float(sample_spec["maximum_absolute_covariance_element_error_vs_analytic"])
    if max_mean_error > mean_tolerance or max_covariance_error > covariance_tolerance:
        raise RunnerError(f"K=1 VAR2 sampler moments exceeded normative tolerances: mean={max_mean_error}, covariance={max_covariance_error}")
    return {
        "sample_count_per_sampler": sample_count, "factorized_seed": int(sample_spec["factorized_sampler"]["seed"]),
        "full_joint_seed": int(sample_spec["full_joint_sampler"]["seed"]),
        "factorized_native_log_density": factorized, "independent_full_joint_log_density": full_joint,
        "absolute_log_density_error": density_error, "maximum_mean_error": max_mean_error,
        "maximum_covariance_element_error": max_covariance_error,
    }


def _fit_k2_synthetic() -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(314159))
    count = 720
    branch = rng.integers(0, 2, size=count)
    input_rows = np.where(branch == 0, -2.6, 2.6) + rng.normal(0.0, 0.32, size=count)
    output_rows = np.where(branch == 0, -1.7, 1.7) + 0.25 * (input_rows - np.where(branch == 0, -2.6, 2.6)) + rng.normal(0.0, 0.30, size=count)
    model = fit_conditional_gmm(input_rows[:, None], output_rows[:, None], np.ones(count), components=2, eta=0.05)
    queries = np.asarray([[-2.6], [2.6], [0.0]], dtype=np.float64)
    conditional = model.conditional(queries)
    if conditional.weights.shape != (3, 2) or not np.isfinite(conditional.log_weights).all():
        raise RunnerError("fitted K=2 model did not produce finite normalized gate log-weights")
    if np.max(conditional.weights[0]) < 0.75 or np.max(conditional.weights[1]) < 0.75 or np.argmax(conditional.weights[0]) == np.argmax(conditional.weights[1]):
        raise RunnerError("fitted K=2 gate did not respond to the separated input branches")
    if abs(float(conditional.mean[2, 0])) > 0.4:
        raise RunnerError("fitted K=2 gate does not interpolate toward the separated branch midpoint")
    left_density = float(model.logpdf(queries[0:1], np.asarray([[-1.7]]))[0])
    right_density = float(model.logpdf(queries[1:2], np.asarray([[1.7]]))[0])
    middle_density = float(model.logpdf(queries[2:3], np.asarray([[0.0]]))[0])
    if min(left_density, right_density) < middle_density + 0.5:
        raise RunnerError("fitted K=2 branch modes do not dominate the between-branch density")
    heldout_inputs = np.asarray([[-2.1], [0.7], [2.3]])
    heldout_outputs = np.asarray([[-1.4], [0.1], [1.6]])
    heldout_logpdf = model.logpdf(heldout_inputs, heldout_outputs)
    if not np.isfinite(heldout_logpdf).all():
        raise RunnerError("fitted K=2 held-out conditional log density is not finite")
    if any(np.min(np.linalg.eigvalsh(covariance)) <= 0.0 for covariance in model.joint_covariances):
        raise RunnerError("fitted K=2 joint covariance is not positive definite")

    # Independent scalar Gaussian-conditioning oracle from the fitted joint parameters.
    x_query = np.asarray([[-2.6], [2.6], [0.0]])
    standardized = model.input_scaler.transform(x_query)
    independent_input_logs = np.empty((3, 2))
    independent_means = np.empty((3, 2, 1))
    independent_variances = np.empty((2,))
    for component in range(2):
        mean = model.joint_means[component]
        covariance = model.joint_covariances[component]
        variance_x = float(covariance[0, 0])
        beta = float(covariance[1, 0] / variance_x)
        conditional_variance = float(covariance[1, 1] - covariance[1, 0] * beta)
        independent_variances[component] = conditional_variance
        independent_means[:, component, 0] = mean[1] + (standardized[:, 0] - mean[0]) * beta
        independent_input_logs[:, component] = (
            math.log(float(model.mixture_weights[component]))
            - 0.5 * (math.log(2.0 * math.pi * variance_x) + (standardized[:, 0] - mean[0]) ** 2 / variance_x)
        )
    independent_log_weights = independent_input_logs - logsumexp(independent_input_logs, axis=1)[:, None]
    if not np.allclose(conditional.log_weights, independent_log_weights, rtol=1e-12, atol=1e-12):
        raise RunnerError("fitted K=2 input gate differs from independent Gaussian conditioning")
    if not np.allclose(conditional.means, independent_means, rtol=1e-12, atol=1e-12):
        raise RunnerError("fitted K=2 conditional means differ from independent Gaussian conditioning")
    if not np.allclose(conditional.covariances[:, 0, 0], independent_variances, rtol=1e-12, atol=1e-12):
        raise RunnerError("fitted K=2 conditional covariance differs from independent Gaussian conditioning")
    standardized_heldout = model.input_scaler.transform(heldout_inputs)
    independent_heldout = np.empty(heldout_inputs.shape[0])
    for row in range(heldout_inputs.shape[0]):
        input_logs = np.empty(2)
        joint_logs = np.empty(2)
        for component in range(2):
            mean = model.joint_means[component]
            covariance = model.joint_covariances[component]
            variance_x = float(covariance[0, 0])
            beta = float(covariance[1, 0] / variance_x)
            conditional_mean = float(mean[1] + (standardized_heldout[row, 0] - mean[0]) * beta)
            conditional_variance = float(covariance[1, 1] - covariance[1, 0] * beta)
            input_logs[component] = (
                math.log(float(model.mixture_weights[component]))
                + _independent_gaussian_logpdf(standardized_heldout[row], mean[:1], covariance[:1, :1])
            )
            joint_logs[component] = input_logs[component] + _independent_gaussian_logpdf(
                heldout_outputs[row], np.asarray([conditional_mean]), np.asarray([[conditional_variance]])
            )
        independent_heldout[row] = float(logsumexp(joint_logs) - logsumexp(input_logs))
    if not np.allclose(heldout_logpdf, independent_heldout, rtol=1e-12, atol=1e-12):
        raise RunnerError("fitted K=2 held-out conditional density differs from independent analytic conditioning")
    sample_law = model.conditional(np.asarray([[-2.6]]))
    mixture_mean = sample_law.mean[0]
    mixture_covariance = np.zeros((1, 1), dtype=np.float64)
    for component in range(2):
        delta = sample_law.means[0, component] - mixture_mean
        mixture_covariance += sample_law.weights[0, component] * (sample_law.covariances[component] + np.outer(delta, delta))
    sample_rng = np.random.Generator(np.random.PCG64(271828))
    samples = np.stack([sample_law.sample_one(0, sample_rng) for _ in range(8192)])
    if float(np.max(np.abs(np.mean(samples, axis=0) - mixture_mean))) > 0.10 or float(np.max(np.abs(np.cov(samples, rowvar=False, ddof=0) - mixture_covariance))) > 0.18:
        raise RunnerError("fitted K=2 sampler moments differ from its untruncated Gaussian-mixture law")
    restored = ConditionalGMM.from_json_dict(model.to_json_dict())
    if not np.allclose(restored.logpdf(queries, np.asarray([[-1.7], [1.7], [0.0]])), model.logpdf(queries, np.asarray([[-1.7], [1.7], [0.0]])), rtol=0.0, atol=0.0):
        raise RunnerError("fitted K=2 parameter serialization does not reproduce held-out density")
    return {
        "components": 2, "actual_fit_calls": 1, "selected_seed": model.chosen_seed,
        "valid_start_count": sum(item.get("status") in ("converged", "finite_at_iteration_cap") for item in model.start_diagnostics),
        "left_gate": conditional.weights[0].tolist(), "right_gate": conditional.weights[1].tolist(),
        "branch_log_densities": [left_density, right_density], "midpoint_log_density": middle_density,
        "heldout_logpdf": heldout_logpdf.tolist(), "minimum_joint_covariance_eigenvalue": min(float(np.min(np.linalg.eigvalsh(covariance))) for covariance in model.joint_covariances),
        "sample_mean": np.mean(samples, axis=0).tolist(), "analytic_conditional_mean": mixture_mean.tolist(),
        "sample_covariance": np.cov(samples, rowvar=False, ddof=0).tolist(),
        "analytic_conditional_covariance": mixture_covariance.tolist(),
        "serialization_replay_max_abs_logpdf_error": float(
            np.max(np.abs(restored.logpdf(queries, np.asarray([[-1.7], [1.7], [0.0]])) - model.logpdf(queries, np.asarray([[-1.7], [1.7], [0.0]]))))
        ),
    }


def _rare_component_regression() -> dict[str, Any]:
    scaler = WeightedScaler(np.zeros(1), np.ones(1), "variance")
    means = np.asarray([[0.0, 0.0, 0.0], [45.0, 1000.0, 1000.0]])
    covariances = np.stack((np.eye(3), np.eye(3)))
    rare_model = ConditionalGMM(scaler, np.asarray([0.5, 0.5]), means, covariances, 2, 2, 0.05, 0, (), 0.0)
    law = rare_model.conditional(np.asarray([[0.0]]))
    if not np.isfinite(law.log_weights).all() or float(law.log_weights[0, 1]) >= -745.0 or float(law.weights[0, 1]) != 0.0:
        raise RunnerError("rare-component regression fixture did not exercise representational underflow")
    target = np.asarray([[1000.0, 1000.0]])
    component_logs = np.asarray([
        law.log_weights[0, component] + _independent_gaussian_logpdf(target[0], law.means[0, component], law.covariances[component])
        for component in range(2)
    ])
    expected = float(logsumexp(component_logs))
    actual = float(law.logpdf(target)[0])
    if not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-9):
        raise RunnerError("rare conditional component density lost its log-domain prior weight")
    pit = law.rosenblatt(target)[0]
    if abs(float(pit[1]) - 0.5) > 1e-12:
        raise RunnerError("Rosenblatt target-prefix posterior failed to recover the rare component")

    # Reproduce the independently reported equal-prior, equal-input-marginal consumer failure.
    equal_means = np.zeros((2, 4), dtype=np.float64)
    equal_covariances = np.stack((np.eye(4), np.eye(4)))
    equal_model = ConditionalGMM(scaler, np.asarray([0.5, 0.5]), equal_means, equal_covariances, 3, 2, 0.05, 0, (), 0.0)
    equal_law = equal_model.conditional(np.asarray([[math.sqrt(2000.0)]]))
    equal_target = np.full((1, 3), 1000.0)
    equal_logpdf = float(equal_law.logpdf(equal_target)[0])
    equal_pit = equal_law.rosenblatt(equal_target)[0]
    if float(np.sum(equal_law.weights[0])) != 1.0 or np.any(equal_pit > 1.0) or not np.array_equal(equal_pit, np.ones(3)):
        raise RunnerError("K=2 rare-input posterior produced a non-normalized consumer probability")
    if not math.isfinite(equal_logpdf) or not np.allclose(equal_law.log_weights[0], np.log([0.5, 0.5]), rtol=0.0, atol=1e-12):
        raise RunnerError("K=2 equal-marginal rare-input consumer log-weight normalization is invalid")
    try:
        _normalize_log_weights(np.asarray([[np.nan, 0.0]]), "synthetic invalid probability")
    except NumericalFailure as error:
        if error.status != "invalid_probability":
            raise
    else:
        raise RunnerError("invalid component log probabilities did not fail explicitly")
    return {
        "rare_component_log_weight": float(law.log_weights[0, 1]), "linear_rare_weight": float(law.weights[0, 1]),
        "posterior_flip_logpdf": actual, "posterior_flip_independent_logpdf": expected, "posterior_flip_pit": pit.tolist(),
        "equal_marginal_log_weights": equal_law.log_weights[0].tolist(),
        "equal_marginal_linear_weights": equal_law.weights[0].tolist(),
        "equal_marginal_pit": equal_pit.tolist(), "equal_marginal_logpdf": equal_logpdf,
    }


def _temperature_prefix_regression() -> dict[str, Any]:
    weights = np.asarray([[0.5, 0.5]])
    log_weights = np.log(weights)
    means = np.asarray([[[0.0, 0.0], [3.0, 3.0]]])
    covariances = np.stack((np.eye(2), np.eye(2)))
    target = np.asarray([[0.0, 0.0]])
    outputs: dict[str, list[float]] = {}
    for temperature in (1.0, 10.0):
        chol = tuple(np.linalg.cholesky(temperature * covariance) for covariance in covariances)
        law = ConditionalMixture(weights, log_weights, means, covariances, temperature, chol)
        outputs[str(temperature)] = law.rosenblatt(target)[0].tolist()
    if abs(outputs["1.0"][1] - outputs["10.0"][1]) < 0.05:
        raise RunnerError("PIT target-prefix posterior did not respond to temperature-scaled covariance")
    return {"temperature_1_pit": outputs["1.0"], "temperature_10_pit": outputs["10.0"], "second_coordinate_absolute_difference": abs(outputs["1.0"][1] - outputs["10.0"][1])}


def _permuted_gaussian_pit_regression() -> dict[str, Any]:
    order = np.asarray([3, 4, 5, 0, 1, 2], dtype=np.int64)
    mean = np.asarray([0.4, -1.0, 0.7, 2.0, -0.3, 1.1])
    lower = np.asarray([
        [1.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.25, 0.90, 0.00, 0.00, 0.00, 0.00],
        [-0.10, 0.30, 0.80, 0.00, 0.00, 0.00],
        [0.45, -0.15, 0.20, 1.10, 0.00, 0.00],
        [-0.20, 0.35, 0.10, 0.40, 0.95, 0.00],
        [0.12, -0.05, 0.28, -0.30, 0.22, 0.85],
    ])
    covariance = lower @ lower.T
    target = np.asarray([[-0.8, 0.2, 1.3, 2.5, -0.9, 0.0]])
    scaler = WeightedScaler(np.zeros(1), np.ones(1), "variance")
    model = GaussianRidge(scaler, mean, np.zeros((1, 6)), covariance, 1.0, np.zeros(6), covariance)
    actual = model.rosenblatt(np.zeros((1, 1)), target, 1.0, order)[0]
    ordered_mean = mean[order]
    ordered_covariance = covariance[np.ix_(order, order)]
    ordered_target = target[0, order]
    independent = np.empty(6)
    for coordinate in range(6):
        if coordinate == 0:
            conditional_mean = ordered_mean[coordinate]
            conditional_variance = ordered_covariance[coordinate, coordinate]
        else:
            prefix = ordered_covariance[:coordinate, :coordinate]
            cross = ordered_covariance[coordinate, :coordinate]
            conditional_mean = ordered_mean[coordinate] + float(cross @ np.linalg.solve(prefix, ordered_target[:coordinate] - ordered_mean[:coordinate]))
            conditional_variance = float(ordered_covariance[coordinate, coordinate] - cross @ np.linalg.solve(prefix, cross))
        independent[coordinate] = float(ndtr((ordered_target[coordinate] - conditional_mean) / math.sqrt(conditional_variance)))
    if not np.allclose(actual, independent, rtol=0.0, atol=1e-12):
        raise RunnerError("permuted 6D Gaussian PIT differs from independent mean/cross-covariance oracle")
    return {"coordinate_order": order.tolist(), "target": target[0].tolist(), "pit": actual.tolist(), "independent_pit": independent.tolist(), "maximum_absolute_difference": float(np.max(np.abs(actual - independent)))}


def _record_adapter_future_mutation(protocol: Mapping[str, Any]) -> dict[str, Any]:
    mutation_spec = protocol["future_implementation_verification"]["known_K1_VAR2_Gaussian6D_fixture"]["future_true_x1_mutation_check"]
    identity = np.eye(46)
    identity[0, 43] = 0.35
    identity[43, 0] = 0.35
    identity[3, 43] = 0.20
    identity[43, 3] = 0.20
    model = ConditionalGMM(
        WeightedScaler(np.zeros(43), np.ones(43), "variance"), np.asarray([1.0]),
        np.zeros((1, 46)), identity[None, :, :], 3, 1, 0.25, None, (), 0.0,
    )
    rng = np.random.Generator(np.random.PCG64(424242))
    y = rng.normal(size=(240, 6))
    driver = np.sin(np.arange(240, dtype=np.float64) / 17.0) + np.arange(240, dtype=np.float64) / 1000.0
    chart = PCAChart(np.zeros(6), np.ones(6), np.eye(6)[:, :3], np.ones(3), 6)
    record = {"analysis_phase_first_frame_rounded": 0.0, "analysis_phase_half_period_frames_rounded": 70.0}
    origin = 90
    seed = int(mutation_spec["seed"])
    draw_count = int(mutation_spec["draw_count"])

    def forecasts(signal: np.ndarray) -> np.ndarray:
        generator = np.random.Generator(np.random.PCG64(seed))
        return np.stack([
            forecast_composed_from_record(
                signal, driver, origin, record, chart, model, model,
                generator, 1.0, 1.0, False,
            )
            for _ in range(draw_count)
        ])

    original = forecasts(y)
    mutated_future = y.copy()
    mutated_future[origin + 1:origin + TWO_H + 1] += np.linspace(10.0, 30.0, TWO_H)[:, None]
    future_result = forecasts(mutated_future)
    if not np.array_equal(original, future_result):
        raise RunnerError("actual record forecast adapter depends on future neural rows")
    changed_initial = y.copy()
    changed_initial[origin, 0] += 4.0
    initial_result = forecasts(changed_initial)
    if np.array_equal(original, initial_result):
        raise RunnerError("record forecast adapter mutation test lacks an observed-initial-state positive control")
    return {
        "adapter": "forecast_composed_from_record -> sample_composed_one",
        "seed": seed, "draw_count": draw_count, "future_rows_mutated": TWO_H,
        "same_seed_future_mutation_exactly_equal": True,
        "initial_observation_positive_control_changed": True,
        "original_first_draw": original[0].tolist(), "positive_control_first_draw": initial_result[0].tolist(),
    }


def _temperature_selection_tie_and_boundary() -> dict[str, Any]:
    scaler = WeightedScaler(np.zeros(1), np.ones(1), "variance")
    model = GaussianRidge(scaler, np.zeros(1), np.zeros((1, 1)), np.ones((1, 1)), 1.0, np.zeros(1), np.ones((1, 1)))
    input_row = np.zeros((1, 1))
    cycle_ids = np.asarray([0], dtype=np.int64)
    tie_squared_residual = math.log(4.0) / 1.5
    tie_target = np.asarray([[math.sqrt(tie_squared_residual)]])
    for _ in range(32):
        tie_losses = [-float(model.logpdf(input_row, tie_target, temperature)[0]) for temperature in (0.5, 2.0)]
        if tie_losses[0] == tie_losses[1]:
            break
        tie_squared_residual = math.nextafter(tie_squared_residual, math.inf)
        tie_target = np.asarray([[math.sqrt(tie_squared_residual)]])
    else:
        raise RunnerError("could not construct an exact floating-point equal-loss temperature fixture")
    tie_temperature, tie_receipt = _select_temperature(model, input_row, tie_target, cycle_ids, (0, 1), (0.5, 2.0))
    if tie_temperature != 0.5 or tie_receipt["candidates"][0]["calibration_cycle_equal_mean_nll"] != tie_receipt["candidates"][1]["calibration_cycle_equal_mean_nll"]:
        raise RunnerError("equal-loss temperature candidates did not apply the frozen center-distance/lower-temperature tie-break")
    boundary_temperature, boundary_receipt = _select_temperature(
        model, input_row, np.zeros((1, 1)), cycle_ids, (0, 1), (0.1, 1.0, 10.0),
    )
    if boundary_temperature != 0.1 or boundary_receipt["temperature_at_grid_boundary"] is not True:
        raise RunnerError("temperature-grid boundary selection status is incorrect")
    return {
        "equal_loss_temperature": tie_temperature,
        "tie_candidate_losses": [item["calibration_cycle_equal_mean_nll"] for item in tie_receipt["candidates"]],
        "boundary_temperature": boundary_temperature,
        "boundary_status": boundary_receipt["temperature_at_grid_boundary"],
    }


def _check_support_features_and_failures(protocol: Mapping[str, Any]) -> dict[str, Any]:
    edges = np.asarray([0, 150, 300, 450, 600, 750], dtype=np.int64)
    fit = origins_for_cycle_range(edges, (0, 2))
    if fit.size == 0 or int(fit[0]) != H or np.any(fit + TWO_H >= int(edges[2])):
        raise RunnerError("common-support origin boundary is not half-open with strict t+58<b")
    if origins_for_cycle_range(edges, (4, 5)).size != 92:
        raise RunnerError("synthetic one-cycle test support does not match its strict horizon boundary")
    driver = np.arange(800, dtype=np.float64)
    rows = np.asarray([33, 200], dtype=np.int64)
    first = driver_features(driver, rows, H, 10.0, 100.0)
    direct = driver_features(driver, rows, TWO_H, 10.0, 100.0)
    if first.shape != (2, 37) or direct.shape != (2, 66) or not np.array_equal(first[0, :H], driver[33:33 + H]):
        raise RunnerError("driver path encoder dimensions or unaltered frame path are incorrect")
    expected_phase = 2.0 * math.pi * ((33.0 - 10.0) / 200.0)
    if not math.isclose(float(first[0, H]), math.sin(expected_phase), rel_tol=0.0, abs_tol=1e-14):
        raise RunnerError("driver path encoder origin phase is incorrect")
    cycle_ids = np.asarray([0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    weights = pipeline_cycle_weights(cycle_ids, (0, 2))
    if not math.isclose(float(np.sum(weights[cycle_ids == 0])), 0.5, abs_tol=1e-14) or not math.isclose(float(np.sum(weights[cycle_ids == 1])), 0.5, abs_tol=1e-14):
        raise RunnerError("cycle-balanced fit weights do not assign equal mass per cycle")
    old_state = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    new = np.asarray([7.0, 8.0, 9.0])
    transitioned = state_transition(old_state, new)
    new[0] = -100.0
    if not np.array_equal(transitioned, np.asarray([7.0, 8.0, 9.0, 1.0, 2.0, 3.0])):
        raise RunnerError("state transition does not perform an exact independent Dirac lag copy")
    try:
        short_support = origins_for_cycle_range(np.asarray([0, 58], dtype=np.int64), (0, 1))
    except NumericalFailure as error:
        if error.status != "unsupported_no_origins":
            raise
    else:
        if short_support.size != 0:
            raise RunnerError("58-frame legal cycle unexpectedly contains a common 2h origin")
    try:
        origins_for_cycle_range(edges, (5, 5))
    except NumericalFailure as error:
        if error.status != "support_failure":
            raise
    else:
        raise RunnerError("an invalid empty cycle interval did not produce support_failure")
    no_draw_ids = np.asarray([4, 4], dtype=np.int64)
    good_es = {"es": "ok", "es_failure": None}
    model_statuses = {
        "state_composed_2h": {"es": "model_failure", "es_failure": {"status": "missing_head"}},
        "state_direct_2h": good_es,
    }
    model_ed = _energy_distance_report(None, None, model_statuses, no_draw_ids, (4, 5))
    sampling_statuses = {
        "state_composed_2h": {"es": "sampling_failure", "es_failure": {"error_type": "NumericalFailure"}},
        "state_direct_2h": good_es,
    }
    sampling_ed = _energy_distance_report(None, None, sampling_statuses, no_draw_ids, (4, 5))
    numerical_ed = _energy_distance_report(
        None, {"status": "numerical_failure", "error_type": "FloatingPointError"},
        {"state_composed_2h": good_es, "state_direct_2h": good_es}, no_draw_ids, (4, 5),
    )
    unsupported_ed = _energy_distance_report(None, None, sampling_statuses, np.empty(0, dtype=np.int64), (4, 5))
    if model_ed["cycle_metrics"]["4"]["status"] != "model_failure" or model_ed["cycle_metrics"]["4"]["support"] != 2:
        raise RunnerError("ED dependency failure was misreported as empty support")
    if sampling_ed["cycle_metrics"]["4"]["status"] != "sampling_failure" or "error_type" not in sampling_ed["cycle_metrics"]["4"]["reason"]["state_composed_2h"]["reason"]:
        raise RunnerError("ED sampler failure status or reason was not preserved")
    if numerical_ed["cycle_metrics"]["4"]["status"] != "numerical_failure" or unsupported_ed["status"] != "unsupported_no_origins":
        raise RunnerError("ED numerical failure and genuinely unsupported cycle were conflated")
    return {
        "first_driver_shape": list(first.shape), "direct_driver_shape": list(direct.shape),
        "fit_origin_count": int(fit.size), "one_cycle_test_origin_count": 92,
        "cycle_equal_mass": [0.5, 0.5], "transition": transitioned.tolist(),
        "empty_support_status": "unsupported_no_origins", "invalid_empty_range_status": "support_failure",
        "ed_failure_statuses": {
            "dependency": model_ed["status"], "sampling": sampling_ed["status"],
            "numerical": numerical_ed["status"], "unsupported": unsupported_ed["status"],
        },
        "temperature_selection": _temperature_selection_tie_and_boundary(),
    }


def pipeline_cycle_weights(cycle_ids: Any, cycle_range: Any) -> np.ndarray:
    from pipeline import cycle_balanced_weights
    return cycle_balanced_weights(cycle_ids, cycle_range)


def _synthetic_protocol() -> dict[str, Any]:
    edges = [0, 150, 300, 450, 600, 750]
    record = {
        "frames": 750, "channels": 6, "cycle_edges_frame": edges,
        "analysis_phase_first_frame_rounded": 0.0,
        "analysis_phase_half_period_frames_rounded": 75.0,
    }
    fold = {
        "fold": 1,
        "inner": {"fit_cycles": [0, 2], "calibration_cycles": [2, 3], "validation_cycles": [3, 4]},
        "final": {"fit_cycles": [0, 3], "calibration_cycles": [3, 4], "test_cycles": [4, 5]},
    }
    return {"records": {"6": record}, "common_support_and_splits": {"outer_folds": [fold]}}


def _verify_synthetic_pipeline_and_cli() -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(777))
    protocol = _synthetic_protocol()
    y = rng.normal(size=(750, 6))
    u_nom = np.sin(np.arange(750, dtype=np.float64) / 19.0) + 0.1 * np.cos(np.arange(750, dtype=np.float64) / 7.0)
    profile = synthetic_pipeline_profile()
    summary, folds, parameters, artifacts = run_record(y, u_nom, protocol, "6", profile)
    if summary["status"] != "ok" or folds[1]["status"] != "ok":
        raise RunnerError(f"synthetic nested pipeline did not complete: {summary['status']}")
    if set(parameters[1]["fit_heads"]) != set(FIT_HEAD_IDS) or parameters[1]["status"] != "ok":
        raise RunnerError("synthetic pipeline did not persist all seven final fitted-model statuses")
    if parameters[1]["sampling_profile"]["synthetic_only"] is not True or parameters[1]["sampling_profile"]["samples_per_batch"] == 128:
        raise RunnerError("synthetic pipeline profile was not explicitly identified as reduced fixture-only")
    expected_test = parameters[1]["test_score_summary"]
    if not expected_test["native_nll"] or not expected_test["held_out_rosenblatt_pit"] or not expected_test["cycle_metrics"] or not expected_test["paired_risk_differences"]:
        raise RunnerError("synthetic pipeline omitted one of the required held-out reports")
    cycle_ids = artifacts[1]["origin_cycle_ids"]
    cycle_range = parameters[1]["final_test_cycles"]
    native_cycle_checks: dict[str, Any] = {}
    for head in ("state_h", "clock_h"):
        array_key = f"native_nll__{head}"
        if array_key not in artifacts[1]:
            raise RunnerError(f"synthetic test omitted native {head} NLL values")
        native_cycle_checks[head] = {}
        for cycle in range(int(cycle_range[0]), int(cycle_range[1])):
            selected = cycle_ids == cycle
            support = int(np.count_nonzero(selected))
            row = expected_test["native_one_h_cycle_nll"][head][str(cycle)]
            if int(row["support"]) != support:
                raise RunnerError(f"native {head} NLL cycle support does not match saved per-origin values")
            if support:
                mean_nll = float(np.mean(artifacts[1][array_key][selected]))
                if row["status"] != "ok" or not math.isclose(float(row["mean_nll"]), mean_nll, rel_tol=1e-12, abs_tol=1e-12):
                    raise RunnerError(f"native {head} per-cycle NLL does not match its per-origin artifact")
            elif row["status"] != "unsupported_no_origins" or row["mean_nll"] is not None:
                raise RunnerError(f"native {head} empty cycle has an invalid NLL status")
            native_cycle_checks[head][str(cycle)] = {"support": support, "mean_nll": row["mean_nll"]}
    primary_pair_checks: dict[str, Any] = {}
    for metric, prefix in (("NLL", "nll"), ("ES", "es")):
        first, second = "state_composed_2h", "state_direct_2h"
        first_key, second_key = f"{prefix}__{first}", f"{prefix}__{second}"
        if first_key not in artifacts[1] or second_key not in artifacts[1]:
            raise RunnerError(f"synthetic primary {metric} comparison lacks per-origin artifacts")
        pair_id = f"{first}-minus-{second}:{metric}"
        pair = expected_test["paired_risk_differences"][pair_id]
        primary_pair_checks[metric] = {}
        for cycle in range(int(cycle_range[0]), int(cycle_range[1])):
            selected = cycle_ids == cycle
            support = int(np.count_nonzero(selected))
            row = pair["cycles"][str(cycle)]
            if int(row["support"]) != support:
                raise RunnerError(f"primary {metric} paired support differs from actual test-cycle origins")
            if support:
                first_mean = float(np.mean(artifacts[1][first_key][selected]))
                second_mean = float(np.mean(artifacts[1][second_key][selected]))
                delta = first_mean - second_mean
                first_cycle = expected_test["cycle_metrics"][first][str(cycle)]
                second_cycle = expected_test["cycle_metrics"][second][str(cycle)]
                if int(first_cycle["origin_count"]) != support or int(second_cycle["origin_count"]) != support:
                    raise RunnerError(f"primary {metric} source cycle support differs from per-origin arrays")
                if row["status"] != "ok" or not math.isclose(float(row["value"]), delta, rel_tol=1e-12, abs_tol=1e-12):
                    raise RunnerError(f"primary {metric} paired delta differs from independent per-origin mean difference")
                primary_pair_checks[metric][str(cycle)] = {"support": support, "delta": delta}
            elif row["status"] != "comparison_not_estimable" or row["value"] is not None:
                raise RunnerError(f"primary {metric} empty cycle was reported as estimable")
    if "es_batches__state_direct_2h" not in artifacts[1] or "ed_batches__state_composed_2h__state_direct_2h" not in artifacts[1]:
        raise RunnerError("synthetic pipeline omitted Monte Carlo energy score or paired energy distance artifacts")
    with tempfile.TemporaryDirectory(prefix="toyoshima-b1-synthetic-replay-") as temporary_name:
        temp_root = Path(temporary_name)
        parameter_path = temp_root / "outer_1_parameters.json"
        array_path = temp_root / "outer_1_test_artifacts.npz"
        summary_path = temp_root / "outer_1_summary.json"
        replay_directory = temp_root / "replay"
        _atomic_json(parameter_path, parameters[1])
        _atomic_npz(array_path, artifacts[1])
        _atomic_json(summary_path, folds[1])
        completed = subprocess.run(
            [sys.executable, str(ROOT / "runner.py"), "replay", "--parameters", str(parameter_path),
             "--arrays", str(array_path), "--expected-summary", str(summary_path),
             "--output-dir", str(replay_directory)],
            cwd=ROOT, check=False, capture_output=True, text=True, env=os.environ.copy(),
        )
        if completed.returncode != 0:
            raise RunnerError(f"actual replay CLI failed ({completed.returncode}): {completed.stderr.strip() or completed.stdout.strip()}")
        replay_receipt = _read_json(replay_directory / "replay_result.json")
        if replay_receipt.get("stored_test_score_summary_match") is not True or replay_receipt.get("stored_fold_summary_match") is not True:
            raise RunnerError("actual replay CLI did not match its saved score and fold reports")
    return {
        "status": "passed", "fold_status": folds[1]["status"], "fit_heads": len(parameters[1]["fit_heads"]),
        "synthetic_profile": parameters[1]["sampling_profile"],
        "test_origin_count": int(artifacts[1]["origins"].size),
        "forecast_laws_with_energy_score": sorted(key[len("es__"):] for key in artifacts[1] if key.startswith("es__")),
        "PIT_laws": sorted(expected_test["held_out_rosenblatt_pit"]),
        "paired_risk_pairs": len(expected_test["paired_risk_differences"]),
        "native_one_h_cycle_nll": native_cycle_checks,
        "primary_pair_array_checks": primary_pair_checks,
        "replay_cli_exit": completed.returncode,
        "replay_cli_command": [".venv/bin/python", "experiments/toyoshima_state_kernel_b1_round/runner.py", "replay", "--parameters", "<synthetic-parameters>", "--arrays", "<synthetic-npz>", "--expected-summary", "<synthetic-summary>", "--output-dir", "<synthetic-replay-dir>"],
    }


def _verify_synthetic() -> dict[str, Any]:
    protocol, protocol_sha, _ = read_model_protocol()
    if len(protocol_sha) != 64:
        raise RunnerError("model protocol SHA-256 is invalid")
    var2 = _fixture_var2(protocol)
    k2 = _fit_k2_synthetic()
    rare = _rare_component_regression()
    temperature = _temperature_prefix_regression()
    pit = _permuted_gaussian_pit_regression()
    future = _record_adapter_future_mutation(protocol)
    support = _check_support_features_and_failures(protocol)
    pipeline_result = _verify_synthetic_pipeline_and_cli()
    proofs = {
        "k1_var2_density_and_sampling": {"status": "passed", **var2},
        "k2_fitted_gating_and_analytic_conditioning": {"status": "passed", **k2},
        "rare_component_log_density_and_prefix_posterior": {"status": "passed", **rare},
        "temperature_scaled_prefix_posterior": {"status": "passed", **temperature},
        "direct_target_permutation_oracle": {"status": "passed", **pit},
        "future_mutation_actual_record_adapter": {"status": "passed", **future},
        "synthetic_nested_selection_refit_scoring_and_replay_cli": {"status": "passed", **pipeline_result},
        "support_driver_weights_transition_and_failures": {"status": "passed", **support},
    }
    return {
        "schema": SYNTHETIC_RECEIPT_SCHEMA, "status": "passed", "scope": "synthetic_only_no_real_numeric_decode",
        "model_protocol_sha256": protocol_sha, "runtime": _runtime_identity(),
        "real_neural_payload_decoded": False, "real_fit_started": False,
        "normative_production_grid_exercised": False,
        "notes": "The full-grid K=1 VAR2 fixture is unchanged and normative; nested pipeline uses only its explicitly marked reduced synthetic fixture profile.",
        "proofs": proofs,
    }


def _cmd_verify_synthetic(args: argparse.Namespace) -> int:
    target = Path(args.receipt).absolute()
    if target.exists() or target.is_symlink():
        raise RunnerError(f"create-only verification receipt already exists: {target}")
    _protocol, protocol_sha, _raw = read_model_protocol()
    identity_before = {
        "implementation_code_sha256": _implementation_hashes(),
        "model_protocol_sha256": protocol_sha,
        "runtime": _runtime_identity(),
    }
    receipt = _verify_synthetic()
    _protocol_after, protocol_sha_after, _raw_after = read_model_protocol()
    identity_after = {
        "implementation_code_sha256": _implementation_hashes(),
        "model_protocol_sha256": protocol_sha_after,
        "runtime": _runtime_identity(),
    }
    if identity_before != identity_after or receipt.get("model_protocol_sha256") != protocol_sha:
        raise RunnerError("implementation, protocol, or runtime changed during synthetic verification; no passed receipt was written")
    receipt["tested_implementation_identity"] = identity_before
    _validate_synthetic_receipt(receipt)
    _atomic_json(target, receipt)
    print(json.dumps({"status": receipt["status"], "receipt": str(target), "receipt_sha256": sha256_file(target), "proofs": sorted(receipt["proofs"])}, ensure_ascii=False))
    return 0


def _preflight_source_bundle(record_preflights: Mapping[str, Any]) -> str:
    return canonical_sha256({record_id: record_preflights[record_id]["source_bundle_sha256"] for record_id in ("6", "4")})


def _cmd_preflight(args: argparse.Namespace) -> int:
    target = Path(args.receipt).absolute()
    if target.exists() or target.is_symlink():
        raise RunnerError(f"create-only metadata preflight receipt already exists: {target}")
    synthetic_path = Path(args.synthetic_receipt).resolve()
    synthetic_receipt = _read_json(synthetic_path)
    _validate_synthetic_receipt(synthetic_receipt)
    synthetic_sha = sha256_file(synthetic_path)
    protocol, protocol_sha, _ = read_model_protocol()
    records = inspect_all_records(protocol, protocol_sha)
    identity = synthetic_receipt["tested_implementation_identity"]
    _protocol_after, protocol_sha_after, _raw_after = read_model_protocol()
    if protocol_sha_after != identity["model_protocol_sha256"] or _implementation_hashes() != identity["implementation_code_sha256"] or _runtime_identity() != identity["runtime"]:
        raise RunnerError("protocol, implementation, or runtime differs from the synthetic proof identity; no preflight receipt was written")
    bundle_sha = _preflight_source_bundle(records)
    payload = {
        "schema": PREFLIGHT_SCHEMA, "status": "metadata_only_sources_verified_no_neural_payload_decode",
        "model_protocol_sha256": protocol_sha, "source_bundle_sha256": bundle_sha,
        "record_preflights": records, "synthetic_receipt_sha256": synthetic_sha,
        "synthetic_receipt_path": str(synthetic_path), "synthetic_verification_status": synthetic_receipt["status"],
        "synthetic_verification_identity": synthetic_receipt["tested_implementation_identity"],
        "runtime": _runtime_identity(), "implementation_code_sha256": _implementation_hashes(),
        "real_neural_payload_decoded": False, "real_pca_or_target_computed": False,
        "real_fit_started": False, "scientific_efficacy_or_closure_proven": False,
    }
    _atomic_json(target, payload)
    print(json.dumps({"status": payload["status"], "receipt": str(target.resolve()), "receipt_sha256": sha256_file(target), "model_protocol_sha256": protocol_sha, "source_bundle_sha256": bundle_sha, "records": {key: value["source_identity"]["manifest_sha256"] for key, value in records.items()}}, ensure_ascii=False))
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    target = Path(args.readiness).absolute()
    if target.exists() or target.is_symlink():
        raise RunnerError(f"create-only training readiness receipt already exists: {target}")
    preflight_path = Path(args.metadata_preflight).resolve()
    preflight = _read_json(preflight_path)
    if preflight.get("schema") != PREFLIGHT_SCHEMA or preflight.get("status") != "metadata_only_sources_verified_no_neural_payload_decode":
        raise RunnerError("metadata preflight is not an accepted metadata-only B1 bundle")
    synthetic_path = Path(args.synthetic_receipt).resolve()
    synthetic_receipt = _read_json(synthetic_path)
    _validate_synthetic_receipt(synthetic_receipt)
    synthetic_sha = sha256_file(synthetic_path)
    if synthetic_sha != preflight.get("synthetic_receipt_sha256"):
        raise RunnerError("synthetic verification receipt differs from the one used for metadata preflight")
    protocol, protocol_sha, _ = read_model_protocol()
    if protocol_sha != preflight.get("model_protocol_sha256"):
        raise RunnerError("normative model protocol changed after metadata preflight")
    if _implementation_hashes() != preflight.get("implementation_code_sha256"):
        raise RunnerError("implementation code changed after metadata preflight; regenerate source preflight")
    if _runtime_identity() != preflight.get("runtime"):
        raise RunnerError("runtime differs from the metadata preflight identity")
    if preflight.get("synthetic_verification_identity") != synthetic_receipt.get("tested_implementation_identity"):
        raise RunnerError("metadata preflight proof identity does not match the passing synthetic receipt")
    bundle_sha = _preflight_source_bundle(preflight["record_preflights"])
    if bundle_sha != preflight.get("source_bundle_sha256"):
        raise RunnerError("metadata preflight source-bundle digest is inconsistent")
    readiness = {
        "schema": READINESS_SCHEMA,
        "status": "ready_for_explicit_training_after_execution_authorization_not_science_evidence",
        "model_protocol_sha256": protocol_sha, "source_bundle_sha256": bundle_sha,
        "metadata_preflight_sha256": sha256_file(preflight_path), "metadata_preflight_path": str(preflight_path),
        "record_preflights": preflight["record_preflights"],
        "synthetic_receipt_sha256": synthetic_sha, "synthetic_receipt_path": str(synthetic_path),
        "synthetic_verification_status": synthetic_receipt["status"],
        "tested_implementation_identity": synthetic_receipt["tested_implementation_identity"],
        "implementation_code_sha256": _implementation_hashes(), "runtime": _runtime_identity(),
        "normative_design_execution_release": protocol["execution_release"],
        "explicit_execution_authorization_required": True,
        "training_authorized": False, "training_started": False,
        "real_neural_payload_decoded": False, "real_pca_or_target_computed": False,
        "scientific_efficacy_proven": False, "closure_proven": False,
        "scope": "implementation and metadata identity readiness only; no scientific outcome or closure claim",
    }
    readiness["readiness_identity_sha256"] = canonical_sha256(readiness)
    if _implementation_hashes() != synthetic_receipt["tested_implementation_identity"]["implementation_code_sha256"] or protocol_sha != synthetic_receipt["tested_implementation_identity"]["model_protocol_sha256"] or _runtime_identity() != synthetic_receipt["tested_implementation_identity"]["runtime"]:
        raise RunnerError("implementation, protocol, or runtime changed during readiness preparation")
    _atomic_json(target, readiness)
    print(json.dumps({"status": readiness["status"], "readiness": str(target.resolve()), "readiness_sha256": sha256_file(target), "model_protocol_sha256": protocol_sha, "source_bundle_sha256": bundle_sha, "training_started": False}, ensure_ascii=False))
    return 0


def _train_guard(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str, str]:
    if not args.execute:
        raise RunnerError("train requires explicit --execute authorization; no real array payload was opened")
    readiness_path = Path(args.readiness).resolve()
    readiness = _read_json(readiness_path)
    actual_readiness_sha = sha256_file(readiness_path)
    if actual_readiness_sha != args.readiness_sha256:
        raise RunnerError("readiness file SHA-256 does not match --readiness-sha256")
    if readiness.get("schema") != READINESS_SCHEMA or readiness.get("training_authorized") is not False:
        raise RunnerError("readiness artifact schema or authorization state is invalid")
    if readiness.get("readiness_identity_sha256") != canonical_sha256({key: value for key, value in readiness.items() if key != "readiness_identity_sha256"}):
        raise RunnerError("readiness artifact's internal identity digest is invalid")
    protocol, protocol_sha, _ = read_model_protocol()
    if protocol_sha != args.protocol_sha256 or protocol_sha != readiness.get("model_protocol_sha256"):
        raise RunnerError("current normative protocol SHA-256 does not match the explicit training guard")
    if readiness.get("source_bundle_sha256") != args.source_bundle_sha256:
        raise RunnerError("source-bundle SHA-256 does not match the explicit training guard")
    if readiness.get("implementation_code_sha256") != _implementation_hashes():
        raise RunnerError("implementation source hashes changed after training readiness was recorded")
    current_runtime = _runtime_identity()
    current_implementation = _implementation_hashes()
    if readiness.get("runtime") != current_runtime:
        raise RunnerError("runtime differs from the synthetic proof and training-readiness identity")
    if readiness.get("implementation_code_sha256") != current_implementation:
        raise RunnerError("training readiness was prepared by different implementation sources")
    synthetic_path = Path(args.synthetic_receipt).resolve()
    if sha256_file(synthetic_path) != args.synthetic_receipt_sha256 or args.synthetic_receipt_sha256 != readiness.get("synthetic_receipt_sha256"):
        raise RunnerError("synthetic verification receipt SHA-256 does not match readiness and execution guards")
    synthetic_receipt = _read_json(synthetic_path)
    _validate_synthetic_receipt(synthetic_receipt)
    if readiness.get("tested_implementation_identity") != synthetic_receipt.get("tested_implementation_identity"):
        raise RunnerError("readiness synthetic proof identity differs from the passed receipt")
    preflight_path = Path(args.metadata_preflight).resolve()
    if sha256_file(preflight_path) != readiness.get("metadata_preflight_sha256"):
        raise RunnerError("metadata preflight SHA-256 differs from the readiness receipt")
    preflight = _read_json(preflight_path)
    if preflight.get("schema") != PREFLIGHT_SCHEMA or preflight.get("source_bundle_sha256") != args.source_bundle_sha256:
        raise RunnerError("metadata source bundle is invalid or differs from the explicit execution guard")
    if preflight.get("implementation_code_sha256") != current_implementation or readiness.get("implementation_code_sha256") != preflight.get("implementation_code_sha256"):
        raise RunnerError("preflight and readiness implementation identities disagree")
    if preflight.get("runtime") != current_runtime or readiness.get("runtime") != preflight.get("runtime"):
        raise RunnerError("preflight, synthetic proof, and readiness runtime identities disagree")
    if preflight.get("synthetic_verification_identity") != synthetic_receipt.get("tested_implementation_identity"):
        raise RunnerError("preflight synthetic proof identity differs from the passing receipt")
    if readiness.get("record_preflights") != preflight.get("record_preflights"):
        raise RunnerError("readiness and metadata preflight record identities disagree")
    return protocol, readiness, preflight, actual_readiness_sha, protocol_sha


def _cmd_train(args: argparse.Namespace) -> int:
    protocol, readiness, preflight, readiness_sha, protocol_sha = _train_guard(args)
    # Validate every record identity before the first NPY payload decode.
    current_preflights = inspect_all_records(protocol, protocol_sha)
    if current_preflights != preflight["record_preflights"]:
        raise RunnerError("one or more data/source identities changed after metadata preflight; no neural payload was opened")
    tested_identity = readiness["tested_implementation_identity"]
    _protocol_now, protocol_sha_now, _raw_now = read_model_protocol()
    if protocol_sha_now != tested_identity["model_protocol_sha256"] or _implementation_hashes() != tested_identity["implementation_code_sha256"] or _runtime_identity() != tested_identity["runtime"]:
        raise RunnerError("implementation, protocol, or runtime changed before the first neural payload decode")
    output_dir = _new_directory(Path(args.output_dir))
    record_outputs: list[dict[str, Any]] = []
    profile = None  # Always the normative production profile; no real-data overrides exist.
    for record_id in ("6", "4"):
        try:
            y, u_nom, labels = load_real_arrays(protocol, protocol_sha, preflight["record_preflights"][record_id], record_id)
            record_summary, fold_summaries, parameters, artifacts = run_record(y, u_nom, protocol, record_id, profile)
            record_summary["literal_channel_labels_in_original_order"] = labels
            record_summary["profile"] = "normative_production"
            record_summary["execution_authorization"] = "explicit_cli_execute_and_hash_guards_satisfied"
            for fold_id in sorted(parameters):
                fold_parameters = parameters[fold_id]
                fold_parameters["artifact_identity"] = {
                    "model_protocol_sha256": protocol_sha, "source_bundle_sha256": args.source_bundle_sha256,
                    "record_preflight_source_bundle_sha256": preflight["record_preflights"][record_id]["source_bundle_sha256"],
                    "readiness_sha256": readiness_sha, "synthetic_receipt_sha256": args.synthetic_receipt_sha256,
                    "implementation_code_sha256": readiness["implementation_code_sha256"], "runtime": _runtime_identity(),
                }
                parameter_name = f"record_{record_id}_outer_{fold_id}_parameters.json"
                array_name = f"record_{record_id}_outer_{fold_id}_test_artifacts.npz"
                summary_name = f"record_{record_id}_outer_{fold_id}_summary.json"
                _atomic_json(output_dir / parameter_name, fold_parameters)
                _atomic_npz(output_dir / array_name, artifacts[fold_id])
                _atomic_json(output_dir / summary_name, fold_summaries[fold_id])
            _atomic_json(output_dir / f"record_{record_id}_summary.json", record_summary)
            record_outputs.append({"record_id": record_id, "status": record_summary["status"], "summary": f"record_{record_id}_summary.json"})
        except Exception as error:
            failure = {
                "schema": "toyoshima_b1_record_failure_v1", "status": "record_failure_before_or_during_fold_execution",
                "record_id": record_id, "error_type": type(error).__name__, "error": str(error),
                "failure_status": getattr(error, "status", "unexpected_exception"),
                "context": getattr(error, "context", {}), "traceback": traceback.format_exc(),
                "planned_cycle_denominator_used": False,
            }
            _atomic_json(output_dir / f"record_{record_id}_failure.json", failure)
            record_outputs.append({"record_id": record_id, "status": failure["status"], "failure": f"record_{record_id}_failure.json"})
    summary = {
        "schema": TRAINING_SCHEMA, "status": "completed_with_record_failures" if any(item["status"] != "ok" for item in record_outputs) else "completed",
        "profile": "normative_production", "records": record_outputs,
        "model_protocol_sha256": protocol_sha, "source_bundle_sha256": args.source_bundle_sha256,
        "readiness_sha256": readiness_sha, "synthetic_receipt_sha256": args.synthetic_receipt_sha256,
        "implementation_code_sha256": readiness["implementation_code_sha256"], "runtime": _runtime_identity(),
        "real_training_started": True,
        "scientific_efficacy_proven": False, "closure_proven": False,
        "claim_boundary": "Numerical model preparation and held-out reports do not constitute a unified efficacy/closure pass.",
    }
    _atomic_json(output_dir / "training_summary.json", summary)
    print(json.dumps({"status": summary["status"], "output_dir": str(output_dir), "records": record_outputs, "real_training_started": True}, ensure_ascii=False))
    return 0 if summary["status"] == "completed" else 2


def _score_arrays_match(saved: Mapping[str, Any], replayed: Mapping[str, Any]) -> bool:
    prefixes = ("native_nll__", "nll__", "es__", "es_batches__", "ed_batches__", "pit__")
    saved_keys = {key for key in saved if key.startswith(prefixes)}
    replayed_keys = {key for key in replayed if key.startswith(prefixes)}
    if saved_keys != replayed_keys:
        return False
    for key in saved_keys:
        left = np.asarray(saved[key])
        right = np.asarray(replayed[key])
        if left.shape != right.shape or not np.allclose(left, right, rtol=1e-12, atol=1e-12, equal_nan=False):
            return False
    return True


def _cmd_replay(args: argparse.Namespace) -> int:
    parameter_path = Path(args.parameters).resolve()
    array_path = Path(args.arrays).resolve()
    parameters = _read_json(parameter_path)
    try:
        with np.load(array_path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
    except (OSError, ValueError) as error:
        raise RunnerError(f"cannot load replay NPZ without pickle: {error}") from error
    result = replay_fold(parameters, arrays)
    expected_summary = parameters.get("test_score_summary")
    if result["status"] != "fold_failure":
        if not isinstance(expected_summary, Mapping) or not _normal_json_equal(expected_summary, result["summary"]):
            raise RunnerError("recomputed replay score/cycle/PIT/paired-risk report differs from saved test-score summary")
        if not _score_arrays_match(arrays, result["arrays"]):
            raise RunnerError("recomputed replay NLL/ES/MC/PIT arrays differ from saved artifact arrays")
        result["stored_test_score_summary_match"] = True
        result["score_and_mc_artifacts_match"] = True
    else:
        result["stored_test_score_summary_match"] = True
        result["score_and_mc_artifacts_match"] = False
    expected_fold = _read_json(Path(args.expected_summary)) if args.expected_summary else None
    fold_summary_match = True
    if expected_fold is not None and result["status"] != "fold_failure":
        actual = result["summary"]
        keys = ("status", "native_nll", "native_one_h_cycle_nll", "forecast_law_status", "cycle_metrics", "paired_risk_differences", "energy_distance", "held_out_rosenblatt_pit", "sampling_failures")
        metadata_match = expected_fold.get("record_id") == result.get("record_id") and expected_fold.get("outer_fold") == result.get("outer_fold")
        fold_summary_match = metadata_match and all(_normal_json_equal(expected_fold.get(key), actual.get(key)) for key in keys)
        if not fold_summary_match:
            raise RunnerError("replayed metrics do not match the saved fold summary")
    result["stored_fold_summary_match"] = bool(fold_summary_match)
    result["source_parameter_sha256"] = sha256_file(parameter_path)
    result["source_arrays_sha256"] = sha256_file(array_path)
    output_dir = _new_directory(Path(args.output_dir))
    summary_payload = {key: value for key, value in result.items() if key != "arrays"}
    _atomic_json(output_dir / "replay_result.json", summary_payload)
    replay_arrays = result.get("arrays", {})
    _atomic_npz(output_dir / "replay_test_artifacts.npz", replay_arrays)
    print(json.dumps({"status": result["status"], "output_dir": str(output_dir), "stored_test_score_summary_match": result["stored_test_score_summary_match"], "score_and_mc_artifacts_match": result["score_and_mc_artifacts_match"], "stored_fold_summary_match": result["stored_fold_summary_match"]}, ensure_ascii=False))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="runner.py", description="Toyoshima B1 numerical engine: verify, metadata-preflight, prepare, explicitly train, and replay.")
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify-synthetic", help="Run independent synthetic numerical and replay proofs; no real-data access.")
    verify.add_argument("--receipt", default=str(ROOT / "synthetic_verification.json"), help="Create-only JSON verification receipt path.")
    verify.set_defaults(handler=_cmd_verify_synthetic)
    preflight = commands.add_parser("preflight", help="Metadata/hash/header/label-only source verification; no NPY payload decode.")
    preflight.add_argument("--synthetic-receipt", required=True)
    preflight.add_argument("--receipt", default=str(ROOT / "metadata_preflight.json"))
    preflight.set_defaults(handler=_cmd_preflight)
    prepare = commands.add_parser("prepare", help="Create training-readiness overlay after synthetic and metadata preflight.")
    prepare.add_argument("--metadata-preflight", required=True)
    prepare.add_argument("--synthetic-receipt", required=True)
    prepare.add_argument("--readiness", default=str(ROOT / "training_readiness.json"))
    prepare.set_defaults(handler=_cmd_prepare)
    train = commands.add_parser("train", help="Run full normative real training only with --execute and all identity guards.")
    train.add_argument("--execute", action="store_true", help="Affirmatively authorize this explicitly requested real fit.")
    train.add_argument("--readiness", required=True)
    train.add_argument("--readiness-sha256", required=True)
    train.add_argument("--metadata-preflight", required=True)
    train.add_argument("--protocol-sha256", required=True)
    train.add_argument("--source-bundle-sha256", required=True)
    train.add_argument("--synthetic-receipt", required=True)
    train.add_argument("--synthetic-receipt-sha256", required=True)
    train.add_argument("--output-dir", required=True)
    train.set_defaults(handler=_cmd_train)
    replay = commands.add_parser("replay", help="Reconstruct saved final models and replay full held-out scoring/MC/PIT reports without refit.")
    replay.add_argument("--parameters", required=True)
    replay.add_argument("--arrays", required=True)
    replay.add_argument("--expected-summary", help="Optional fold summary JSON for an additional report-level comparison.")
    replay.add_argument("--output-dir", required=True)
    replay.set_defaults(handler=_cmd_replay)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (RunnerError, PreflightError, NumericalFailure, OSError, ValueError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
