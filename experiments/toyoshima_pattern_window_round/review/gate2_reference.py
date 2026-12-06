"""Independent numerical replay for the Toyoshima pattern-window artifacts.

This module deliberately imports neither producer module. Call verify_both_runs
only after Gate1 release and after both prescribed runs exist; it verifies hashes
and raw input identities for both records before decoding either neural array.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

for _name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np
from scipy.special import ndtr
from scipy.stats import chi2

LAGS_SECONDS = (1, 5, 10, 20, 30)
LAMBDA_GRID = tuple(10.0 ** exponent for exponent in range(-4, 5))
DRAW_COUNT = 128
TARGET_DIM = 6
PC_DIM = 3
DEFAULT_RTOL = 5e-8
DEFAULT_ATOL = 2e-10


class ReplayInputError(RuntimeError):
    """The supplied protocol, receipts, artifacts, or raw inputs are not replayable."""


class ComparisonLog:
    def __init__(self, rtol: float, atol: float) -> None:
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.checks: list[dict[str, Any]] = []
        self.failures: list[str] = []

    def array(self, name: str, actual: Any, expected: Any) -> None:
        a, e = np.asarray(actual), np.asarray(expected)
        if a.shape != e.shape:
            self.failures.append(f"{name}: shape {a.shape} != {e.shape}")
            return
        exact = a.dtype.kind in "biu" or e.dtype.kind in "biu"
        if exact:
            ok = np.array_equal(a, e)
            error = 0.0 if ok else None
        else:
            try:
                af, ef = a.astype(np.float64), e.astype(np.float64)
            except (TypeError, ValueError):
                ok, error = np.array_equal(a, e), None
            else:
                if not np.all(np.isfinite(af)) or not np.all(np.isfinite(ef)):
                    ok, error = False, None
                else:
                    error = float(np.max(np.abs(af - ef))) if af.size else 0.0
                    ok = bool(np.allclose(af, ef, rtol=self.rtol, atol=self.atol))
        self.checks.append({"name": name, "ok": bool(ok), "max_abs_error": error})
        if not ok:
            self.failures.append(f"{name}: numeric values differ (max_abs_error={error})")

    def tree(self, name: str, actual: Any, expected: Any) -> None:
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                self.failures.append(f"{name}: expected object, received {type(actual).__name__}")
                return
            for key, value in expected.items():
                if key not in actual:
                    self.failures.append(f"{name}.{key}: missing")
                else:
                    self.tree(f"{name}.{key}", actual[key], value)
            return
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                self.failures.append(f"{name}: list length/type mismatch")
                return
            for index, (got, want) in enumerate(zip(actual, expected)):
                self.tree(f"{name}[{index}]", got, want)
            return
        if isinstance(expected, float):
            self.array(name, actual, expected)
        elif actual != expected:
            self.failures.append(f"{name}: {actual!r} != {expected!r}")
        else:
            self.checks.append({"name": name, "ok": True})

    def report(self) -> dict[str, Any]:
        return {
            "status": "pass" if not self.failures else "mismatch",
            "check_count": len(self.checks),
            "failure_count": len(self.failures),
            "failures": self.failures,
            "checks": self.checks,
            "tolerances": {"rtol": self.rtol, "atol": self.atol},
        }


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON token is forbidden: {token}")


def _json_bytes(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    value = json.loads(raw, parse_constant=_reject_json_constant)
    if not isinstance(value, dict):
        raise ReplayInputError(f"expected JSON object at {path}")
    return value, raw


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _bundle_sha256(components: Mapping[str, Any]) -> str:
    packed = json.dumps(components, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(packed).hexdigest()


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise ReplayInputError(message)


def _input_paths(data_root: Path, protocol: Mapping[str, Any], sample_id: str) -> dict[str, Path]:
    templates = protocol["source_conventions"]["paths"]
    return {name: data_root / template.format(sample_id=sample_id) for name, template in templates.items()}

def _verify_gate1_approval(
    approval_path: Path,
    protocol_path: Path,
    protocol_sha256: str,
    source_hashes: Mapping[str, str],
    bundle_hashes: Mapping[str, str],
    preflight_hashes: Mapping[str, str],
    approval_sha256: str,
    candidate_sha256: str,
    test_sha256: str,
    card_sha256: str,
) -> dict[str, Any]:
    approval, raw = _json_bytes(approval_path)
    observed_approval = hashlib.sha256(raw).hexdigest()
    _expect(observed_approval == approval_sha256, "Gate1 approval hash differs")
    _expect(approval.get("gate1_approved") is True, "parent Gate1 release is not explicit")
    _expect(approval.get("approval_status") == "explicit_parent_gate1_release_granted", "approval status differs")
    _expect(approval.get("status") == "gate1_candidate_waiting_for_explicit_release",
            "approval status is not compatible with the frozen runner")
    _expect(approval.get("protocol_sha256") == protocol_sha256, "approval protocol hash differs")
    _expect(approval.get("implementation_sha256") == dict(source_hashes), "approval implementation hashes differ")
    _expect(approval.get("source_bundle_sha256") == dict(bundle_hashes), "approval source-bundle hashes differ")
    _expect(approval.get("preflight_sha256") == dict(preflight_hashes), "approval preflight hashes differ")
    _expect(approval.get("test_sha256") == test_sha256, "approval test hash differs")
    _expect(approval.get("experiment_card_sha256") == card_sha256, "approval card hash differs")
    _expect(_sha256(protocol_path.parent / "test_pattern_window_core.py") == test_sha256,
            "focused test file hash differs")
    _expect(_sha256(protocol_path.parent / "EXPERIMENT_CARD.md") == card_sha256,
            "experiment card hash differs")
    _expect(approval.get("original_candidate_release_sha256") == candidate_sha256,
            "approval does not preserve the original candidate hash")
    candidate, candidate_raw = _json_bytes(approval_path.parent / "release_manifest.json")
    _expect(hashlib.sha256(candidate_raw).hexdigest() == candidate_sha256,
            "original candidate release file changed")
    _expect(candidate.get("gate1_approved") is False, "original candidate release was changed")
    _expect(candidate.get("protocol_sha256") == protocol_sha256, "candidate protocol hash differs")
    _expect(candidate.get("implementation_sha256") == dict(source_hashes), "candidate implementation hashes differ")
    _expect(candidate.get("preflight_sha256") == dict(preflight_hashes),
            "candidate preflight hashes differ")
    _expect(candidate.get("source_bundle_sha256") == dict(bundle_hashes),
            "candidate source-bundle hashes differ")
    review, review_raw = _json_bytes(protocol_path.parent / "review" / "gate1_technical_review.json")
    review_sha = hashlib.sha256(review_raw).hexdigest()
    oracle = approval.get("oracle_decision", {})
    _expect(oracle.get("sha256") == review_sha, "approval's technical-review hash differs")
    _expect(oracle.get("decision") == review.get("decision"), "approval's technical-review decision differs")
    _expect(review.get("technical_gate1_review") == "pass", "technical Gate1 review is not a pass")
    _expect(review.get("actual_gate1_release_authorized") is False, "Oracle review claims parent release authority")
    _expect(oracle.get("technical_gate1_review") == "pass",
            "approval's technical-review status differs")
    _expect(oracle.get("actual_gate1_release_authorized_by_oracle") is False,
            "approval gives Oracle release authority")
    _expect(approval.get("parent_release_message") == "EXPLICIT PARENT GATE1 RELEASE GRANTED NOW",
            "parent Gate1 release evidence differs")
    _expect(approval.get("cli_compatibility", {}).get("release_path_override")
            == "gate1_approval.json via runtime module binding; frozen runner source is unchanged",
            "approval release-path override description differs")
    scope = approval.get("execution_scope", {})
    _expect(scope.get("science_definition_changed") is False, "approval changed the science definition")
    _expect(scope.get("parent_candidate_and_frozen_sources_modified") is False,
            "approval claims frozen source modification")
    return {"approval": approval, "approval_sha256": observed_approval, "review_sha256": review_sha}


def _prepare_record(
    sample_id: str,
    protocol: Mapping[str, Any],
    protocol_sha256: str,
    data_root: Path,
    run_dir: Path,
    expected_source_hashes: Mapping[str, str],
    expected_bundle_sha256: str,
    expected_preflight_sha256: str,
    expected_approval_sha256: str,
    expected_cli_receipt_sha256: str,
) -> dict[str, Any]:
    """Verify non-neural identities first; no .npy payload values are loaded here."""
    record = protocol["records"][sample_id]
    receipt, _ = _json_bytes(run_dir / "run_receipt.json")
    cli_receipt, cli_raw = _json_bytes(run_dir / "cli_command_receipt.json")
    _expect(hashlib.sha256(cli_raw).hexdigest() == expected_cli_receipt_sha256,
            f"sample{sample_id}: CLI command receipt hash differs")
    results, _ = _json_bytes(run_dir / "results.json")
    _expect(receipt.get("status") == "complete", f"sample{sample_id}: run receipt is not complete")
    _expect(results.get("status") == "complete", f"sample{sample_id}: results are not complete")
    _expect(receipt.get("real_neural_numeric_payload_decoded") is True, f"sample{sample_id}: receipt is not a real run")
    _expect(receipt.get("real_pca_target_and_scores_computed") is True, f"sample{sample_id}: receipt lacks real analysis")
    _expect(receipt.get("protocol_sha256") == protocol_sha256, f"sample{sample_id}: receipt protocol hash differs")
    _expect(receipt.get("preflight_sha256") == expected_preflight_sha256, f"sample{sample_id}: preflight hash differs")
    preflight_path = run_dir.parent.parent / f"preflight_record{sample_id}.json"
    preflight, preflight_raw = _json_bytes(preflight_path)
    _expect(hashlib.sha256(preflight_raw).hexdigest() == expected_preflight_sha256,
            f"sample{sample_id}: saved preflight hash differs")
    _expect(preflight.get("protocol_sha256") == protocol_sha256,
            f"sample{sample_id}: preflight protocol identity differs")
    _expect(preflight.get("source_bundle_sha256") == expected_bundle_sha256,
            f"sample{sample_id}: preflight source bundle differs")
    _expect(preflight.get("status") == "metadata_header_labels_and_raw_hashes_verified_no_neural_numeric_decode",
            f"sample{sample_id}: preflight status differs")
    _expect(preflight.get("real_neural_payload_decoded") is False
            and preflight.get("real_pca_or_target_computed") is False,
            f"sample{sample_id}: preflight claims neural numeric decoding")
    _expect(receipt.get("source_bundle_sha256") == expected_bundle_sha256, f"sample{sample_id}: source bundle hash differs")
    gate_identity = receipt.get("gate1_release_identity", {})
    _expect(gate_identity.get("protocol_sha256") == protocol_sha256, f"sample{sample_id}: Gate1 protocol identity differs")
    _expect(gate_identity.get("release_manifest_sha256") == expected_approval_sha256,
            f"sample{sample_id}: Gate1 approval hash differs")
    _expect(receipt.get("record", {}).get("sample_id") == sample_id, f"sample{sample_id}: receipt has another record id")
    expected_argv = [
        "run", "--sample-id", sample_id,
        "--gate1-protocol-sha", protocol_sha256,
        "--gate1-preflight-sha", expected_preflight_sha256,
        "--gate1-source-bundle-sha", expected_bundle_sha256,
        "--gate1-release-manifest-sha", expected_approval_sha256,
    ]
    _expect(cli_receipt.get("schema") == "toyoshima_pattern_window_cli_command_receipt_v1",
            f"sample{sample_id}: CLI receipt schema differs")
    _expect(cli_receipt.get("run_id") == f"record{sample_id}_pattern_window",
            f"sample{sample_id}: CLI receipt run id differs")
    _expect(cli_receipt.get("program") == "run_pattern_window.py main(argv)",
            f"sample{sample_id}: CLI program differs")
    _expect(cli_receipt.get("argv") == expected_argv, f"sample{sample_id}: CLI arguments differ")
    _expect(cli_receipt.get("release_path_override") == "gate1_approval.json",
            f"sample{sample_id}: CLI approval binding differs")
    _expect(cli_receipt.get("approval_sha256") == expected_approval_sha256,
            f"sample{sample_id}: CLI approval hash differs")
    _expect(cli_receipt.get("python_exit_code") == 0 and cli_receipt.get("stderr") == "",
            f"sample{sample_id}: CLI invocation failed")
    launch_environment = cli_receipt.get("environment", {})
    _expect(launch_environment.get("PYTHONPATH") == "experiments/toyoshima_pattern_window_round",
            f"sample{sample_id}: CLI module path differs")
    _expect(launch_environment.get("PYTHONDONTWRITEBYTECODE") == "1",
            f"sample{sample_id}: CLI bytecode setting differs")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        _expect(launch_environment.get(name) == "1", f"sample{sample_id}: CLI thread limit {name} differs")
    stdout_receipt = json.loads(cli_receipt.get("stdout", ""), parse_constant=_reject_json_constant)
    _expect(stdout_receipt == receipt, f"sample{sample_id}: CLI stdout receipt differs from persisted receipt")
    for field in ("sample_id", "animal", "origin", "condition", "sample_name", "anesthesia"):
        _expect(str(receipt["record"].get(field)) == str(protocol["records"][sample_id].get(field)),
                f"sample{sample_id}: receipt record field {field} differs")
    runtime = receipt.get("runtime", {})
    pinned = protocol["runtime_and_gate"]["pinned_versions"]
    for field, receipt_field in (("python", "python_version"), ("numpy", "numpy_version"), ("scipy", "scipy_version")):
        _expect(runtime.get(receipt_field) == pinned[field], f"sample{sample_id}: runtime {field} differs from protocol")
    _expect(runtime.get("pca_solver") == "numpy.linalg.eigh", f"sample{sample_id}: PCA solver differs")
    _expect(runtime.get("rng_bit_generator") == "PCG64", f"sample{sample_id}: RNG differs")
    _expect(runtime.get("process_workers") == 1, f"sample{sample_id}: process count differs")
    thread_limits = runtime.get("thread_limits", {})
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        _expect(thread_limits.get(name) == "1", f"sample{sample_id}: thread limit {name} differs")

    source_identity = receipt.get("source_hashes_at_run")
    _expect(isinstance(source_identity, dict), f"sample{sample_id}: source identity missing")
    _expect(_bundle_sha256(source_identity) == expected_bundle_sha256, f"sample{sample_id}: source bundle recomputation differs")
    _expect(preflight.get("source_identity") == source_identity,
            f"sample{sample_id}: preflight and run source identities differ")
    expected_legacy = protocol["source_conventions"]["existing_code_sha256"]
    for name, digest in expected_legacy.items():
        _expect(source_identity.get("legacy_code", {}).get(name, {}).get("sha256") == digest,
                f"sample{sample_id}: sealed legacy code identity differs for {name}")
    expected_protocols = {
        "pilot_protocol.json": protocol["source_conventions"]["pilot_protocol_sha256"],
        "replication_protocol.json": protocol["source_conventions"]["replication_protocol_sha256"],
    }
    for name, digest in expected_protocols.items():
        _expect(source_identity.get("legacy_protocols", {}).get(name, {}).get("sha256") == digest,
                f"sample{sample_id}: sealed legacy protocol identity differs for {name}")
    current_code = source_identity.get("current_implementation", {})
    for name, expected_hash in expected_source_hashes.items():
        entry = current_code.get(name, {})
        _expect(entry.get("sha256") == expected_hash, f"sample{sample_id}: receipt source hash differs for {name}")

    artifact_index = results.get("artifact_index")
    _expect(isinstance(artifact_index, dict), f"sample{sample_id}: artifact index missing")
    _expect(receipt.get("artifact_index") == artifact_index, f"sample{sample_id}: receipt/results artifact indices differ")
    for entry in artifact_index.values():
        artifact_path = (run_dir / entry["path"]).resolve()
        _expect(artifact_path.is_relative_to(run_dir.resolve()), f"sample{sample_id}: artifact path escapes run directory")
        _expect(artifact_path.stat().st_size == int(entry["bytes"]), f"sample{sample_id}: artifact size mismatch")
        _expect(_sha256(artifact_path) == entry["sha256"], f"sample{sample_id}: artifact hash mismatch")

    paths = _input_paths(data_root, protocol, sample_id)
    expected_hashes = record["expected_input_hashes"]
    expected_bytes = record["expected_input_bytes"]
    recorded_inputs = source_identity.get("inputs", {})
    for name, path in paths.items():
        digest = _sha256(path)
        size = path.stat().st_size
        _expect(digest == expected_hashes[name], f"sample{sample_id}: raw {name} hash differs from protocol")
        _expect(size == int(expected_bytes[name]), f"sample{sample_id}: raw {name} byte size differs from protocol")
        _expect(recorded_inputs.get(name, {}).get("sha256") == digest, f"sample{sample_id}: receipt raw {name} hash differs")
        _expect(int(recorded_inputs.get(name, {}).get("bytes", -1)) == size, f"sample{sample_id}: receipt raw {name} byte size differs")

    _expect(results.get("schema") == "toyoshima_pattern_window_results_v1", f"sample{sample_id}: unknown result schema")
    _expect(receipt.get("schema") == "toyoshima_pattern_window_run_receipt_v1", f"sample{sample_id}: unknown receipt schema")
    _expect(results.get("record", {}).get("sample_id") == sample_id, f"sample{sample_id}: result has another record id")
    return {
        "sample_id": sample_id, "record": record, "receipt": receipt, "results": results,
        "cli_receipt": cli_receipt, "cli_receipt_sha256": expected_cli_receipt_sha256, "paths": paths,
    }


def _pca_fit(training: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Independent standardized population-covariance PCA, all channels retained."""
    x = np.asarray(training, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ReplayInputError("invalid PCA training block")
    mean = x.mean(axis=0)
    sd = x.std(axis=0, ddof=0)
    effective = sd >= 1e-6
    if int(effective.sum()) < PC_DIM:
        raise ReplayInputError("fewer than three effective PCA channels")
    scale = np.where(sd < 1e-6, 1.0, sd)
    standardized = (x - mean) / scale
    covariance = standardized.T @ standardized / x.shape[0]
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(-values, kind="stable")[:PC_DIM]
    top_values, top_vectors = values[order], vectors[:, order]
    for column in range(PC_DIM):
        pivot = int(np.argmax(np.abs(top_vectors[:, column])))
        if top_vectors[pivot, column] < 0:
            top_vectors[:, column] *= -1
    return mean, scale, covariance, top_values, top_vectors


def _project(data: np.ndarray, mean: np.ndarray, scale: np.ndarray, components: np.ndarray) -> np.ndarray:
    return ((np.asarray(data, dtype=np.float64) - mean) / scale) @ components


def _legal_origins(edges: np.ndarray, cycle_range: Sequence[int], horizon: int, lag_max: int) -> np.ndarray:
    start_cycle, stop_cycle = map(int, cycle_range)
    start = max(int(edges[start_cycle]), int(lag_max))
    stop_exclusive = int(edges[stop_cycle]) - int(horizon)
    return np.arange(start, stop_exclusive, dtype=np.int64)


def _window_targets(scores: np.ndarray, origins: np.ndarray, horizon: int) -> np.ndarray:
    """Two-pass summaries recomputed one origin at a time over [t+1,t+H+1)."""
    z = np.asarray(scores, dtype=np.float64)
    result = np.empty((len(origins), TARGET_DIM), dtype=np.float64)
    for row, origin in enumerate(np.asarray(origins, dtype=np.int64)):
        window = z[origin + 1:origin + horizon + 1]
        average = window.mean(axis=0)
        spread = np.sqrt(np.mean((window - average) ** 2, axis=0))
        result[row] = np.concatenate((average, spread))
    return result


def _clock_features(u_nom: np.ndarray, origins: np.ndarray, first: float, half: float) -> np.ndarray:
    t = np.asarray(origins, dtype=np.int64)
    phase_cycles = (t.astype(np.float64) - first) / (2.0 * half)
    columns = [np.asarray(u_nom, dtype=np.float64)[t]]
    for harmonic in range(1, 5):
        angle = 2.0 * np.pi * harmonic * phase_cycles
        columns.extend((np.sin(angle), np.cos(angle)))
    return np.column_stack(columns)


def _features(
    y: np.ndarray, scores: np.ndarray, u_nom: np.ndarray, origins: np.ndarray,
    lags: Sequence[int], first: float, half: float,
) -> dict[str, np.ndarray]:
    t = np.asarray(origins, dtype=np.int64)
    base = np.column_stack((np.asarray(y, dtype=np.float64)[t], _clock_features(u_nom, t, first, half)))
    history = np.column_stack([scores[t - int(lag)] for lag in lags])
    augmented = np.column_stack((base, history))
    if base.shape[1] != y.shape[1] + 9 or augmented.shape[1] != y.shape[1] + 24:
        raise ReplayInputError("reconstructed C+9/C+24 feature dimensions differ")
    return {"baseline": base, "history": augmented}


def _scale(values: np.ndarray, n_fit: int, target: bool = False) -> tuple[np.ndarray, np.ndarray]:
    fit = np.asarray(values, dtype=np.float64)[:n_fit]
    mean = fit.mean(axis=0)
    sd = fit.std(axis=0, ddof=0)
    threshold = 1e-6 if target else 1e-12
    scale = np.where(sd < threshold if target else sd <= threshold, 1.0, sd)
    return mean, scale


def _ridge(x: np.ndarray, y: np.ndarray, regularization: float) -> tuple[np.ndarray, np.ndarray]:
    """Solve the mean-square-plus-L2 objective with a free intercept."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    intercept = y.mean(axis=0)
    centered = y - intercept
    gram = x.T @ x / x.shape[0]
    cross = x.T @ centered / x.shape[0]
    coefficient = np.linalg.solve(gram + regularization * np.eye(x.shape[1]), cross)
    return intercept, coefficient


def _covariance(residuals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centered = residuals - residuals.mean(axis=0)
    sample = centered.T @ centered / (residuals.shape[0] - 1)
    regularized = 0.9 * sample + 0.1 * np.diag(np.diag(sample)) + 1e-6 * np.eye(TARGET_DIM)
    if not np.all(np.isfinite(regularized)):
        raise ReplayInputError("non-finite calibration covariance")
    tolerance = 100.0 * np.finfo(np.float64).eps * max(1.0, float(np.linalg.norm(regularized, ord="fro")))
    if float(np.max(np.abs(regularized - regularized.T))) > tolerance:
        raise ReplayInputError("calibration covariance exceeds frozen symmetry tolerance")
    covariance = 0.5 * (regularized + regularized.T)
    lower = np.linalg.cholesky(covariance)
    return sample, covariance, lower


def _nll(target: np.ndarray, mean: np.ndarray, lower: np.ndarray) -> np.ndarray:
    whitened = np.linalg.solve(lower, (target - mean).T)
    quadratic = np.sum(whitened * whitened, axis=0)
    logdet = 2.0 * np.log(np.diag(lower)).sum()
    return 0.5 * (TARGET_DIM * np.log(2.0 * np.pi) + logdet + quadratic)


def _crps(target: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    sigma = np.sqrt(variance)[None, :]
    standardized = (target - mean) / sigma
    density = np.exp(-0.5 * standardized ** 2) / np.sqrt(2.0 * np.pi)
    return sigma * (
        standardized * (2.0 * ndtr(standardized) - 1.0)
        + 2.0 * density - 1.0 / np.sqrt(np.pi)
    )


def _score_rows(
    target: np.ndarray, mean: np.ndarray, covariance: np.ndarray, lower: np.ndarray,
    normals: np.ndarray, target_mean: np.ndarray, target_scale: np.ndarray,
) -> dict[str, np.ndarray]:
    """Recompute all proper-score arrays; the ES U-statistic is never clamped."""
    target, mean = np.asarray(target, dtype=np.float64), np.asarray(mean, dtype=np.float64)
    noise = np.asarray(normals, dtype=np.float64) @ lower.T
    m = noise.shape[0]
    pair_sum = 0.0
    for left in range(m - 1):
        pair_sum += float(np.linalg.norm(noise[left + 1:] - noise[left], axis=1).sum())
    pair_term = pair_sum / (m * (m - 1))
    energy = np.empty(target.shape[0], dtype=np.float64)
    for start in range(0, target.shape[0], 64):
        stop = min(start + 64, target.shape[0])
        residual_draws = mean[start:stop, None, :] + noise[None, :, :] - target[start:stop, None, :]
        energy[start:stop] = np.linalg.norm(residual_draws, axis=2).mean(axis=1) - pair_term
    nll = _nll(target, mean, lower)
    marginal = _crps(target, mean, np.diag(covariance))
    white = np.linalg.solve(lower, (target - mean).T)
    mahalanobis2 = np.sum(white * white, axis=0)
    levels = np.array([0.5, 0.8, 0.9])
    coverage = mahalanobis2[:, None] <= chi2.ppf(levels, df=TARGET_DIM)[None, :]
    raw_sd_mean = mean[:, 3:] * target_scale[None, 3:] + target_mean[None, 3:]
    raw_sd_sigma = np.sqrt(np.diag(covariance)[3:])[None, :] * target_scale[None, 3:]
    negative_mass = ndtr(-raw_sd_mean / raw_sd_sigma)
    return {
        "nll": nll,
        "energy": energy,
        "marginal_crps": marginal,
        "mahalanobis2": mahalanobis2,
        "coverage": coverage,
        "negative_raw_std_probability": negative_mass,
    }


def _metric_means(scores: Mapping[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, Any]:
    choose = slice(None) if mask is None else mask
    return {
        "mean_normalized_joint_nll": float(np.mean(scores["nll"][choose])),
        "mean_normalized_energy_score": float(np.mean(scores["energy"][choose])),
        "mean_normalized_marginal_crps_by_component": np.mean(scores["marginal_crps"][choose], axis=0).tolist(),
        "chi_square_6_ellipsoid_coverage": {
            "0.5": float(np.mean(scores["coverage"][choose, 0])),
            "0.8": float(np.mean(scores["coverage"][choose, 1])),
            "0.9": float(np.mean(scores["coverage"][choose, 2])),
        },
        "mean_negative_raw_std_support_probability_by_component": np.mean(
            scores["negative_raw_std_probability"][choose], axis=0
        ).tolist(),
    }


def _paired_delta(base: Mapping[str, Any], history: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "normalized_joint_nll": history["mean_normalized_joint_nll"] - base["mean_normalized_joint_nll"],
        "normalized_energy_score": history["mean_normalized_energy_score"] - base["mean_normalized_energy_score"],
        "normalized_marginal_crps_by_component": (
            np.asarray(history["mean_normalized_marginal_crps_by_component"])
            - np.asarray(base["mean_normalized_marginal_crps_by_component"])
        ).tolist(),
        "chi_square_6_ellipsoid_coverage": {
            level: history["chi_square_6_ellipsoid_coverage"][level]
            - base["chi_square_6_ellipsoid_coverage"][level]
            for level in ("0.5", "0.8", "0.9")
        },
        "negative_raw_std_support_probability_by_component": (
            np.asarray(history["mean_negative_raw_std_support_probability_by_component"])
            - np.asarray(base["mean_negative_raw_std_support_probability_by_component"])
        ).tolist(),
    }


def _cycle_phase_reports(
    origins: np.ndarray, ends: np.ndarray, edges: np.ndarray, test_cycles: Sequence[int],
    scores: Mapping[str, Mapping[str, np.ndarray]], first: float, half: float,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    cycle_ids = np.searchsorted(edges, origins, side="right") - 1
    phase = np.mod((origins.astype(np.float64) - first) / (2.0 * half), 1.0)
    quadrants = np.minimum((phase * 4.0).astype(np.int64), 3)
    paired: dict[str, Any] = {}
    phase_rows: dict[str, Any] = {}
    start_cycle, stop_cycle = map(int, test_cycles)
    for subset in ("all_origins", "within_cycle_targets"):
        cycle_rows: list[dict[str, Any]] = []
        for cycle in range(start_cycle, stop_cycle):
            cycle_mask = cycle_ids == cycle
            mask = cycle_mask.copy()
            if subset == "within_cycle_targets":
                mask &= ends <= edges[cycle + 1]
            count = int(mask.sum())
            boundary = int(np.count_nonzero(cycle_mask & (ends > edges[cycle + 1]))) if subset == "all_origins" else 0
            row: dict[str, Any] = {
                "cycle": cycle, "origin_count": count, "n_forecasts": count,
                "n_boundary_targets": boundary,
            }
            if count:
                row["status"] = "ok"
                row["baseline"] = _metric_means(scores["baseline"], mask)
                row["history"] = _metric_means(scores["history"], mask)
                row["history_minus_baseline"] = _paired_delta(row["baseline"], row["history"])
            else:
                row.update({"status": "unsupported_no_origins", "baseline": None, "history": None,
                            "history_minus_baseline": None})
            cycle_rows.append(row)
        valid = [row for row in cycle_rows if row["status"] == "ok"]
        dnll = [row["history_minus_baseline"]["normalized_joint_nll"] for row in valid]
        des = [row["history_minus_baseline"]["normalized_energy_score"] for row in valid]
        planned = stop_cycle - start_cycle
        status = "complete" if len(valid) == planned else ("partial_descriptive_valid_subset" if valid else "unsupported_no_origins")
        summary = {
            "status": status, "planned_cycle_count": planned, "matched_cycle_denominator": len(valid),
            "nll_improvement_count": sum(value < 0.0 for value in dnll),
            "es_improvement_count": sum(value < 0.0 for value in des),
            "nll_improvement_denominator": len(valid), "es_improvement_denominator": len(valid),
            "equal_cycle_mean_history_minus_baseline_nll": float(np.mean(dnll)) if valid else None,
            "median_cycle_history_minus_baseline_nll": float(np.median(dnll)) if valid else None,
            "equal_cycle_mean_history_minus_baseline_es": float(np.mean(des)) if valid else None,
            "median_cycle_history_minus_baseline_es": float(np.median(des)) if valid else None,
        }
        paired[subset] = {"cycles": cycle_rows, "summary": summary}

        groups: dict[str, Any] = {}
        for group in ("baseline", "history"):
            cells: list[dict[str, Any]] = []
            for cycle in range(start_cycle, stop_cycle):
                for quadrant in range(4):
                    mask = (cycle_ids == cycle) & (quadrants == quadrant)
                    if subset == "within_cycle_targets":
                        mask &= ends <= edges[cycle + 1]
                    count = int(mask.sum())
                    cells.append({
                        "cycle": cycle, "quadrant": quadrant + 1, "origin_count": count,
                        "status": "ok" if count else "unsupported_no_origins",
                        "metrics": _metric_means(scores[group], mask) if count else None,
                    })
            quadrant_summary = []
            for quadrant in range(1, 5):
                available = [cell for cell in cells if cell["quadrant"] == quadrant and cell["status"] == "ok"]
                if not available:
                    quadrant_summary.append({"quadrant": quadrant, "status": "unsupported_no_origins",
                                             "available_cycle_count": 0, "equal_cycle_metrics": None})
                    continue
                crps = np.mean([cell["metrics"]["mean_normalized_marginal_crps_by_component"] for cell in available], axis=0)
                quadrant_summary.append({
                    "quadrant": quadrant, "status": "ok", "available_cycle_count": len(available),
                    "available_cycles": [cell["cycle"] for cell in available],
                    "equal_cycle_metrics": {
                        "mean_normalized_joint_nll": float(np.mean([cell["metrics"]["mean_normalized_joint_nll"] for cell in available])),
                        "mean_normalized_energy_score": float(np.mean([cell["metrics"]["mean_normalized_energy_score"] for cell in available])),
                        "mean_normalized_marginal_crps_by_component": crps.tolist(),
                    },
                })
            groups[group] = {"cycle_quadrant_cells": cells, "equal_cycle_quadrant_summary": quadrant_summary}
        phase_rows[subset] = groups
    return paired, phase_rows, cycle_ids, quadrants + 1


def _record_cycle_summary(fold_reports: Mapping[str, Mapping[str, Any]], folds: Sequence[Mapping[str, Any]], subset: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    planned = 0
    all_complete = True
    for fold in folds:
        fold_id = str(fold["id"])
        horizon = fold_reports[fold_id]
        cycle_start, cycle_stop = map(int, fold["final"]["test_cycles"])
        planned += cycle_stop - cycle_start
        source_rows = horizon["paired"][subset]["cycles"]
        rows.extend({**row, "fold_id": fold_id} for row in source_rows)
        all_complete &= all(row["status"] == "ok" for row in source_rows)
    valid = [row for row in rows if row["status"] == "ok"]
    dnll = [float(row["history_minus_baseline"]["normalized_joint_nll"]) for row in valid]
    des = [float(row["history_minus_baseline"]["normalized_energy_score"]) for row in valid]
    full = all_complete and len(valid) == planned
    status = "complete" if full else ("partial_not_estimable" if valid else "not_estimable")
    descriptive = {
        "status": "descriptive_valid_subset" if valid and not full else ("complete" if full else "not_estimable"),
        "matched_cycle_denominator": len(valid),
        "equal_cycle_mean_history_minus_baseline_nll": float(np.mean(dnll)) if valid else None,
        "median_cycle_history_minus_baseline_nll": float(np.median(dnll)) if valid else None,
        "equal_cycle_mean_history_minus_baseline_es": float(np.mean(des)) if valid else None,
        "median_cycle_history_minus_baseline_es": float(np.median(des)) if valid else None,
        "nll_improvement_count": int(sum(value < 0.0 for value in dnll)), "nll_improvement_denominator": len(valid),
        "es_improvement_count": int(sum(value < 0.0 for value in des)), "es_improvement_denominator": len(valid),
    }
    selected = ("matched_cycle_denominator", "equal_cycle_mean_history_minus_baseline_nll",
                "median_cycle_history_minus_baseline_nll", "equal_cycle_mean_history_minus_baseline_es",
                "median_cycle_history_minus_baseline_es", "nll_improvement_count", "nll_improvement_denominator",
                "es_improvement_count", "es_improvement_denominator")
    primary = {key: descriptive[key] if full else None for key in selected}
    return {"status": status, "primary_summary": primary, "valid_subset_summary": descriptive,
            "planned_cycle_count": planned, "actual_matched_cycle_denominator": len(valid), "cycle_statuses": rows}


def _record_phase_summary(fold_reports: Mapping[str, Mapping[str, Any]], folds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for subset in ("all_origins", "within_cycle_targets"):
        result[subset] = {}
        for group in ("baseline", "history"):
            cells = []
            for fold in folds:
                fold_id = str(fold["id"])
                rows = fold_reports[fold_id]["phase"][subset][group]["cycle_quadrant_cells"]
                cells.extend({**cell, "fold_id": fold_id} for cell in rows)
            quadrants = []
            for quadrant in range(1, 5):
                available = [cell for cell in cells if cell["quadrant"] == quadrant and cell["status"] == "ok"]
                missing = [cell for cell in cells if cell["quadrant"] == quadrant and cell["status"] != "ok"]
                if not available:
                    quadrants.append({"quadrant": quadrant,
                                      "status": "unsupported_no_origins" if not missing else "not_estimable_or_unsupported",
                                      "available_cycle_cell_count": 0, "missing_cycle_cells": missing,
                                      "equal_cycle_cell_metrics": None})
                else:
                    crps = np.mean([cell["metrics"]["mean_normalized_marginal_crps_by_component"] for cell in available], axis=0)
                    quadrants.append({
                        "quadrant": quadrant,
                        "status": "complete" if not missing else "partial_descriptive_valid_subset",
                        "available_cycle_cell_count": len(available),
                        "available_cycles": [cell["cycle"] for cell in available],
                        "missing_cycle_cells": missing,
                        "equal_cycle_cell_metrics": {
                            "mean_normalized_joint_nll": float(np.mean([cell["metrics"]["mean_normalized_joint_nll"] for cell in available])),
                            "mean_normalized_energy_score": float(np.mean([cell["metrics"]["mean_normalized_energy_score"] for cell in available])),
                            "mean_normalized_marginal_crps_by_component": crps.tolist(),
                        },
                    })
            result[subset][group] = {"cycle_quadrant_cells": cells, "equal_cycle_quadrant_summary": quadrants}
    return result


def _replay_horizon(
    audit: ComparisonLog, sample_id: str, fold: Mapping[str, Any], horizon_name: str,
    horizon: int, record: Mapping[str, Any], y: np.ndarray, u_nom: np.ndarray,
    labels: Sequence[str], edges: np.ndarray, artifact_path: Path, horizon_summary: Mapping[str, Any],
) -> dict[str, Any]:
    fold_id = str(fold["id"])
    with np.load(artifact_path, allow_pickle=False) as archive:
        saved = {key: archive[key] for key in archive.files}
    first = float(record["analysis_phase_first_frame_manifest_rounded"])
    half = float(record["analysis_phase_half_period_frames_manifest_rounded"])
    lags = [int(math.floor(float(record["rate_hz_exact"]) * seconds + 0.5)) for seconds in LAGS_SECONDS]
    lag_max = max(lags)

    def compare(key: str, expected: Any) -> None:
        audit.array(f"sample{sample_id}/{fold_id}/{horizon_name}/{key}", saved[key], expected)

    stage_inner = fold["inner"]
    inner_ranges = [stage_inner["coefficient_fit_cycles"], stage_inner["calibration_cycles"], stage_inner["validation_cycles"]]
    inner_parts = [_legal_origins(edges, pair, horizon, lag_max) for pair in inner_ranges]
    inner_counts = [len(part) for part in inner_parts]
    inner_origins = np.concatenate(inner_parts)
    audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/inner_support",
               horizon_summary.get("inner_support"), {
                   "cycle_ranges": [list(pair) for pair in inner_ranges],
                   "origin_counts_fit_calibration_validation": inner_counts,
                   "fit_block_frame_range": [
                       int(edges[0]), int(edges[int(stage_inner["coefficient_fit_cycles"][1])])
                   ],
               })
    inner_fit_n, inner_cal_n = inner_counts[:2]
    inner_stop = int(edges[int(stage_inner["coefficient_fit_cycles"][1])])
    inner_mean, inner_scale, inner_cov, inner_values, inner_vectors = _pca_fit(y[int(edges[0]):inner_stop])
    inner_components = saved["inner_pca_components"]
    compare("inner_pca_mean", inner_mean)
    compare("inner_pca_scale", inner_scale)
    compare("inner_pca_eigenvalues", inner_values)
    _expect(bool(np.all(inner_values > 1e-12)), f"sample{sample_id}/{fold_id}/{horizon_name}: inner PCA rank threshold failed")
    audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/inner_nonconstant_channels",
               horizon_summary["pca"].get("inner_nonconstant_channel_count"),
               int(np.count_nonzero(np.std(y[int(edges[0]):inner_stop], axis=0, ddof=0) >= 1e-6)))
    audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/literal_channel_labels",
               horizon_summary["pca"].get("literal_channel_labels"), list(labels))
    audit.array(f"sample{sample_id}/{fold_id}/{horizon_name}/inner_pca_components_orthonormality",
                inner_components.T @ inner_components, np.eye(PC_DIM))
    audit.array(f"sample{sample_id}/{fold_id}/{horizon_name}/inner_pca_saved_basis_eigen_equation",
                inner_cov @ inner_components, inner_components * saved["inner_pca_eigenvalues"][None, :])
    for column in range(PC_DIM):
        pivot = int(np.argmax(np.abs(inner_components[:, column])))
        audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/inner_pca_sign_{column}",
                   bool(inner_components[pivot, column] >= 0.0), True)
    inner_scores = _project(y, inner_mean, inner_scale, inner_components)
    inner_target_raw = _window_targets(inner_scores, inner_origins, horizon)
    inner_targets_mean, inner_targets_scale = _scale(inner_target_raw, inner_fit_n, target=True)
    inner_target_norm = (inner_target_raw - inner_targets_mean) / inner_targets_scale
    inner_x = _features(y, inner_scores, u_nom, inner_origins, lags, first, half)
    compare("inner_origins", inner_origins)
    compare("inner_targets_raw", inner_target_raw)
    compare("inner_targets_normalized", inner_target_norm)
    compare("inner_fit_rows", np.arange(inner_fit_n, dtype=np.int64))
    compare("inner_calibration_rows", np.arange(inner_fit_n, inner_fit_n + inner_cal_n, dtype=np.int64))
    compare("inner_validation_rows", np.arange(inner_fit_n + inner_cal_n, len(inner_origins), dtype=np.int64))
    compare("inner_target_mean", inner_targets_mean)
    compare("inner_target_scale", inner_targets_scale)
    for group in ("baseline", "history"):
        compare(f"inner_{group}_features_raw", inner_x[group])

    stage_final = fold["final"]
    final_ranges = [stage_final["coefficient_fit_cycles"], stage_final["calibration_cycles"], stage_final["test_cycles"]]
    final_parts = [_legal_origins(edges, pair, horizon, lag_max) for pair in final_ranges]
    final_counts = [len(part) for part in final_parts]
    audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/final_support",
               horizon_summary.get("final_support"), {
                   "cycle_ranges": [list(pair) for pair in final_ranges],
                   "origin_counts_fit_calibration_test": final_counts,
                   "fit_block_frame_range": [
                       int(edges[0]), int(edges[int(stage_final["coefficient_fit_cycles"][1])])
                   ],
                   "test_cycle_count": int(stage_final["test_cycles"][1] - stage_final["test_cycles"][0]),
                   "test_origin_count": int(final_counts[2]),
               })
    final_origins = np.concatenate(final_parts)
    final_fit_n, final_cal_n = final_counts[:2]
    final_stop = int(edges[int(stage_final["coefficient_fit_cycles"][1])])
    final_mean, final_scale, final_cov, final_values, final_vectors = _pca_fit(y[int(edges[0]):final_stop])
    final_components = saved["final_pca_components"]
    compare("final_pca_mean", final_mean)
    compare("final_pca_scale", final_scale)
    compare("final_pca_eigenvalues", final_values)
    _expect(bool(np.all(final_values > 1e-12)), f"sample{sample_id}/{fold_id}/{horizon_name}: final PCA rank threshold failed")
    audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/final_nonconstant_channels",
               horizon_summary["pca"].get("final_nonconstant_channel_count"),
               int(np.count_nonzero(np.std(y[int(edges[0]):final_stop], axis=0, ddof=0) >= 1e-6)))
    audit.array(f"sample{sample_id}/{fold_id}/{horizon_name}/final_pca_components_orthonormality",
                final_components.T @ final_components, np.eye(PC_DIM))
    audit.array(f"sample{sample_id}/{fold_id}/{horizon_name}/final_pca_saved_basis_eigen_equation",
                final_cov @ final_components, final_components * saved["final_pca_eigenvalues"][None, :])
    for column in range(PC_DIM):
        pivot = int(np.argmax(np.abs(final_components[:, column])))
        audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/final_pca_sign_{column}",
                   bool(final_components[pivot, column] >= 0.0), True)
    final_scores = _project(y, final_mean, final_scale, final_components)
    final_target_raw = _window_targets(final_scores, final_origins, horizon)
    target_mean, target_scale = _scale(final_target_raw, final_fit_n, target=True)
    final_targets_norm = (final_target_raw - target_mean) / target_scale
    final_x = _features(y, final_scores, u_nom, final_origins, lags, first, half)
    test_start = final_fit_n + final_cal_n
    test_origins = final_origins[test_start:]
    test_targets_raw = final_target_raw[test_start:]
    test_targets_norm = final_targets_norm[test_start:]
    compare("final_origins", final_origins)
    compare("final_targets_raw", final_target_raw)
    compare("final_targets_normalized", final_targets_norm)
    compare("final_fit_rows", np.arange(final_fit_n, dtype=np.int64))
    compare("final_calibration_rows", np.arange(final_fit_n, final_fit_n + final_cal_n, dtype=np.int64))
    compare("test_rows", np.arange(test_start, len(final_origins), dtype=np.int64))
    compare("test_origins", test_origins)
    compare("test_target_end_exclusive", test_origins + horizon + 1)
    compare("test_targets_raw", test_targets_raw)
    compare("test_targets_normalized", test_targets_norm)
    compare("final_target_mean", target_mean)
    compare("final_target_scale", target_scale)
    for group in ("baseline", "history"):
        compare(f"final_{group}_features_raw", final_x[group])

    selection: dict[str, dict[str, Any]] = {}
    inner_validation_start = inner_fit_n + inner_cal_n
    for group in ("baseline", "history"):
        raw_x = inner_x[group]
        x_mean, x_scale = _scale(raw_x, inner_fit_n)
        standardized = (raw_x - x_mean) / x_scale
        audit.array(f"sample{sample_id}/{fold_id}/{horizon_name}/inner_{group}_feature_dim",
                    np.array([raw_x.shape[1]]), np.array([y.shape[1] + (9 if group == "baseline" else 24)]))
        candidate_rows: list[dict[str, Any]] = []
        for number, regularization in enumerate(LAMBDA_GRID, start=1):
            prefix = f"inner_{group}_candidate_{number:02d}_"
            compare(prefix + "feature_mean", x_mean)
            compare(prefix + "feature_scale", x_scale)
            try:
                intercept, coefficient = _ridge(standardized[:inner_fit_n], inner_target_norm[:inner_fit_n], regularization)
            except np.linalg.LinAlgError as error:
                candidate_rows.append({"lambda": regularization, "status": "failed_linear_solve", "validation_nll": None})
                continue
            cal_mean = intercept + standardized[inner_fit_n:inner_validation_start] @ coefficient
            cal_residual = inner_target_norm[inner_fit_n:inner_validation_start] - cal_mean
            sample_cov, candidate_cov, candidate_lower = _covariance(cal_residual)
            val_mean = intercept + standardized[inner_validation_start:] @ coefficient
            losses = _nll(inner_target_norm[inner_validation_start:], val_mean, candidate_lower)
            loss = float(losses.mean())
            candidate_rows.append({"lambda": regularization, "status": "ok", "validation_nll": loss})
            compare(prefix + "intercept", intercept)
            compare(prefix + "coefficients", coefficient)
            compare(prefix + "calibration_residuals", cal_residual)
            compare(prefix + "calibration_sample_covariance", sample_cov)
            compare(prefix + "calibration_covariance", candidate_cov)
            compare(prefix + "calibration_cholesky", candidate_lower)
            compare(prefix + "validation_mean", val_mean)
        actual_candidates = horizon_summary["models"][group]["candidate_selection"]["candidates"]
        _expect(len(actual_candidates) == len(candidate_rows) == len(LAMBDA_GRID),
                f"sample{sample_id}/{fold_id}/{horizon_name}/{group}: ridge candidate count differs")
        for number, (actual_candidate, expected_candidate) in enumerate(
            zip(horizon_summary["models"][group]["candidate_selection"]["candidates"], candidate_rows), start=1
        ):
            audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/{group}/candidate_{number:02d}_status",
                       actual_candidate.get("status"), expected_candidate["status"])
            audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/{group}/candidate_{number:02d}_validation_nll",
                       actual_candidate.get("validation_nll"), expected_candidate["validation_nll"])
        valid = [row for row in candidate_rows if row["status"] == "ok"]
        if not valid:
            raise ReplayInputError(f"sample{sample_id}/{fold_id}/{horizon_name}/{group}: no ridge candidate solved")
        chosen = min(valid, key=lambda row: (row["validation_nll"], -row["lambda"]))
        selection[group] = {"lambda": chosen["lambda"], "candidates": candidate_rows}
        actual_selection = horizon_summary["models"][group]["candidate_selection"]
        audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/{group}/selected_lambda",
                   actual_selection.get("selected_lambda"), chosen["lambda"])
        audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/{group}/selected_validation_nll",
                   actual_selection.get("selected_validation_nll"), chosen["validation_nll"])
    for group in ("baseline", "history"):
        audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/{group}/final_selected_lambda",
                   horizon_summary["models"][group].get("selected_lambda"), selection[group]["lambda"])
        expected_dim = y.shape[1] + (9 if group == "baseline" else 24)
        audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/{group}/reported_feature_count",
                   horizon_summary["models"][group].get("feature_count"), expected_dim)
        model = horizon_summary["models"][group]
        audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/{group}/coefficient_fit_origin_count",
                   model.get("coefficient_fit_origin_count"), final_fit_n)
        audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/{group}/calibration_origin_count",
                   model.get("calibration_origin_count"), final_cal_n)
        audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/{group}/test_origin_count",
                   model.get("test_origin_count"), final_counts[2])

    seed = 20261112 + int(sample_id) * 10000 + int(fold["index_one_based"]) * 100 + (1 if horizon_name == "H10" else 2)
    expected_normals = np.random.Generator(np.random.PCG64(seed)).standard_normal((DRAW_COUNT, TARGET_DIM))
    compare("common_standard_normals", expected_normals)
    score_by_group: dict[str, dict[str, np.ndarray]] = {}
    for group in ("baseline", "history"):
        raw_x = final_x[group]
        feature_mean, feature_scale = _scale(raw_x, final_fit_n)
        standardized = (raw_x - feature_mean) / feature_scale
        intercept, coefficient = _ridge(standardized[:final_fit_n], final_targets_norm[:final_fit_n], selection[group]["lambda"])
        cal_stop = final_fit_n + final_cal_n
        calibration_prediction = intercept + standardized[final_fit_n:cal_stop] @ coefficient
        calibration_residual = final_targets_norm[final_fit_n:cal_stop] - calibration_prediction
        sample_cov, covariance, lower = _covariance(calibration_residual)
        test_prediction = intercept + standardized[test_start:] @ coefficient
        raw_prediction = test_prediction * target_scale[None, :] + target_mean[None, :]
        calibration_diagnostics = horizon_summary["models"][group]["calibration"]
        diagnostic_prefix = f"sample{sample_id}/{fold_id}/{horizon_name}/{group}/calibration_diagnostics"
        audit.array(diagnostic_prefix + "/calibration_prediction_mean_normalized",
                    calibration_diagnostics.get("calibration_prediction_mean_normalized"),
                    np.mean(calibration_prediction, axis=0))
        residual_mean = np.mean(calibration_residual, axis=0)
        audit.array(diagnostic_prefix + "/calibration_residual_mean_before_centering_normalized",
                    calibration_diagnostics.get("calibration_residual_mean_before_centering_normalized"),
                    residual_mean)
        audit.array(diagnostic_prefix + "/residual_mean_normalized",
                    calibration_diagnostics.get("residual_mean_normalized"), residual_mean)
        audit.array(diagnostic_prefix + "/sample_covariance_normalized",
                    calibration_diagnostics.get("sample_covariance_normalized"), sample_cov)
        audit.array(diagnostic_prefix + "/regularized_covariance_normalized",
                    calibration_diagnostics.get("regularized_covariance_normalized"), covariance)
        audit.array(diagnostic_prefix + "/cholesky_diagonal",
                    calibration_diagnostics.get("cholesky_diagonal"), np.diag(lower))
        symmetry_tolerance = 100.0 * np.finfo(np.float64).eps * max(1.0, float(np.linalg.norm(covariance, ord="fro")))
        audit.tree(diagnostic_prefix + "/symmetry_tolerance",
                   calibration_diagnostics.get("symmetry_tolerance"), symmetry_tolerance)
        
        compare(f"final_{group}_feature_mean", feature_mean)
        compare(f"final_{group}_feature_scale", feature_scale)
        compare(f"final_{group}_intercept", intercept)
        compare(f"final_{group}_coefficients", coefficient)
        compare(f"final_{group}_covariance_sample", sample_cov)
        compare(f"final_{group}_covariance", covariance)
        compare(f"final_{group}_covariance_cholesky", lower)
        compare(f"final_{group}_calibration_targets_normalized", final_targets_norm[final_fit_n:cal_stop])
        compare(f"final_{group}_calibration_predictions_normalized", calibration_prediction)
        compare(f"final_{group}_calibration_residuals_normalized", calibration_residual)
        compare(f"final_{group}_test_features_raw", raw_x[test_start:])
        compare(f"final_{group}_test_predictions_normalized", test_prediction)
        compare(f"final_{group}_test_predictions_raw", raw_prediction)
        expected_scores = _score_rows(test_targets_norm, test_prediction, covariance, lower,
                                      expected_normals, target_mean, target_scale)
        score_by_group[group] = expected_scores
        for metric, values in expected_scores.items():
            compare(f"test_{group}_{metric}", values)
        audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/{group}/test_metrics",
                   horizon_summary["models"][group]["test_metrics"], _metric_means(expected_scores))

    ends = test_origins + horizon + 1
    paired, phase, cycle_ids, quadrant_ids = _cycle_phase_reports(
        test_origins, ends, edges, stage_final["test_cycles"], score_by_group, first, half
    )
    compare("test_cycle_ids", cycle_ids)
    compare("test_phase_quadrants_one_based", quadrant_ids)
    audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/paired_cycle_reporting",
               horizon_summary["paired_cycle_reporting"], paired)
    audit.tree(f"sample{sample_id}/{fold_id}/{horizon_name}/neutral_phase_reporting",
               horizon_summary["neutral_phase_reporting"], phase)
    candidate_status_counts = {
        group: {
            status: sum(row["status"] == status for row in selection[group]["candidates"])
            for status in ("ok", "failed_linear_solve")
        }
        for group in ("baseline", "history")
    }
    cycle_status_counts = {
        subset: {
            status: sum(row["status"] == status for row in paired[subset]["cycles"])
            for status in ("ok", "unsupported_no_origins")
        }
        for subset in ("all_origins", "within_cycle_targets")
    }
    phase_status_counts = {
        subset: {
            group: {
                status: sum(
                    cell["status"] == status
                    for cell in phase[subset][group]["cycle_quadrant_cells"]
                )
                for status in ("ok", "unsupported_no_origins")
            }
            for group in ("baseline", "history")
        }
        for subset in ("all_origins", "within_cycle_targets")
    }
    support = {
        "inner_origins_by_partition": dict(zip(("coefficient_fit", "calibration", "validation"), inner_counts)),
        "final_origins_by_partition": dict(zip(("coefficient_fit", "calibration", "test"), final_counts)),
        "planned_test_cycle_count": int(stage_final["test_cycles"][1] - stage_final["test_cycles"][0]),
        "candidate_status_counts_by_group": candidate_status_counts,
        "paired_cycle_status_counts_by_subset": cycle_status_counts,
        "phase_cell_status_counts_by_subset_and_group": phase_status_counts,
    }
    return {"paired": paired, "phase": phase, "support": support}


def verify_both_runs(
    protocol_path: str | Path,
    approval_path: str | Path,
    data_root: str | Path,
    run_dirs: Mapping[str, str | Path],
    *,
    expected_protocol_sha256: str,
    expected_source_hashes: Mapping[str, str],
    expected_source_bundle_sha256: Mapping[str, str],
    expected_preflight_sha256: Mapping[str, str],
    expected_approval_sha256: str,
    expected_candidate_sha256: str,
    expected_test_sha256: str,
    expected_card_sha256: str,
    expected_cli_receipt_sha256: Mapping[str, str],
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> dict[str, Any]:
    """Replay both completed, parent-released records after identity gates.

    All source, preflight, receipt, artifact, and raw-input identities for both
    records are verified before either signal NPY payload is decoded.
    """
    protocol_path, approval_path, data_root = Path(protocol_path), Path(approval_path), Path(data_root)
    protocol, raw_protocol = _json_bytes(protocol_path)
    protocol_sha = hashlib.sha256(raw_protocol).hexdigest()
    _expect(protocol_sha == expected_protocol_sha256, "protocol hash differs from Gate1 pin")
    _expect(set(run_dirs) == {"6", "4"}, "both prescribed run directories (6 and 4) are required")
    for mapping, name in (
        (expected_source_bundle_sha256, "source-bundle"),
        (expected_preflight_sha256, "preflight"),
        (expected_cli_receipt_sha256, "CLI-receipt"),
    ):
        _expect(set(mapping) == {"6", "4"}, f"both {name} hashes are required")
    _expect(set(protocol["records"]) >= {"6", "4"}, "protocol lacks one of the frozen records")
    _expect(set(expected_source_hashes) == {"pattern_window_core.py", "run_pattern_window.py"},
            "expected current implementation hashes must include core and runner only")
    code_root = protocol_path.parent
    _expect(approval_path.resolve() == (code_root / "gate1_approval.json").resolve(),
            "approval path differs from the authorized runtime binding")
    for name, digest in expected_source_hashes.items():
        _expect(_sha256(code_root / name) == digest, f"current implementation hash differs for {name}")
    approval_report = _verify_gate1_approval(
        approval_path, protocol_path, protocol_sha, expected_source_hashes,
        expected_source_bundle_sha256, expected_preflight_sha256,
        expected_approval_sha256, expected_candidate_sha256,
        expected_test_sha256, expected_card_sha256,
    )

    prepared = {}
    for sample_id in ("6", "4"):
        prepared[sample_id] = _prepare_record(
            sample_id, protocol, protocol_sha, data_root, Path(run_dirs[sample_id]),
            expected_source_hashes, expected_source_bundle_sha256[sample_id],
            expected_preflight_sha256[sample_id], expected_approval_sha256,
            expected_cli_receipt_sha256[sample_id],
        )

    audit = ComparisonLog(rtol, atol)
    reports: dict[str, Any] = {}
    for sample_id in ("6", "4"):
        bundle = prepared[sample_id]
        record = bundle["record"]
        paths = bundle["paths"]
        signal = np.load(paths["signal"], allow_pickle=False)
        stimulus = np.load(paths["stimulus"], allow_pickle=False)
        _expect(list(signal.shape) == record["signal_shape_channel_first"], f"sample{sample_id}: signal shape differs")
        _expect(str(signal.dtype) == record["signal_dtype"], f"sample{sample_id}: signal dtype differs")
        _expect(list(stimulus.shape) == record["stimulus_shape"], f"sample{sample_id}: stored input shape differs")
        _expect(str(stimulus.dtype) == record["stimulus_dtype"], f"sample{sample_id}: stored input dtype differs")
        y = np.asarray(signal.T, dtype=np.float64)
        u_nom = np.asarray(stimulus[0], dtype=np.float64)
        labels = paths["labels"].read_text(encoding="utf-8").splitlines()
        _expect(len(labels) == int(record["channels"]) and len(set(labels)) == len(labels),
                f"sample{sample_id}: literal channel labels do not match")
        edges = np.asarray(record["cycle_edges_frame"], dtype=np.int64)
        first = float(record["analysis_phase_first_frame_manifest_rounded"])
        half = float(record["analysis_phase_half_period_frames_manifest_rounded"])
        cycle_count = int(math.floor((int(record["frames"]) - first) / (2.0 * half)))
        derived_edges = np.asarray([math.floor(first + 2 * k * half) for k in range(cycle_count + 1)], dtype=np.int64)
        audit.array(f"sample{sample_id}/cycle_edges", edges, derived_edges)
        results = bundle["results"]
        horizon_map = {item["name"]: int(item["expected_frames"][sample_id]) for item in protocol["horizons"]}
        audit.tree(f"sample{sample_id}/horizon_frame_map", results.get("horizons"), horizon_map)
        expected_artifact_keys = {
            f"outer_{int(fold['index_one_based'])}/{horizon_name}"
            for fold in protocol["chronology"]["outer_folds"]
            for horizon_name in horizon_map
        }
        _expect(set(results.get("artifact_index", {})) == expected_artifact_keys,
                f"sample{sample_id}: artifact set differs from the planned two-fold/two-horizon design")
        folds = protocol["chronology"]["outer_folds"]
        contrast_expected: dict[str, Any] = {}
        phase_expected: dict[str, Any] = {}
        support_by_horizon: dict[str, Any] = {}
        for horizon_name, horizon in horizon_map.items():
            fold_reports: dict[str, Any] = {}
            for fold in folds:
                fold_id = str(fold["id"])
                summary = results["folds"][fold_id]["horizons"][horizon_name]
                _expect(summary.get("status") == "ok", f"sample{sample_id}/{fold_id}/{horizon_name}: horizon not successful")
                key = f"outer_{int(fold['index_one_based'])}/{horizon_name}"
                index = results["artifact_index"].get(key)
                _expect(isinstance(index, dict), f"sample{sample_id}/{key}: artifact index entry missing")
                archive_path = Path(run_dirs[sample_id]) / index["path"]
                with np.load(archive_path, allow_pickle=False) as check_archive:
                    audit.tree(f"sample{sample_id}/{key}/array_names", index["array_names"], sorted(check_archive.files))
                fold_reports[fold_id] = _replay_horizon(
                    audit, sample_id, fold, horizon_name, horizon, record, y, u_nom, labels, edges,
                    archive_path, summary,
                )
            support_by_horizon[horizon_name] = {
                str(fold["id"]): fold_reports[str(fold["id"])]["support"] for fold in folds
            }
            contrast_expected[horizon_name] = {
                subset: _record_cycle_summary(fold_reports, folds, subset)
                for subset in ("all_origins", "within_cycle_targets")
            }
            phase_expected[horizon_name] = _record_phase_summary(fold_reports, folds)
        audit.tree(f"sample{sample_id}/contrast_summaries", results["contrast_summaries"], contrast_expected)
        audit.tree(f"sample{sample_id}/neutral_phase_diagnostics", results["neutral_phase_diagnostics"], phase_expected)
        launch = bundle["cli_receipt"]
        reports[sample_id] = {
            "run_id": bundle["receipt"].get("run_id"),
            "status": results["status"],
            "horizons": horizon_map,
            "artifact_count": len(results.get("artifact_index", {})),
            "artifact_keys": sorted(results.get("artifact_index", {})),
            "source_hashes_at_run": bundle["receipt"].get("source_hashes_at_run"),
            "launch_receipt": {
                "sha256": bundle["cli_receipt_sha256"],
                "program": launch.get("program"),
                "argv": launch.get("argv"),
                "release_path_override": launch.get("release_path_override"),
                "approval_sha256": launch.get("approval_sha256"),
                "python_exit_code": launch.get("python_exit_code"),
                "stderr_bytes": len(launch.get("stderr", "").encode("utf-8")),
                "environment": launch.get("environment"),
            },
            "support_counts_by_horizon_and_fold": support_by_horizon,
            "output_directory": str(Path(run_dirs[sample_id])),
        }
    return {
        "schema": "toyoshima_pattern_window_gate2_reference_v1",
        "approval_binding": {
            "approval_sha256": approval_report["approval_sha256"],
            "original_candidate_sha256": expected_candidate_sha256,
            "technical_review_sha256": approval_report["review_sha256"],
            "runner_and_core_sha256": dict(expected_source_hashes),
            "approval_path": str(approval_path),
            "release_path_override": "gate1_approval.json",
            "recorded_launcher_evidence_boundary": (
                "CLI receipts bind program name, argv, approval path/hash, environment, and exit status; "
                "frozen runner/core hashes match Gate1. The receipts do not contain launcher-wrapper source "
                "or before/after module-global snapshots, so no stronger process-state claim is made."
            ),
        },
        "records": reports,
        **audit.report(),
    }


def main() -> int:
    round_root = Path(__file__).resolve().parents[1]
    repo_root = Path(__file__).resolve().parents[3]
    expected_source_hashes = {
        "pattern_window_core.py": "4b234a4d331078340c2e31384f34118deaeaf8beff33f42eb82a7d90efa826bd",
        "run_pattern_window.py": "852cac618e991995b795ed237e781a20754099202b2b6f5743dc0d1709df12e5",
    }
    expected_bundle_hashes = {
        "6": "cb9206470f18600a87d4c0517a79f67b1773ad2436248e82222b11ca97ab89bd",
        "4": "8961aa8c7a157e5c0b42c24d5d91c96cc1201abe9ae6a2342914089fda87c016",
    }
    expected_preflight_hashes = {
        "6": "8da2a53be57037ec62f2a66892be8eed979b48c2457efaf0796a02f2bb287941",
        "4": "b2929ac4d55e4a1fa451ebf0ec3fd58d635c1c6936dcb91faee081f38a9e98c3",
    }
    expected_cli_hashes = {
        "6": "b1b6d07ffdab669a78f5fe17925eee29e7224343b17867a011798d486254df2c",
        "4": "d4472f33a237783ecce2238f6b8edbc39534b4ec526cb0e9e02857f4899961a4",
    }
    command = ".venv/bin/python experiments/toyoshima_pattern_window_round/review/gate2_reference.py"
    output_path = round_root / "review" / "gate2_numerical_review.json"
    try:
        report = verify_both_runs(
            round_root / "protocol.json",
            round_root / "gate1_approval.json",
            repo_root.parent / "data_ladder" / "c_elegans_salt",
            {
                "6": round_root / "runs" / "record6_pattern_window",
                "4": round_root / "runs" / "record4_pattern_window",
            },
            expected_protocol_sha256="751d0cede9b54f2560377be77a8a91ae8b1cb335b1c425a73e6ff440063be735",
            expected_source_hashes=expected_source_hashes,
            expected_source_bundle_sha256=expected_bundle_hashes,
            expected_preflight_sha256=expected_preflight_hashes,
            expected_approval_sha256="5d65735eadfe3a7b0bdc184666385bd7fac45b39b45228589f26ae90709d45a7",
            expected_candidate_sha256="47123e310d2d8ab18791dd4aef9ed868275bf0b5dfed7a489b889208c71ab206",
            expected_test_sha256="853782749b3674553a53442c76a9e04dc11d4bba074857b8ea8d5a77c39c5bd2",
            expected_card_sha256="040d87585e9eba035abe3e18a310a50c573a56a7312addde6477add1a1f55277",
            expected_cli_receipt_sha256=expected_cli_hashes,
        )
        exit_code = 0 if report["status"] == "pass" else 1
    except Exception as error:
        report = {
            "schema": "toyoshima_pattern_window_gate2_reference_v1",
            "status": "error",
            "failure_count": 1,
            "failures": [f"{type(error).__name__}: {error}"],
        }
        exit_code = 1

    checks = report.get("checks", [])
    numeric_errors = [
        float(item["max_abs_error"])
        for item in checks
        if isinstance(item.get("max_abs_error"), (int, float))
        and math.isfinite(float(item["max_abs_error"]))
    ]
    support = [
        cell
        for record in report.get("records", {}).values()
        for horizon in record.get("support_counts_by_horizon_and_fold", {}).values()
        for cell in horizon.values()
    ]
    candidate_totals = {
        status: sum(
            counts.get(status, 0)
            for cell in support
            for group_counts in cell["candidate_status_counts_by_group"].values()
            for counts in (group_counts,)
        )
        for status in ("ok", "failed_linear_solve")
    }
    report["reference_execution"] = {
        "command": command,
        "python_exit_code": exit_code,
        "raw_neural_replay_records": list(report.get("records", {})),
        "artifact_bundle_count": sum(record.get("artifact_count", 0) for record in report.get("records", {}).values()),
        "fold_horizon_support_cells": len(support),
        "ridge_candidate_status_totals": candidate_totals,
        "comparison_check_count": report.get("check_count", 0),
        "numeric_array_comparison_count": len(numeric_errors),
        "numeric_failure_count": sum(not item.get("ok", False) for item in checks),
        "maximum_absolute_numeric_error": max(numeric_errors) if numeric_errors else None,
        "tolerances": {"rtol": DEFAULT_RTOL, "atol": DEFAULT_ATOL},
    }
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report.get("status"),
        "python_exit_code": exit_code,
        "comparison_check_count": report.get("check_count", 0),
        "failure_count": report.get("failure_count", 0),
        "maximum_absolute_numeric_error": report["reference_execution"]["maximum_absolute_numeric_error"],
        "report_path": str(output_path),
    }, sort_keys=True, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
