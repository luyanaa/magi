#!/usr/bin/env python3
"""Independent numerical replay of the frozen H_shape execution.

The expected side does not import the H_shape producer or H_mean producer.
It shares only the frozen prior data/runner/background code for whole-file
input verification, window geometry, the G operator, and X_b/d construction.
Pure-P parameters are read-only serialized cache inputs; this script never fits
P or H_shape models and never writes outside its own review capture.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CARD = ROOT / "experiments" / "toyoshima_residual_cards"
OLD = ROOT / "experiments" / "toyoshima_mode_transition_round"
REVIEW = CARD / "review"
CAPTURE = REVIEW / "gate4_shape_replay.json"
P_CACHE = CARD / "cache" / "fits"
OLD_CACHE = OLD / "cache" / "fits"
NEW_SCHEMA = "toyoshima_residual_cards_fit_cache_v1"
LEGACY_SCHEMA = "toyoshima_mode_transition_round_fit_cache_v1"
P_INPUT_IDENTITY = "b6d5cfe7cd179c25a65746dd6fbe93e17bca0da408d8371c2dc0329e592a9536"
P_CODE_IDENTITY = {
    "background.py": "7cf640fc5ef6894a34a20277ddc1eebc2f984d40397e79ad43f6b9ad21a02d56",
    "data.py": "f69988f42bbdfcd7b5d9b6cd1024acd383816e97c94bca9526189b5d4a33b10e",
    "density.py": "000807d2e705fa69031d9ecf6be071b47a923820cc0432c287f137e7ac1a01c4",
    "runner.py": "b8eacb63d0c1273921465a5552cfdde69c7139db90507def3fe0ad87760f69c8",
}
THREAD_KEYS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
)
TOL = {
    "raw_nll2": (1e-9, 1e-10),
    "conditional_mean": (1e-10, 1e-10),
    "scaler_rms": (1e-12, 1e-10),
    "row_weight": (1e-15, 0.0),
    "contrast": (1e-9, 1e-10),
}

# Deliberately import only the frozen prior base; shape/mean producer modules are
# excluded and guarded again before the final capture is emitted.
from experiments.toyoshima_mode_transition_round import (  # noqa: E402
    background as old_background,
    data as old_data,
    runner as old_runner,
)

FORBIDDEN_PREFIXES = (
    "experiments.toyoshima_residual_cards.shape",
    "experiments.toyoshima_residual_cards.mean",
    "experiments.toyoshima_residual_cards.baseline",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def hash_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def json_clean(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return json_clean(value.tolist())
    if isinstance(value, np.generic):
        return json_clean(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): json_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_clean(item) for item in value]
    return value


class Audit:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.metrics: dict[str, dict[str, Any]] = {}

    def flag(self, name: str, ok: bool, **detail: Any) -> None:
        self.checks.append({"check": name, "status": "pass" if ok else "fail",
                            **json_clean(detail)})

    def compare(self, name: str, got: Any, want: Any, *, atol: float,
                rtol: float, key: str | None = None) -> None:
        label = key or name
        entry = self.metrics.setdefault(name, {
            "count": 0, "missing_mismatch": 0, "failures": 0,
            "max_abs_error": 0.0, "max_rel_error": 0.0,
            "max_allowed_error": 0.0, "atol": atol, "rtol": rtol,
            "worst_key": None,
        })
        if got is None or want is None:
            entry["count"] += 1
            if got is not None or want is not None:
                entry["missing_mismatch"] += 1
                entry["failures"] += 1
                entry["worst_key"] = label
            return
        g = np.asarray(got, dtype=np.float64)
        w = np.asarray(want, dtype=np.float64)
        entry["count"] += int(max(g.size, w.size, 1))
        if g.shape != w.shape or not np.isfinite(g).all() or not np.isfinite(w).all():
            entry["failures"] += 1
            entry["missing_mismatch"] += 1
            entry["worst_key"] = label
            return
        if g.size == 0:
            return
        errors = np.abs(g - w)
        allowed = atol + rtol * np.abs(w)
        rel = errors / np.maximum(np.abs(w), np.finfo(np.float64).tiny)
        max_abs = float(np.max(errors))
        max_rel = float(np.max(rel))
        max_allowed = float(np.max(allowed))
        entry["max_abs_error"] = max(float(entry["max_abs_error"]), max_abs)
        entry["max_rel_error"] = max(float(entry["max_rel_error"]), max_rel)
        entry["max_allowed_error"] = max(float(entry["max_allowed_error"]), max_allowed)
        bad = errors > allowed
        if np.any(bad):
            entry["failures"] += int(np.count_nonzero(bad))
            entry["worst_key"] = label

    def finish_metrics(self) -> None:
        for name, entry in sorted(self.metrics.items()):
            self.flag("numeric:" + name, entry["failures"] == 0,
                      **{key: value for key, value in entry.items()
                         if key not in {"atol", "rtol"}},
                      atol=entry["atol"], rtol=entry["rtol"])

    @property
    def failures(self) -> list[dict[str, Any]]:
        return [item for item in self.checks if item["status"] != "pass"]


def logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    peak = np.max(values, axis=axis, keepdims=True)
    result = peak + np.log(np.sum(np.exp(values - peak), axis=axis, keepdims=True))
    return np.squeeze(result, axis=axis)


def gaussian_logpdf_rows(values: np.ndarray, means: np.ndarray,
                         covariance: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    mu = np.asarray(means, dtype=np.float64)
    cov = np.asarray(covariance, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if mu.ndim == 1:
        mu = np.broadcast_to(mu, x.shape)
    if mu.shape != x.shape:
        raise ValueError(f"Gaussian mean shape mismatch: {mu.shape} vs {x.shape}")
    chol = np.linalg.cholesky(cov)
    solved = np.linalg.solve(chol, (x - mu).T).T
    logdet = 2.0 * float(np.log(np.diag(chol)).sum())
    dim = x.shape[1]
    return -0.5 * (dim * math.log(2.0 * math.pi) + logdet
                   + np.sum(solved * solved, axis=1))


def p_model_parts(payload: Mapping[str, Any]) -> dict[str, np.ndarray]:
    model = payload.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("P-cache payload does not contain serialized model parameters")
    return {
        "pi": np.asarray(model["mixture_weights"], dtype=np.float64),
        "joint_mu": np.asarray(model["standardized_joint_means"], dtype=np.float64),
        "joint_cov": np.asarray(model["standardized_joint_covariances"], dtype=np.float64),
        "x_mean": np.asarray(model["input_scaler"]["mean"], dtype=np.float64),
        "x_scale": np.asarray(model["input_scaler"]["scale"], dtype=np.float64),
        "y_mean": np.asarray(model["output_scaler"]["mean"], dtype=np.float64),
        "y_scale": np.asarray(model["output_scaler"]["scale"], dtype=np.float64),
    }


def p_conditional(parts: Mapping[str, np.ndarray], x: np.ndarray,
                  response: np.ndarray) -> dict[str, np.ndarray]:
    """Independent Gaussian conditioning in raw P-response coordinates."""
    X = np.asarray(x, dtype=np.float64)
    E = np.asarray(response, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if E.ndim == 1:
        E = E.reshape(1, -1)
    Xz = (X - parts["x_mean"][None, :]) / parts["x_scale"][None, :]
    Ez = (E - parts["y_mean"][None, :]) / parts["y_scale"][None, :]
    nx, ny = X.shape[1], E.shape[1]
    prior = np.empty((len(X), len(parts["pi"])), dtype=np.float64)
    cond_mu: list[np.ndarray] = []
    cond_cov: list[np.ndarray] = []
    cond_log: list[np.ndarray] = []
    for k, pi in enumerate(parts["pi"]):
        mu = parts["joint_mu"][k]
        cov = parts["joint_cov"][k]
        mux, muy = mu[:nx], mu[nx:]
        cxx = cov[:nx, :nx]
        cxy = cov[:nx, nx:]
        cyy = cov[nx:, nx:]
        gain = np.linalg.solve(cxx, cxy)
        cmu = muy[None, :] + (Xz - mux[None, :]) @ gain
        ccov = cyy - cxy.T @ gain
        ccov = 0.5 * (ccov + ccov.T)
        cond_mu.append(cmu)
        cond_cov.append(ccov)
        prior[:, k] = math.log(float(pi)) + gaussian_logpdf_rows(
            Xz, np.broadcast_to(mux, Xz.shape), cxx)
        cond_log.append(gaussian_logpdf_rows(
            Ez, cmu, ccov))
    log_marginal = logsumexp(prior, axis=1)
    posterior = np.exp(prior - log_marginal[:, None])
    log_density = logsumexp(
        prior - log_marginal[:, None] + np.column_stack(cond_log), axis=1)
    log_density -= float(np.log(parts["y_scale"]).sum())
    raw_mean_z = np.stack(cond_mu, axis=1)
    raw_mean = np.einsum("nk,nky->ny", posterior, raw_mean_z)
    raw_mean = raw_mean * parts["y_scale"][None, :] + parts["y_mean"][None, :]
    return {"log_density": log_density, "nll2": -0.5 * log_density,
            "mean": raw_mean, "posterior": posterior}


def shape_logq(parameters: Mapping[str, Any], features: np.ndarray,
               errors: np.ndarray) -> np.ndarray:
    """Independent K=2 product density q(e|X), including raw RMS Jacobian."""
    x = np.asarray(features, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if e.ndim == 1:
        e = e.reshape(1, -1)
    feature = parameters["feature"]
    xz = (x - np.asarray(feature["mean"], dtype=np.float64)[None, :]) \
        / np.asarray(feature["scale"], dtype=np.float64)[None, :]
    output_scale = np.asarray(parameters["output_scale"], dtype=np.float64)
    ez = e / output_scale[None, :]
    pi = np.asarray(parameters["pi"], dtype=np.float64)
    mux = np.asarray(parameters["mu_x"], dtype=np.float64)
    cxx = np.asarray(parameters["cov_xx"], dtype=np.float64)
    cee = np.asarray(parameters["cov_ee"], dtype=np.float64)
    log_gate = np.column_stack([
        math.log(float(pi[k])) + gaussian_logpdf_rows(
            xz, np.broadcast_to(mux[k], xz.shape), cxx[k])
        for k in range(2)
    ])
    log_weight = log_gate - logsumexp(log_gate, axis=1)[:, None]
    log_error = np.column_stack([
        gaussian_logpdf_rows(ez, np.zeros_like(ez), cee[k])
        for k in range(2)
    ])
    logq = logsumexp(log_weight + log_error, axis=1)
    return logq - float(np.log(output_scale).sum())


def weighted_scaler(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / float(w.sum())
    mean = np.sum(x * w[:, None], axis=0)
    centered = x - mean
    var = np.sum(centered * centered * w[:, None], axis=0)
    constant = np.all(x == x[0:1, :], axis=0)
    mean = np.where(constant, x[0], mean)
    var = np.where(constant, 0.0, var)
    scale = np.where(constant, 1.0, np.sqrt(var))
    return mean, scale


def weighted_rms(errors: np.ndarray, weights: np.ndarray) -> np.ndarray:
    e = np.asarray(errors, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / float(w.sum())
    rms = np.sqrt(np.sum(w[:, None] * e * e, axis=0))
    return np.where(rms == 0.0, 1.0, rms)


def prefix_covariance(z: np.ndarray, current: int) -> np.ndarray:
    prefix = np.asarray(z[: current + 1], dtype=np.float64)
    if prefix.shape[0] < 2 or not np.isfinite(prefix).all():
        raise ValueError("invalid prefix for sample covariance")
    centered = prefix - prefix.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / float(prefix.shape[0] - 1)
    return np.asarray([cov[0, 0], cov[0, 1], cov[1, 1]], dtype=np.float64)


def record_equal_nll(values: np.ndarray, indices: Sequence[int],
                     rows: Sequence[Mapping[str, Any]]) -> float | None:
    per_record: dict[str, list[float]] = defaultdict(list)
    for value, index in zip(np.asarray(values, dtype=np.float64), indices):
        if not math.isfinite(float(value)):
            return None
        per_record[str(rows[int(index)]["record_id"])].append(float(value))
    if not per_record:
        return None
    means = [math.fsum(vals) / len(vals) for vals in per_record.values()]
    return math.fsum(means) / len(means)


def pool_records(tables: Mapping[str, Any], anesthesia: str,
                 animals: Sequence[str]) -> list[str]:
    return old_data.pool_records(tables, str(anesthesia), list(animals))


def source_policy_identity(policy: Mapping[str, Any]) -> str:
    selected = policy.get("selected")
    selected_pair = (None if selected is None else
                     [float(selected["rho"]), float(selected["eta"])])
    identity_payload = {
        "input_identity": P_INPUT_IDENTITY,
        "code_identity": dict(sorted(P_CODE_IDENTITY.items())),
        "selector_code_sha256": str(policy["selector_code_sha256"]),
        "base_policy_min_animals": 4,
        "inner_fit_min_animals": 3,
        "anes": str(policy["anesthesia"]),
        "pool_animals": list(policy["pool_animals"]),
        "pool_kind": str(policy["pool_kind"]),
        "folds": [
            {"validation_animal": fold["validation_animal"],
             "fit_animals": list(fold["fit_pool_animals"]),
             "fit_status": str(fold["fit_status"])}
            for fold in policy["folds"]
        ],
        "selection": policy["selection"],
        "selected": selected_pair,
        "refit_key": policy["refit"]["key"],
        "status": str(policy["status"]),
    }
    return hash_json(identity_payload)


def shape_stack_identity(dataset: Mapping[str, Any], anesthesia: str,
                         pool: Sequence[str], animal_info: Mapping[str, Any]) -> str:
    payload = {
        "input_identity": dataset["input_identity"],
        "anesthesia": str(anesthesia),
        "pool": list(pool),
        "source_records": [record for animal in pool
                           for record in animal_info[animal]["source_records"]],
        "animals": {animal: animal_info[animal]["policy_identity"] for animal in pool},
        "weight_formula": "1/(D_s*R_a*T_r)",
    }
    return hash_json(payload)


def shape_fit_identity(dataset: Mapping[str, Any], anesthesia: str,
                       pool: Sequence[str], arm: str, eta: float,
                       stack: Mapping[str, Any], run_sha: str,
                       model_sha: str) -> tuple[str, dict[str, Any]]:
    animal_info = stack.get("animals", {})
    records_by_animal = {}
    policies = {}
    for animal in pool:
        info = animal_info.get(animal, {})
        records_by_animal[animal] = list(info.get(
            "source_records",
            pool_records(dataset["tables"], anesthesia, [animal])))
        policies[animal] = info.get("policy_identity")
    payload = {
        "schema": "toyoshima_residual_cards_shape_fit_identity_v1",
        "input_identity": dataset["input_identity"],
        "shape_model_sha256": model_sha,
        "shape_run_sha256": run_sha,
        "anesthesia": str(anesthesia),
        "ordered_pool_animals": list(pool),
        "ordered_source_records": [rid for animal in pool
                                   for rid in records_by_animal[animal]],
        "source_records_by_animal": records_by_animal,
        "source_policy_identities": policies,
        "source_stack_identity": stack.get("identity"),
        "model": "K2_zero_mean_full_covariance_mixture",
        "arm": str(arm), "eta": float(eta),
        "seeds": list(range(8)), "components": 2,
    }
    return hash_json(payload), payload


ANESTHESIA_PARTITION_EXPECTED = {
    "0": {"rows": 720, "weight_sum": 10 / 17},
    "1": {"rows": 456, "weight_sum": 7 / 17},
}
AN_PARTITION_REFRESH = REVIEW / "gate4_shape_an_partition_refresh.json"
AN_PARTITION_PRIOR_CAPTURE_SHA256 = (
    "d7e4aa0b180eee04eddd25a2ccb4d2ce37e2a081e8ca62caadbd883a2b4e355b"
)


def build_anesthesia_descriptives(
    summary_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Partition score rows by the row's own animal|AN unit, never roster membership."""
    grouped: dict[str, list[int]] = defaultdict(list)
    malformed_rows: list[int] = []
    invalid_weight_rows: list[int] = []
    nonfinite_score_rows: list[int] = []
    for index, row in enumerate(summary_rows):
        parts = str(row.get("unit", "")).split("|")
        if (len(parts) != 2 or parts[0] != str(row.get("animal"))
                or parts[1] not in ANESTHESIA_PARTITION_EXPECTED):
            malformed_rows.append(index)
            continue
        grouped[parts[1]].append(index)
        try:
            weight = float(row["weight"])
        except (KeyError, TypeError, ValueError):
            invalid_weight_rows.append(index)
            continue
        if not math.isfinite(weight) or weight <= 0:
            invalid_weight_rows.append(index)
        for field in ("nll_X0", "nll_X1"):
            value = row.get(field)
            if value is None or not math.isfinite(float(value)):
                nonfinite_score_rows.append(index)
                break

    def weight_at(index: int) -> float:
        return float(summary_rows[index]["weight"])

    def group_mean(indices: Sequence[int], field: str) -> float | None:
        if not indices or any(summary_rows[i].get(field) is None for i in indices):
            return None
        try:
            weights = [weight_at(i) for i in indices]
            scores = [float(summary_rows[i][field]) for i in indices]
        except (KeyError, TypeError, ValueError):
            return None
        if (any(not math.isfinite(w) or w <= 0 for w in weights)
                or any(not math.isfinite(score) for score in scores)):
            return None
        mass = math.fsum(weights)
        return math.fsum(w * score for w, score in zip(weights, scores)) / mass

    group_counts = {an: len(grouped.get(an, []))
                    for an in ANESTHESIA_PARTITION_EXPECTED}
    group_weight_mass = {
        an: math.fsum(weight_at(i) for i in grouped.get(an, [])
                      if i not in invalid_weight_rows)
        for an in ANESTHESIA_PARTITION_EXPECTED
    }
    all_weights: list[float] = []
    for row in summary_rows:
        try:
            all_weights.append(float(row["weight"]))
        except (KeyError, TypeError, ValueError):
            continue
    total_weight_mass = math.fsum(all_weights)
    assigned = [i for indices in grouped.values() for i in indices]
    expected_indices = list(range(len(summary_rows)))
    partition_valid = (
        len(summary_rows) == 1176
        and not malformed_rows
        and not invalid_weight_rows
        and not nonfinite_score_rows
        and sorted(assigned) == expected_indices
        and len(assigned) == len(set(assigned))
        and group_counts == {
            an: values["rows"] for an, values in ANESTHESIA_PARTITION_EXPECTED.items()
        }
        and all(math.isclose(
            group_weight_mass[an], values["weight_sum"], rel_tol=0.0, abs_tol=1e-15
        ) for an, values in ANESTHESIA_PARTITION_EXPECTED.items())
        and math.isclose(total_weight_mass, 1.0, rel_tol=0.0, abs_tol=1e-15)
    )
    anesthesia_rows = []
    animal_unit_rows = []
    for anesthesia in ANESTHESIA_PARTITION_EXPECTED:
        indices = grouped.get(anesthesia, [])
        x0 = group_mean(indices, "nll_X0")
        x1 = group_mean(indices, "nll_X1")
        anesthesia_rows.append({
            "anesthesia": anesthesia,
            "rows": len(indices),
            "weight_sum": group_weight_mass[anesthesia],
            "X0": x0,
            "X1": x1,
            "delta_X1_minus_X0": None if x0 is None or x1 is None else x1 - x0,
        })
        animals = sorted({str(summary_rows[i]["animal"]) for i in indices})
        for animal in animals:
            unit_indices = [i for i in indices
                            if str(summary_rows[i]["animal"]) == animal]
            unit_x0 = group_mean(unit_indices, "nll_X0")
            unit_x1 = group_mean(unit_indices, "nll_X1")
            animal_unit_rows.append({
                "anesthesia": anesthesia,
                "animal": animal,
                "rows": len(unit_indices),
                "weight_sum": math.fsum(weight_at(i) for i in unit_indices),
                "X0": unit_x0,
                "X1": unit_x1,
                "delta_X1_minus_X0": (
                    None if unit_x0 is None or unit_x1 is None else unit_x1 - unit_x0
                ),
            })
    return {
        "partition": {
            "valid": partition_valid,
            "row_count": len(summary_rows),
            "group_counts": group_counts,
            "expected_group_counts": {
                an: values["rows"]
                for an, values in ANESTHESIA_PARTITION_EXPECTED.items()
            },
            "group_weight_mass": group_weight_mass,
            "expected_group_weight_mass": {
                an: values["weight_sum"]
                for an, values in ANESTHESIA_PARTITION_EXPECTED.items()
            },
            "total_weight_mass": total_weight_mass,
            "malformed_rows": malformed_rows,
            "invalid_weight_rows": invalid_weight_rows,
            "nonfinite_score_rows": nonfinite_score_rows,
            "partitioned_indices_once": sorted(assigned) == expected_indices
            and len(assigned) == len(set(assigned)),
        },
        "anesthesia": anesthesia_rows,
        "animal_unit": animal_unit_rows,
    }


def refresh_anesthesia_partition() -> int:
    """Correct only Gate4 row-unit descriptives from the immutable scored rows."""
    started = utc_now()
    results_path = CARD / "shape" / "results_shape.json"
    previous = read_json(CAPTURE)
    results = read_json(results_path)
    previous_sha = sha256(CAPTURE)
    results_sha = sha256(results_path)
    reference_sha = sha256(Path(__file__))
    previous_scores = previous.get("descriptive_and_extremes", {})
    previous_summary = previous_scores.get("anesthesia_equal_within_group_means")
    result_sha_matches_prior_replay = (
        previous.get("execution", {}).get("results", {}).get("sha256") == results_sha
    )
    descriptive = build_anesthesia_descriptives(results.get("rows", []))
    partition = descriptive["partition"]
    checks = [
        {
            "check": "prior_gate4_capture_is_the_preserved_successful_replay",
            "status": "pass" if previous_sha == AN_PARTITION_PRIOR_CAPTURE_SHA256
            and previous.get("status") == "match"
            and previous.get("failure_count") == 0 else "fail",
            "capture_sha256": previous_sha,
            "prior_reference_sha256": previous.get("source_sha256", {}).get(
                "review/gate4_shape_replay.py"
            ),
        },
        {
            "check": "same_immutable_results_as_prior_rowwise_replay",
            "status": "pass" if result_sha_matches_prior_replay else "fail",
            "results_sha256": results_sha,
            "prior_replay_results_sha256": previous.get(
                "execution", {}
            ).get("results", {}).get("sha256"),
        },
        {
            "check": "row_unit_AN_partition_and_original_weight_mass",
            "status": "pass" if partition["valid"] else "fail",
            **partition,
        },
    ]
    status = "match" if all(item["status"] == "pass" for item in checks) else "mismatch"
    output = {
        "schema": "toyoshima_residual_cards_gate4_shape_an_partition_refresh_v1",
        "status": status,
        "failure_count": sum(item["status"] != "pass" for item in checks),
        "started_utc": started,
        "finished_utc": utc_now(),
        "reference_script": {
            "path": str(Path(__file__).relative_to(ROOT)),
            "sha256": reference_sha,
        },
        "process": {
            "argv": list(sys.argv),
            "python_executable": sys.executable,
            "cwd": str(Path.cwd()),
            "thread_environment": {key: os.environ.get(key) for key in THREAD_KEYS},
            "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
            "python_exit_code": 0 if status == "match" else 1,
        },
        "inputs": {
            "results_path": str(results_path.relative_to(ROOT)),
            "results_sha256": results_sha,
            "prior_full_gate4_capture_path": str(CAPTURE.relative_to(ROOT)),
            "prior_full_gate4_capture_sha256": previous_sha,
            "prior_full_gate4_status": previous.get("status"),
            "prior_full_gate4_failure_count": previous.get("failure_count"),
        },
        "prior_anesthesia_summary_preserved_from_capture": previous_summary,
        "aggregation_rule": (
            "Partition each scored row by str(row['unit']).split('|')[1]. "
            "Means use only the frozen row weights, normalized within the stated "
            "AN or animal×AN subset; no equal-animal pooling or additional estimand."
        ),
        "descriptive_and_partition": descriptive,
        "checks": checks,
        "scope": {
            "no_real_fit_or_rescore": True,
            "no_selection_or_hyperparameter_change": True,
            "no_producer_import_or_call": True,
            "uses_existing_scored_rows_only": True,
            "core_gate4_replay_reused_by_hash_without_repeating_it": True,
            "independence_boundary": (
                "Full-file verification, window extraction and G/background operators "
                "are shared with the frozen prior data/runner/background. This refresh "
                "only re-aggregates already independently replayed row scores by the "
                "row's own unit."
            ),
        },
    }
    AN_PARTITION_REFRESH.write_text(
        json.dumps(json_clean(output), sort_keys=True, indent=2,
                   ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "capture": str(AN_PARTITION_REFRESH.relative_to(ROOT)),
        "status": status,
        "failure_count": output["failure_count"],
        "capture_sha256": sha256(AN_PARTITION_REFRESH),
        "reference_sha256": reference_sha,
        "results_sha256": results_sha,
    }, sort_keys=True, ensure_ascii=False))
    return 0 if status == "match" else 1


def main() -> int:
    started = utc_now()
    audit = Audit()
    cache_index: dict[str, dict[str, Any]] = {}
    p_parts_cache: dict[str, dict[str, np.ndarray] | None] = {}
    p_job_cache: dict[tuple[str, tuple[str, ...], float, float, str], dict[str, Any]] = {}
    nuisance_cache: dict[tuple[str, tuple[str, ...]], Any] = {}
    prediction_cache: dict[tuple[str, tuple[str, ...], str], dict[str, Any]] = {}
    p_policy_runtime: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    candidate_replay: list[dict[str, Any]] = []
    stack_replay: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    fit_replay: list[dict[str, Any]] = []
    directed_replay: list[dict[str, Any]] = []
    source_errors: list[dict[str, Any]] = []
    outer_rows_replay: list[dict[str, Any]] = []
    row_status_ledger: list[dict[str, Any]] = []
    capture: dict[str, Any] = {
        "schema": "toyoshima_residual_cards_gate4_shape_replay_v1",
        "started_utc": started,
        "status": "running",
        "independence_boundary": {
            "forbidden_imports": list(FORBIDDEN_PREFIXES),
            "shared_frozen_base": [
                "old runner/data whole-file SHA verification and window geometry",
                "old runner G nuisance and prefix background operator",
                "old runner X_b/d design matrices",
            ],
            "expected_shape_scoring": "local Cholesky Gaussian/logsumexp formula; no shape producer calls",
            "fit_behavior": "no H_shape or P fit; all P models read from exact read-only caches",
            "hmean_held_target_scores_used": False,
            "hmean_results_mean_artifact_read": False,
            "source_only_Gate2_selection_proof_reused": True,
        },
        "tolerances": TOL,
    }

    try:
        results_path = CARD / "shape" / "results_shape.json"
        selection_path = CARD / "shape" / "selection_shape.json"
        execution_path = CARD / "receipts" / "shape_execution.json"
        process_capture_path = CARD / "receipts" / "shape_run_process.json"
        run_exit_path = CARD / "receipts" / "shape_run.exit"
        if not all(path.is_file() for path in
                   (results_path, selection_path, execution_path,
                    process_capture_path, run_exit_path)):
            raise FileNotFoundError("real shape results/selection/execution/process capture/exit not all present")
        results = read_json(results_path)
        selection = read_json(selection_path)
        execution = read_json(execution_path)
        process_capture = read_json(process_capture_path)
        real_exit = int(run_exit_path.read_text(encoding="utf-8").strip())
        stdout_path = CARD / "receipts" / "shape_run.stdout.log"
        stderr_path = CARD / "receipts" / "shape_run.stderr.log"
        log_paths = {"stdout": stdout_path, "stderr": stderr_path}
        run_logs = {name: {"path": str(path.relative_to(ROOT)),
                           "sha256": sha256(path) if path.is_file() else None,
                           "bytes": path.stat().st_size if path.is_file() else None}
                    for name, path in log_paths.items()}
        code_paths = {
            "runner.py": CARD / "runner.py",
            "shape/run.py": CARD / "shape" / "run.py",
            "shape/model.py": CARD / "shape" / "model.py",
            "baseline.py": CARD / "baseline.py",
            "mean/model.py": CARD / "mean" / "model.py",
            "mean/run.py": CARD / "mean" / "run.py",
            "old/data.py": OLD / "data.py",
            "old/runner.py": OLD / "runner.py",
            "old/background.py": OLD / "background.py",
            "old/density.py": OLD / "density.py",
            "shape/protocol.json": CARD / "shape" / "protocol.json",
            "shape/EXPERIMENT_CARD.zh-CN.md": CARD / "shape" / "EXPERIMENT_CARD.zh-CN.md",
            "freeze_manifest.json": CARD / "freeze_manifest.json",
        }
        current_hashes = {name: sha256(path) for name, path in code_paths.items()}
        current_hashes["review/gate4_shape_replay.py"] = sha256(Path(__file__))
        capture["execution"] = {
            "argv": execution.get("argv"), "environment": execution.get("environment"),
            "created_utc": execution.get("created_utc"),
            "exit_status": execution.get("exit_status"),
            "wall_seconds": execution.get("wall_seconds"),
            "actual_python_exit_code": real_exit,
            "stdout_stderr": run_logs,
            "results": {"path": str(results_path.relative_to(ROOT)),
                        "sha256": sha256(results_path)},
            "selection": {"path": str(selection_path.relative_to(ROOT)),
                          "sha256": sha256(selection_path)},
            "execution_receipt": {"path": str(execution_path.relative_to(ROOT)),
                                  "sha256": sha256(execution_path)},
            "process_capture": {"path": str(process_capture_path.relative_to(ROOT)),
                                "sha256": sha256(process_capture_path),
                                "cwd": process_capture.get("cwd"),
                                "argv": process_capture.get("argv"),
                                "environment": process_capture.get("environment"),
                                "started_utc": process_capture.get("started_utc"),
                                "finished_utc": process_capture.get("finished_utc")},
        }
        capture["source_sha256"] = current_hashes
        capture["actual_outcome"] = {
            "shape_results_status": results.get("status"),
            "contrast": results.get("contrast"),
            "per_arm": results.get("per_arm"),
            "row_status_counts": results.get("status_counts"),
        }
        audit.flag("actual_python_exit_and_logs",
                   real_exit == 0 and execution.get("exit_status") in {"completed", "incomplete"}
                   and all(item["sha256"] is not None for item in run_logs.values()),
                   python_exit=real_exit, execution_status=execution.get("exit_status"),
                   stdout_bytes=run_logs["stdout"]["bytes"],
                   stderr_bytes=run_logs["stderr"]["bytes"])
        audit.flag("external_process_capture_matches_exit",
                   int(process_capture.get("python_exit_code", -999)) == real_exit
                   and process_capture.get("cwd") is not None
                   and process_capture.get("argv") is not None
                   and process_capture.get("started_utc") is not None
                   and process_capture.get("finished_utc") is not None,
                   cwd=process_capture.get("cwd"), argv=process_capture.get("argv"),
                   started_utc=process_capture.get("started_utc"),
                   finished_utc=process_capture.get("finished_utc"))
        for name, expected in results.get("code_sha256", {}).items():
            rel = name if name in code_paths else None
            if rel is not None:
                audit.flag("result_code_hash:" + name,
                           str(expected) == current_hashes[rel],
                           expected=expected, actual=current_hashes[rel])
        for name, expected in selection.get("code_sha256", {}).items():
            rel = name if name in code_paths else None
            if rel is not None:
                audit.flag("selection_code_hash:" + name,
                           str(expected) == current_hashes[rel],
                           expected=expected, actual=current_hashes[rel])
        audit.flag("producer_code_pins_unchanged",
                   current_hashes["shape/model.py"] == "420247b3ba5cd34a1a31eed4104f3f5973b24f1b0a6cedb65c1b00b812dcaca9"
                   and current_hashes["shape/run.py"] == "2014bb5fcf9f4999883607419b106e90560d887d3527a03d7bd35df4ca1f1f2a"
                   and current_hashes["runner.py"] == "229d04928a8a4dabf0c48741c5a32fd3c4a4e9e14705188ca041b7fed1fdf4ec"
                   and current_hashes["baseline.py"] == "94d5caea4b5fefe4db36b56b877373d856d2af63e4a7a3adf9a48870c42099cf"
                   and current_hashes["mean/model.py"] == "c67aed8c03411524d698eb0dd14ea41cb7dc15d5f386c3682ecf3c887316df91"
                   and current_hashes["mean/run.py"] == "f5313dd45e561049d6352434e517bf32191663036cf8f5304504f1372fc7aa69",
                   hashes={key: current_hashes[key] for key in
                           ("runner.py", "shape/model.py", "shape/run.py", "baseline.py",
                            "mean/model.py", "mean/run.py")})

        dataset = old_runner.load_dataset()
        tables = dataset["tables"]
        input_identity = str(dataset["input_identity"])
        receipt = dataset["receipt"]
        capture["input_identity"] = input_identity
        capture["verified_input_files"] = {
            "signals": [{"record_id": item["record_id"],
                         "sha256": item.get("actual_sha256", item.get("sha256")),
                         "bytes": item.get("file_bytes")} for item in receipt["signals"]],
            "labels": [{"record_id": item["record_id"],
                        "sha256": item.get("actual_sha256", item.get("sha256")),
                        "bytes": item.get("file_bytes")} for item in receipt["labels"]],
        }
        audit.flag("pure_input_identity", input_identity == P_INPUT_IDENTITY
                   and results.get("input_identity") == input_identity
                   and selection.get("input_identity") == input_identity,
                   actual=input_identity, expected=P_INPUT_IDENTITY)
        audit.flag("frozen_p_fit_code_identity",
                   dict(old_data.code_identity()) == P_CODE_IDENTITY,
                   actual=old_data.code_identity(), expected=P_CODE_IDENTITY)
        rows = dataset["rows"]
        support = {str(rid): list(items) for rid, items in dataset["rows_by_record"].items()}
        cohort = list(tables["cohort"])
        supported = list(tables["supported"])
        unit_records: dict[str, list[str]] = defaultdict(list)
        animal_units: dict[str, set[str]] = defaultdict(set)
        for rid in supported:
            unit = str(tables["unit_of"][rid])
            animal = str(tables["animals"][rid])
            unit_records[unit].append(str(rid))
            animal_units[animal].add(unit)
        row_weight: dict[str, float] = {}
        for rid in supported:
            animal = str(tables["animals"][rid])
            unit = str(tables["unit_of"][rid])
            count = int(tables["transition_counts"][rid])
            row_weight[str(rid)] = 1.0 / (17 * len(animal_units[animal])
                                           * len(unit_records[unit]) * count)
        actual_weights = dataset["target_row_weight"]
        for rid, expected in row_weight.items():
            audit.compare("row_weight", actual_weights[rid], expected,
                          atol=TOL["row_weight"][0], rtol=TOL["row_weight"][1], key=rid)
        audit.flag("frozen_registered_support",
                   len(cohort) == 20 and len(supported) == 19
                   and len(animal_units) == 17 and len(unit_records) == 19
                   and len(rows) == 1176
                   and set(cohort) - set(supported) == {"24"}
                   and str(tables["animals"].get("23")) == "23"
                   and str(tables["anesthesia"].get("23")) == "0"
                   and int(tables["transition_counts"].get("23", -1)) == 54,
                   cohort_slots=len(cohort), supported_records=len(supported),
                   animals=len(animal_units), units=len(unit_records), rows=len(rows),
                   record_23={"animal": tables["animals"].get("23"),
                              "anesthesia": tables["anesthesia"].get("23"),
                              "unit": tables["unit_of"].get("23"),
                              "transitions": tables["transition_counts"].get("23")},
                   unsupported=sorted(set(cohort) - set(supported), key=str))
        anesthesia_groups = old_data.animal_an_groups(tables)
        audit.flag("anesthesia_rosters", len(anesthesia_groups.get("0", [])) == 11
                   and len(anesthesia_groups.get("1", [])) == 8,
                   counts={key: len(value) for key, value in anesthesia_groups.items()})
        published_rows = results.get("rows", [])
        keys_ok = len(published_rows) == len(rows)
        expected_keys = []
        for i, row in enumerate(rows):
            expected_keys.append((i, str(row["record_id"]), str(row["animal"]),
                                  str(row["unit"]), int(row["target"])))
            if i >= len(published_rows):
                keys_ok = False
                continue
            got = published_rows[i]
            got_key = (int(got.get("index", -1)), str(got.get("record_id")),
                       str(got.get("animal")), str(got.get("unit")),
                       int(got.get("target", -1)))
            keys_ok = keys_ok and got_key == expected_keys[-1]
            y_ref = np.asarray(row["Y"], dtype=np.float64)
            y_out = np.asarray([np.nan if value is None else float(value)
                                for value in got.get("Y", [])], dtype=np.float64)
            if y_ref.shape == y_out.shape:
                for dim in range(y_ref.size):
                    if math.isfinite(float(y_ref[dim])):
                        audit.compare("published_Y", y_out[dim], y_ref[dim],
                                      atol=0.0, rtol=0.0,
                                      key=f"{i}:{dim}")
                    else:
                        audit.flag("published_Y_missing:" + f"{i}:{dim}",
                                   not math.isfinite(float(y_out[dim])))
            else:
                audit.flag("published_Y_shape:" + str(i), False,
                           expected_shape=list(y_ref.shape), actual_shape=list(y_out.shape))
            audit.compare("row_weight", got.get("weight"), row_weight[str(row["record_id"])],
                          atol=TOL["row_weight"][0], rtol=0.0, key=f"published:{i}")
        audit.flag("raw_rows_order_and_keys", keys_ok, rows=len(published_rows))
        audit.flag("no_target_support_reweighting",
                   abs(math.fsum(row_weight[str(row["record_id"])] for row in rows) - 1.0)
                   <= 1e-12,
                   weight_sum=math.fsum(row_weight[str(row["record_id"])] for row in rows))

        pure_prior_path = OLD / "results.json"
        prior = read_json(pure_prior_path)
        manifest = read_json(CARD / "freeze_manifest.json")
        design_pin_map = {str(item["path"]): str(item["sha256"])
                          for item in manifest["design_files"]}
        audit.flag("frozen_shape_design_pins",
                   design_pin_map.get("experiments/toyoshima_residual_cards/shape/protocol.json")
                       == current_hashes["shape/protocol.json"]
                   and design_pin_map.get("experiments/toyoshima_residual_cards/shape/EXPERIMENT_CARD.zh-CN.md")
                       == current_hashes["shape/EXPERIMENT_CARD.zh-CN.md"]
                   and current_hashes["freeze_manifest.json"] ==
                       "9614f0823e92e8ff0fde68be93d73d4fb5f9ca8c27bc387178b6e7af618b7c73",
                   protocol_sha256=current_hashes["shape/protocol.json"],
                   card_sha256=current_hashes["shape/EXPERIMENT_CARD.zh-CN.md"],
                   manifest_sha256=current_hashes["freeze_manifest.json"])
        prior_pin = manifest["parent_source"]["prior_results_sha256"]
        audit.flag("prior_result_pin", sha256(pure_prior_path) == prior_pin
                   and prior.get("input_identity") == P_INPUT_IDENTITY,
                   actual_sha256=sha256(pure_prior_path), expected_sha256=prior_pin)
        selected_p = [item for item in prior["selected_models"] if item.get("model") == "P"]
        anchor_by_unit: dict[str, dict[str, Any]] = {}
        anchor_records: list[dict[str, Any]] = []
        for item in selected_p:
            unit = str(item["unit"])
            target, anesthesia = unit.split("|")
            universe = list(anesthesia_groups[anesthesia])
            pool = [animal for animal in universe if animal != target]
            cell = ("P", float(item["rho"]), float(item["eta"]))
            job = old_runner._fit_job(dataset, "outer", anesthesia, pool, cell)
            old_file = OLD / str(item["cache_file"])
            cache_payload = read_json(old_file)
            payload_good = (str(item["cache_key"]) == job["key"]
                            and str(cache_payload.get("key")) == job["key"]
                            and cache_payload.get("schema") == LEGACY_SCHEMA
                            and [str(x) for x in cache_payload.get("pool_animals", [])]
                                == job["pool_animals"]
                            and str(cache_payload.get("anesthesia")) == anesthesia
                            and [str(x) for x in cache_payload.get("source_records", [])]
                                == job["source_records"]
                            and cache_payload.get("rho") == job["rho"]
                            and cache_payload.get("eta") == job["eta"]
                            and cache_payload.get("input_identity") == P_INPUT_IDENTITY
                            and dict(cache_payload.get("code_identity") or {}) == P_CODE_IDENTITY
                            and isinstance(cache_payload.get("model"), Mapping)
                            and cache_payload.get("status") == "ok")
            audit.flag("original_full_P_anchor:" + unit, payload_good,
                       job_key=job["key"], cache_file=str(old_file.relative_to(ROOT)),
                       cache_sha256=sha256(old_file), rho=cell[1], eta=cell[2],
                       source_records=job["source_records"])
            parts = p_model_parts(cache_payload) if payload_good else None
            anchor_by_unit[unit] = {"target": target, "anesthesia": anesthesia,
                                    "pool": pool, "rho": cell[1], "eta": cell[2],
                                    "job": job, "payload": cache_payload,
                                    "parts": parts, "cache_file": old_file}
            anchor_records.append({"unit": unit, "rho": cell[1], "eta": cell[2],
                                   "job_key": job["key"],
                                   "cache_file": str(old_file.relative_to(ROOT)),
                                   "cache_sha256": sha256(old_file),
                                   "source_records": job["source_records"]})
        selection_anchor_map = {
            str(anchor["unit"]): anchor
            for anchor in selection.get("outer_original_P_anchors", [])
        }
        for unit, anchor in anchor_by_unit.items():
            selected = selection_anchor_map.get(unit, {})
            anchor_match = (
                selected.get("job_key") == anchor["job"]["key"]
                and float(selected.get("rho")) == anchor["rho"]
                and float(selected.get("eta")) == anchor["eta"]
                and list(selected.get("source_records", [])) == anchor["job"]["source_records"]
                and list(selected.get("source_animals", [])) == anchor["pool"]
            )
            audit.flag("selection_original_P_anchor:" + unit, anchor_match,
                       job_key=anchor["job"]["key"],
                       selection_job_key=selected.get("job_key"),
                       source_records=anchor["job"]["source_records"])
        audit.flag("original_full_P_anchor_count", len(selected_p) == 19
                   and len(anchor_by_unit) == 19
                   and len(selection.get("outer_original_P_anchors", [])) == 19,
                   count=len(anchor_by_unit),
                   selection_anchor_count=len(selection.get("outer_original_P_anchors", [])))
        capture["original_full_P_anchors"] = anchor_records

        # Read the source policy artifact and use the previous Gate2 source-only
        # proof for exact two-exclusion pair policies. No H_mean held-target rows
        # or outcomes are opened here.
        mean_selection_path = CARD / "mean" / "selection_mean.json"
        mean_selection = read_json(mean_selection_path)
        gate2_path = REVIEW / "gate2_mean_replay.json"
        gate2 = read_json(gate2_path)
        gate2_status = {str(item["check"]): str(item["status"])
                        for item in gate2.get("checks", [])}
        pair_proof_ok = (gate2.get("status") == "match"
                         and gate2_status.get("selection_replay") == "pass"
                         and gate2_status.get("selection_score") == "pass"
                         and gate2_status.get("fold_partition_and_cache_identity") == "pass")
        audit.flag("reused_gate2_pair_policy_proof", pair_proof_ok,
                   gate2_capture_sha256=sha256(gate2_path),
                   mean_selection_sha256=sha256(mean_selection_path),
                   gate2_status=gate2.get("status"),
                   checks={name: gate2_status.get(name) for name in
                           ("selection_replay", "selection_score",
                            "fold_partition_and_cache_identity")})
        mean_policy_map = {
            str(identity): value for identity, value in mean_selection["policies"].items()
        }
        mean_policy_by_pool = {
            (str(value["anesthesia"]), tuple(str(a) for a in value["pool_animals"])):
            (str(identity), value)
            for identity, value in mean_policy_map.items()
        }
        p_policies = selection.get("p_policies", [])
        ppolicy_by_pool = {
            (str(policy["anesthesia"]), tuple(str(a) for a in policy["pool_animals"])):
            policy for policy in p_policies
        }
        audit.flag("Ppolicy_pool_counts", len(p_policies) == 304
                   and len(ppolicy_by_pool) == 304,
                   policies=len(p_policies), unique=len(ppolicy_by_pool))
        p_policy_details: list[dict[str, Any]] = []
        pure_fit_code = dict(old_data.code_identity())
        selector_sha = sha256(CARD / "baseline.py")
        for policy in p_policies:
            anesthesia = str(policy["anesthesia"])
            pool = tuple(str(a) for a in policy["pool_animals"])
            universe = list(anesthesia_groups[anesthesia])
            canonical = tuple(a for a in universe if a in set(pool))
            expected_records = pool_records(tables, anesthesia, canonical)
            ex = len(universe) - len(canonical)
            lineage_ok = (canonical == pool
                          and list(policy["source_records"]) == expected_records
                          and policy.get("input_identity") == P_INPUT_IDENTITY
                          and dict(policy.get("pure_fit_code_identity") or {}) == P_CODE_IDENTITY
                          and str(policy.get("selector_code_sha256")) == selector_sha
                          )
            audit.flag("Ppolicy_lineage:" + anesthesia + ":" + ",".join(pool),
                       lineage_ok, exclusions=ex, source_records=len(expected_records))
            fold_ok = len(policy["folds"]) == len(pool)
            expected_validation_order = list(pool)
            for fold_index, fold in enumerate(policy["folds"]):
                validation = str(fold["validation_animal"])
                expected_fit = tuple(a for a in pool if a != validation)
                expected_val_records = pool_records(tables, anesthesia, [validation])
                expected_fit_records = pool_records(tables, anesthesia, expected_fit)
                expected_jobs = [old_runner._fit_job(
                    dataset, "inner", anesthesia, expected_fit,
                    ("P", float(rho), float(eta)))
                    for rho in old_data.RHO_GRID for eta in old_data.ETA_GRID]
                job_keys = [job["key"] for job in expected_jobs]
                fold_key_sha = hashlib.sha256(
                    json.dumps(job_keys, sort_keys=True).encode("utf-8")).hexdigest()
                fold_ok = fold_ok and validation == expected_validation_order[fold_index]
                fold_ok = fold_ok and tuple(fold["fit_pool_animals"]) == expected_fit
                fold_ok = fold_ok and list(fold["validation_source_records"]) == expected_val_records
                fold_ok = fold_ok and list(fold["fit_source_records"]) == expected_fit_records
                fold_ok = fold_ok and list(fold["candidate_job_keys"]) == job_keys
                fold_ok = fold_ok and str(fold["fold_jobs_sha256"]) == fold_key_sha
                fold_ok = fold_ok and not (set(expected_fit) & {validation})
            audit.flag("Ppolicy_fold_partition:" + anesthesia + ":" + ",".join(pool),
                       fold_ok, folds=len(policy["folds"]), exclusions=ex)
            identity = source_policy_identity(policy)
            audit.flag("Ppolicy_identity:" + anesthesia + ":" + ",".join(pool),
                       identity == str(policy["policy_identity"]),
                       expected=identity, actual=policy["policy_identity"])
            if ex == 2:
                previous = mean_policy_by_pool.get((anesthesia, pool))
                pair_ok = (previous is not None
                           and previous[0] == str(policy["policy_identity"])
                           and previous[1].get("selection") == policy.get("selection")
                           and previous[1].get("refit", {}).get("key") ==
                               policy.get("refit", {}).get("key")
                           and previous[1].get("status") == policy.get("status"))
                audit.flag("pair_policy_exact_Gate2_match:" + anesthesia + ":" + ",".join(pool),
                           pair_ok, gate2_reused=pair_proof_ok)
            p_policy_details.append({"anesthesia": anesthesia, "pool_animals": list(pool),
                                     "exclusions": ex, "policy_identity": identity,
                                     "selected": policy.get("selected"),
                                     "refit_key": policy.get("refit", {}).get("key"),
                                     "folds": len(policy["folds"])})
        counts_ex = Counter(len(anesthesia_groups[str(p["anesthesia"])])
                            - len(p["pool_animals"]) for p in p_policies)
        audit.flag("Ppolicy_exclusion_counts", counts_ex == Counter({2: 83, 3: 221}),
                   counts={str(k): v for k, v in sorted(counts_ex.items())})
        capture["Ppolicy_lineage"] = {
            "count": len(p_policies), "by_exclusions": {str(k): v for k, v in sorted(counts_ex.items())},
            "policies": p_policy_details,
        }

        # Exact read-only P cache. Job keys are reconstructed from the frozen
        # old runner/data job contract; the top-level 'model' is a serialized
        # parameter object, so P identity comes from the reconstructed key.
        cache_manifest_entries: dict[str, dict[str, Any]] = {}

        def p_job(anesthesia: str, pool: Sequence[str], rho: float, eta: float,
                  kind: str = "inner") -> dict[str, Any]:
            key = (str(anesthesia), tuple(str(a) for a in pool), float(rho), float(eta), str(kind))
            if key not in p_job_cache:
                p_job_cache[key] = old_runner._fit_job(
                    dataset, kind, anesthesia, list(pool), ("P", float(rho), float(eta)))
            return p_job_cache[key]

        def load_p(job: Mapping[str, Any]) -> tuple[dict[str, np.ndarray] | None,
                                                   dict[str, Any], Path]:
            key = str(job["key"])
            if key in p_parts_cache:
                path_meta = cache_index[key]
                return p_parts_cache[key], path_meta, Path(path_meta["path_abs"])
            rel = Path(f"AN{job['anesthesia']}") / key[:2] / f"{key}.json"
            new_path = P_CACHE / rel
            old_path = OLD_CACHE / rel
            path = new_path if new_path.is_file() else old_path
            if not path.is_file():
                meta = {"key": key, "path": str(path), "path_abs": str(path),
                        "sha256": None, "source": "missing", "status": "missing"}
                cache_index[key] = meta
                p_parts_cache[key] = None
                return None, meta, path
            payload = read_json(path)
            source = "new" if path == new_path else "legacy"
            expected_schema = NEW_SCHEMA if source == "new" else LEGACY_SCHEMA
            checks_ok = (
                payload.get("schema") == expected_schema
                and payload.get("key") == key
                and str(payload.get("anesthesia")) == str(job["anesthesia"])
                and payload.get("rho") == job.get("rho")
                and payload.get("eta") == job.get("eta")
                and payload.get("input_identity") == P_INPUT_IDENTITY
                and dict(payload.get("code_identity") or {}) == P_CODE_IDENTITY
                and [str(x) for x in payload.get("pool_animals", [])] ==
                    [str(x) for x in job["pool_animals"]]
                and [str(x) for x in payload.get("source_records", [])] ==
                    [str(x) for x in job["source_records"]]
                and (source == "legacy" or
                     payload.get("pool_kind", payload.get("kind")) == job.get("kind"))
            )
            status = str(payload.get("status", "missing_status"))
            parts = p_model_parts(payload) if checks_ok and status == "ok" else None
            meta = {"key": key, "path": str(path.relative_to(ROOT)),
                    "path_abs": str(path), "sha256": sha256(path),
                    "source": source, "status": status, "identity_ok": checks_ok}
            cache_index[key] = meta
            p_parts_cache[key] = parts
            return parts, meta, path

        # Validate all 304 selected refits and create per-pool prediction runtimes.
        for policy in p_policies:
            anesthesia = str(policy["anesthesia"])
            pool = tuple(str(a) for a in policy["pool_animals"])
            selected = policy.get("selected")
            if not isinstance(selected, Mapping):
                p_policy_runtime[(anesthesia, pool)] = {"status": str(policy["status"])}
                continue
            rho, eta = float(selected["rho"]), float(selected["eta"])
            job = p_job(anesthesia, pool, rho, eta, "inner")
            parts, meta, _ = load_p(job)
            expected_refit_status = policy.get("refit", {}).get("status")
            payload_status = meta.get("status")
            status_matches = (
                expected_refit_status == "ok" and payload_status == "ok" and parts is not None
            ) or (
                expected_refit_status != "ok" and payload_status == expected_refit_status
                and parts is None
            )
            job_ok = (job["key"] == policy.get("refit", {}).get("key")
                      and list(job["source_records"]) ==
                          list(policy.get("refit", {}).get("source_records", []))
                      and meta.get("identity_ok", False) and status_matches)
            audit.flag("Ppolicy_selected_refit:" + anesthesia + ":" + ",".join(pool),
                       job_ok, key=job["key"], cache=meta)
            p_policy_runtime[(anesthesia, pool)] = {
                "status": ("ok" if job_ok and payload_status == "ok"
                           else str(payload_status) if job_ok else "refit_unavailable"),
                "policy": policy, "rho": rho, "eta": eta, "job": job,
                "parts": parts,
            }

        # Recompute every candidate/fold score only for the 221 new triple
        # policies. The 83 pair policies are backed by the already-passed Gate2
        # exhaustive candidate replay and are not re-fit/replayed here.
        p_cv_max_abs = 0.0
        p_cv_score_count = 0
        p_cv_cell_count = 0
        p_cv_failures: list[dict[str, Any]] = []
        cv_fold_cache: dict[tuple[str, tuple[str, ...], str], dict[str, Any]] = {}
        for policy in p_policies:
            anesthesia = str(policy["anesthesia"])
            pool = tuple(str(a) for a in policy["pool_animals"])
            if len(anesthesia_groups[anesthesia]) - len(pool) != 3:
                continue
            scores: dict[tuple[float, float], list[float | None]] = {
                (float(rho), float(eta)): []
                for rho in old_data.RHO_GRID for eta in old_data.ETA_GRID
            }
            fold_replays = []
            for fold in policy["folds"]:
                validation = str(fold["validation_animal"])
                fit_pool = tuple(str(a) for a in fold["fit_pool_animals"])
                fold_key = (anesthesia, fit_pool, validation)
                if fold_key not in cv_fold_cache:
                    fit_records = pool_records(tables, anesthesia, fit_pool)
                    val_records = pool_records(tables, anesthesia, [validation])
                    try:
                        nuisance, _ = old_runner._fit_nuisance(
                            old_background, dataset, fit_records)
                        block = old_runner._block(
                            dataset, val_records, nuisance, old_background)
                    except old_runner._background_errors(old_background) as error:
                        block = {"status": str(getattr(error, "status", type(error).__name__)),
                                 "indices": np.asarray([], dtype=np.int64)}
                    expected_indices = np.asarray(
                        [idx for rid in val_records for idx in support.get(rid, [])],
                        dtype=np.int64)
                    full_support = (block.get("status") == old_data.STATUS_OBSERVED
                                    and not block.get("invalid_rows")
                                    and np.array_equal(np.asarray(block.get("indices", [])),
                                                       expected_indices)
                                    and bool(np.asarray(block.get("target_available", []),
                                                        dtype=bool).all()))
                    cv_fold_cache[fold_key] = {
                        "records": fit_records, "validation_records": val_records,
                        "block": block, "full_support": full_support,
                    }
                cached_fold = cv_fold_cache[fold_key]
                block = cached_fold["block"]
                fold_scores: dict[str, float | None] = {}
                for rho in old_data.RHO_GRID:
                    for eta in old_data.ETA_GRID:
                        rho_value, eta_value = float(rho), float(eta)
                        job = p_job(anesthesia, fit_pool, rho_value, eta_value, "inner")
                        parts, meta, _ = load_p(job)
                        value: float | None = None
                        if (meta.get("identity_ok", False) and parts is not None
                                and cached_fold["full_support"]):
                            residual = (np.asarray(block["Y"], dtype=np.float64)
                                        - np.asarray(block["g"], dtype=np.float64)
                                        - rho_value * np.asarray(block["d"], dtype=np.float64))
                            density = p_conditional(parts, block["X_b"], residual)
                            if np.isfinite(density["nll2"]).all():
                                value = record_equal_nll(
                                    density["nll2"], block["indices"], rows)
                        p_cv_cell_count += 1
                        scores[(rho_value, eta_value)].append(value)
                        label = f"rho={rho_value}|eta={eta_value}"
                        fold_scores[label] = value
                        actual_candidate = next((item for item in policy["candidate_scores"]
                                                 if float(item["rho"]) == rho_value
                                                 and float(item["eta"]) == eta_value), None)
                        actual_fold = None
                        if actual_candidate is not None:
                            actual_fold = next((item.get("raw_nll2")
                                                for item in actual_candidate.get("by_validation", [])
                                                if str(item.get("validation_animal")) == validation), None)
                        if value is None and actual_fold is None:
                            pass
                        elif value is None or actual_fold is None:
                            p_cv_failures.append({"policy": [anesthesia, list(pool)],
                                                  "validation": validation,
                                                  "candidate": label,
                                                  "expected": value,
                                                  "actual": actual_fold})
                        else:
                            diff = abs(float(value) - float(actual_fold))
                            p_cv_max_abs = max(p_cv_max_abs, diff)
                            p_cv_score_count += 1
                            allowed = TOL["raw_nll2"][0] + TOL["raw_nll2"][1] * abs(float(value))
                            if diff > allowed:
                                p_cv_failures.append({"policy": [anesthesia, list(pool)],
                                                      "validation": validation,
                                                      "candidate": label,
                                                      "expected": value,
                                                      "actual": actual_fold,
                                                      "abs_error": diff,
                                                      "allowed": allowed})
                fold_replays.append({"validation_animal": validation,
                                     "fit_pool_animals": list(fit_pool),
                                     "fit_source_records": cached_fold["records"],
                                     "validation_source_records": cached_fold["validation_records"],
                                     "full_support": bool(cached_fold["full_support"]),
                                     "scores": fold_scores})
            summary: dict[str, float | None] = {}
            valid: dict[tuple[float, float], float] = {}
            for (rho, eta), vals in scores.items():
                label = f"rho={rho}|eta={eta}"
                if len(vals) != len(pool) or any(value is None for value in vals):
                    summary[label] = None
                else:
                    mean = math.fsum(float(value) for value in vals) / len(vals)
                    summary[label] = mean
                    if math.isfinite(mean):
                        valid[(rho, eta)] = mean
            ordered_valid = sorted(valid.items(),
                                   key=lambda item: (item[1], -item[0][1], -item[0][0]))
            expected_best = None if not ordered_valid else ordered_valid[0][0]
            winner_margin = (None if len(ordered_valid) < 2 else
                             float(ordered_valid[1][1] - ordered_valid[0][1]))
            expected_selected = (None if expected_best is None else
                                 {"rho": expected_best[0], "eta": expected_best[1]})
            actual_selection = policy.get("selection", {})
            actual_selected = policy.get("selected")
            actual_summary = actual_selection.get("candidates", {})
            summary_ok = set(summary) == set(actual_summary)
            for label, value in summary.items():
                got = actual_summary.get(label)
                if value is None and got is None:
                    continue
                if value is None or got is None:
                    summary_ok = False
                    continue
                diff = abs(float(value) - float(got))
                allowed = TOL["raw_nll2"][0] + TOL["raw_nll2"][1] * abs(float(value))
                summary_ok = summary_ok and diff <= allowed
            selected_ok = ((expected_selected is None and actual_selected is None)
                           or (expected_selected is not None and actual_selected is not None
                               and expected_selected["rho"] == float(actual_selected["rho"])
                               and expected_selected["eta"] == float(actual_selected["eta"])))
            audit.flag("triple_Ppolicy_CV_selection:" + anesthesia + ":" + ",".join(pool),
                       summary_ok and selected_ok,
                       selected_expected=expected_selected, selected_actual=actual_selected,
                       winner_margin=winner_margin,
                       valid_candidates=len(valid), fold_count=len(fold_replays))
            p_identity = source_policy_identity(policy)
            audit.flag("triple_Ppolicy_identity_after_independent_selection:" + anesthesia
                       + ":" + ",".join(pool), p_identity == str(policy["policy_identity"]),
                       identity=p_identity)
            fold_record = {"anesthesia": anesthesia, "pool_animals": list(pool),
                           "policy_identity": p_identity, "expected_selection": expected_selected,
                           "actual_selection": actual_selected,
                           "winner_margin": winner_margin,
                           "candidate_summary": summary,
                           "actual_candidate_summary": actual_summary,
                           "folds": fold_replays}
            candidate_replay.append(fold_record)
        audit.flag("all_triple_P_CV_scores_replayed",
                   len(candidate_replay) == 221 and p_cv_cell_count == 40000
                   and not p_cv_failures,
                   triple_policies=len(candidate_replay),
                   expected_directed_candidate_cells=40000,
                   replayed_directed_candidate_cells=p_cv_cell_count,
                   compared_finite_scores=p_cv_score_count,
                   max_abs_raw_nll2_difference=p_cv_max_abs,
                   failures=p_cv_failures[:20])
        capture["Ppolicy_CV_replay"] = {
            "pair_policy_candidate_scores_reused_from_Gate2": 83,
            "triple_policies_replayed": len(candidate_replay),
            "independent_directed_candidate_cells": p_cv_cell_count,
            "independent_finite_candidate_scores_compared": p_cv_score_count,
            "max_abs_raw_nll2_difference": p_cv_max_abs,
            "score_failures": p_cv_failures,
            "triple_policy_replay": candidate_replay,
        }

        # Full-P prediction runtime for each independently audited selected
        # policy. G is recalculated solely from that policy's source records;
        # there is no P refit and the held prediction's own observed prefix is
        # the only row-local signal read.
        def policy_predict(anesthesia: str, pool: Sequence[str], target: str) -> dict[str, Any]:
            canonical_pool = tuple(str(x) for x in pool)
            pred_key = (str(anesthesia), canonical_pool, str(target))
            if pred_key in prediction_cache:
                return prediction_cache[pred_key]
            runtime = p_policy_runtime.get((str(anesthesia), canonical_pool))
            if runtime is None or runtime.get("status") != "ok":
                answer = {"status": "p_policy_unavailable", "indices": np.asarray([], dtype=np.int64)}
                prediction_cache[pred_key] = answer
                return answer
            nuisance_key = (str(anesthesia), canonical_pool)
            if nuisance_key not in nuisance_cache:
                source_records = pool_records(tables, str(anesthesia), canonical_pool)
                nuisance, _ = old_runner._fit_nuisance(old_background, dataset, source_records)
                nuisance_cache[nuisance_key] = nuisance
            record_ids = pool_records(tables, str(anesthesia), [str(target)])
            block = old_runner._block(dataset, record_ids,
                                      nuisance_cache[nuisance_key], old_background)
            expected_indices = np.asarray(
                [idx for rid in record_ids for idx in support.get(rid, [])], dtype=np.int64)
            indices = np.asarray(block.get("indices", []), dtype=np.int64)
            full_prefix = (block.get("status") == old_data.STATUS_OBSERVED
                           and np.array_equal(indices, expected_indices)
                           and not block.get("invalid_rows"))
            if not full_prefix:
                answer = {"status": "incomplete_prefix_support", "block": block,
                          "indices": indices, "record_ids": record_ids}
                prediction_cache[pred_key] = answer
                return answer
            response = np.asarray(block["Y"], dtype=np.float64)
            shift = (np.asarray(block["g"], dtype=np.float64)
                     + runtime["rho"] * np.asarray(block["d"], dtype=np.float64))
            cond = p_conditional(runtime["parts"], block["X_b"], np.zeros_like(response))
            mean = shift + cond["mean"]
            prefix_x = np.stack([
                prefix_covariance(dataset["states"][str(rows[int(index)]["record_id"])]["Z"],
                                  int(rows[int(index)]["current"]))
                for index in indices
            ], axis=0)
            x0 = np.concatenate([np.asarray(block["X_b"], dtype=np.float64), prefix_x], axis=1)
            x1 = np.concatenate([x0, np.asarray(block["d"], dtype=np.float64)], axis=1)
            answer = {
                "status": "ok", "indices": indices, "record_ids": record_ids,
                "X_b": np.asarray(block["X_b"], dtype=np.float64),
                "Y": response, "g": np.asarray(block["g"], dtype=np.float64),
                "d": np.asarray(block["d"], dtype=np.float64),
                "m_P": mean, "e": response - mean,
                "X0": x0, "X1": x1,
                "target_available": np.asarray(block["target_available"], dtype=bool),
                "full_prefix": full_prefix,
            }
            prediction_cache[pred_key] = answer
            return answer

        # Independently reconstruct the 83 inner Q and 19 outer S source stacks.
        shape_fits = selection.get("shape_fits", [])
        inner_fit_rows = [item for item in shape_fits if item.get("fit_kind") == "inner_unique"]
        outer_fit_rows = [item for item in shape_fits if item.get("fit_kind") == "outer_selected"]
        stack_pools = {(str(item["anesthesia"]), tuple(str(a) for a in item["pool_animals"]))
                       for item in shape_fits}
        fit_role_keys = {(str(item["anesthesia"]), tuple(str(a) for a in item["pool_animals"]),
                          str(item["arm"]), float(item["eta"]), str(item["fit_kind"]))
                         for item in shape_fits}
        audit.flag("shape_fit_task_counts", len(inner_fit_rows) == 830
                   and len(outer_fit_rows) == 38 and len(shape_fits) == 868
                   and len(stack_pools) == 102 and len(fit_role_keys) == 868,
                   inner_fits=len(inner_fit_rows), outer_fits=len(outer_fit_rows),
                   total_fits=len(shape_fits), unique_stacks=len(stack_pools),
                   unique_role_free_fit_keys=len(fit_role_keys))
        for anesthesia, pool in sorted(stack_pools):
            parts_by_arm: dict[str, list[np.ndarray]] = {"X0": [], "X1": [], "e": [], "raw_w": []}
            animal_info: dict[str, Any] = {}
            raw_mass: dict[str, float] = {}
            errors_pool: list[np.ndarray] = []
            source_failure: list[dict[str, Any]] = []
            for animal in pool:
                policy_pool = tuple(a for a in pool if a != animal)
                policy = ppolicy_by_pool.get((anesthesia, policy_pool))
                if policy is None or policy.get("status") != "ok":
                    source_failure.append({"animal": animal, "stage": "baseline_policy",
                                           "status": "missing_or_failed_policy"})
                    continue
                pred = policy_predict(anesthesia, policy_pool, animal)
                if pred.get("status") != "ok":
                    source_failure.append({"animal": animal, "stage": "forecast",
                                           "status": pred.get("status")})
                    continue
                indices = np.asarray(pred["indices"], dtype=np.int64)
                labels = np.asarray(pred["target_available"], dtype=bool)
                finite_y = np.isfinite(np.asarray(pred["Y"], dtype=np.float64)).all(axis=1)
                finite_m = np.isfinite(np.asarray(pred["m_P"], dtype=np.float64)).all(axis=1)
                if not (labels.all() and finite_y.all() and finite_m.all()
                        and len(indices) == sum(len(support.get(rid, []))
                                                for rid in pool_records(tables, anesthesia, [animal]))):
                    source_failure.append({"animal": animal, "stage": "source_rows",
                                           "status": "incomplete_primary_pair_support"})
                    continue
                errors = np.asarray(pred["Y"], dtype=np.float64) - np.asarray(pred["m_P"], dtype=np.float64)
                records = list(pred["record_ids"])
                n_records = len(records)
                raw = np.array([
                    1.0 / (len(pool) * n_records
                           * int(tables["transition_counts"][str(rows[int(i)]["record_id"])]))
                    for i in indices
                ], dtype=np.float64)
                if raw.size != indices.size:
                    raise ValueError("source weights do not cover source prediction rows")
                parts_by_arm["X0"].append(np.asarray(pred["X0"], dtype=np.float64))
                parts_by_arm["X1"].append(np.asarray(pred["X1"], dtype=np.float64))
                parts_by_arm["e"].append(errors)
                parts_by_arm["raw_w"].append(raw)
                errors_pool.append(errors)
                raw_mass[animal] = float(raw.sum())
                record_mass = {}
                for rid in records:
                    record_mass[rid] = math.fsum(
                        float(raw[pos]) for pos, idx in enumerate(indices)
                        if str(rows[int(idx)]["record_id"]) == rid)
                animal_info[animal] = {
                    "source_records": records,
                    "policy_identity": str(policy["policy_identity"]),
                    "refit_key": str(policy["refit"]["key"]),
                    "selected": dict(policy["selected"]),
                    "rows": len(indices), "raw_weight_sum": raw_mass[animal],
                    "raw_weight_by_record": record_mass,
                }
                audit.compare("source_animal_raw_mass", raw_mass[animal], 1.0 / len(pool),
                              atol=1e-12, rtol=1e-10,
                              key=f"{anesthesia}:{','.join(pool)}:{animal}")
            if source_failure:
                stack = {"status": "unavailable", "reasons": source_failure,
                         "animals": animal_info}
            else:
                X0 = np.concatenate(parts_by_arm["X0"], axis=0)
                X1 = np.concatenate(parts_by_arm["X1"], axis=0)
                e = np.concatenate(parts_by_arm["e"], axis=0)
                raw_w = np.concatenate(parts_by_arm["raw_w"], axis=0)
                raw_total = float(raw_w.sum())
                w = raw_w / raw_total
                w = w / float(w.sum())
                rms = weighted_rms(e, w)
                identity = shape_stack_identity(dataset, anesthesia, pool, animal_info)
                stack = {"status": "ok", "X0": X0, "X1": X1, "e": e, "raw_w": raw_w,
                         "w": w, "rms": rms, "identity": identity, "animals": animal_info,
                         "rows": len(e), "raw_total": raw_total,
                         "raw_mass_by_animal": raw_mass}
                # Both arms necessarily share exactly the same residual vector/weights/RMS.
                audit.flag("source_shared_error_and_RMS:" + anesthesia + ":" + ",".join(pool),
                           np.array_equal(e, np.concatenate(errors_pool, axis=0))
                           and abs(raw_total - 1.0) <= 1e-12
                           and all(abs(value - 1.0 / len(pool)) <= 1e-12
                                   for value in raw_mass.values()),
                           rows=len(e), raw_weight_sum=raw_total,
                           RMS=rms.tolist(), source_identity=identity)
                if abs(raw_total - 1.0) > 1e-12:
                    audit.flag("source_raw_weight_total:" + anesthesia + ":" + ",".join(pool),
                               False, raw_total=raw_total)
            stack_replay[(anesthesia, pool)] = stack
            stack_summary = {
                "anesthesia": anesthesia, "pool_animals": list(pool),
                "status": stack["status"], "rows": int(stack.get("rows", 0)),
                "raw_weight_sum": finite_or_none(stack.get("raw_total", 0.0)),
                "normalized_weight_sum": (float(stack["w"].sum()) if stack["status"] == "ok" else None),
                "per_animal_raw_weight_sums": stack.get("raw_mass_by_animal", {}),
                "RMS": stack.get("rms", np.asarray([], dtype=float)).tolist()
                    if stack.get("status") == "ok" else None,
                "identity": stack.get("identity"),
                "source_errors_sha256": (hashlib.sha256(np.asarray(stack["e"], dtype="<f8").tobytes()).hexdigest()
                                          if stack.get("status") == "ok" else None),
                "reasons": stack.get("reasons", []),
            }
            stack_replay[(anesthesia, pool)]["summary"] = stack_summary
            universe = list(anesthesia_groups[anesthesia])
            omitted = [animal for animal in universe if animal not in set(pool)]
            if len(omitted) == 1:
                unit = f"{omitted[0]}|{anesthesia}"
                actual_unit = results.get("units", {}).get(unit, {})
                actual_stack = actual_unit.get("stack", {})
                stack_match = actual_stack.get("status") == stack["status"]
                if stack["status"] == "ok":
                    stack_match = stack_match and actual_stack.get("identity") == stack["identity"]
                    stack_match = stack_match and int(actual_stack.get("rows", -1)) == stack["rows"]
                    audit.compare("outer_stack_raw_weight_sum",
                                  actual_stack.get("unnormalized_weight_sum"), stack["raw_total"],
                                  atol=1e-12, rtol=1e-10, key=unit)
                    audit.compare("outer_stack_normalized_weight_sum",
                                  actual_stack.get("weight_sum"), float(stack["w"].sum()),
                                  atol=1e-12, rtol=1e-10, key=unit)
                    audit.compare("outer_stack_RMS", actual_stack.get("rms"),
                                  stack["rms"], atol=TOL["scaler_rms"][0],
                                  rtol=TOL["scaler_rms"][1], key=unit)
                    for animal, mass in stack["raw_mass_by_animal"].items():
                        audit.compare("outer_stack_animal_raw_mass",
                                      actual_stack.get("per_animal_raw_weight_sums", {}).get(animal),
                                      mass, atol=1e-12, rtol=1e-10, key=unit + ":" + animal)
                audit.flag("outer_stack_saved_lineage:" + unit, stack_match,
                           expected_status=stack["status"],
                           actual_status=actual_stack.get("status"),
                           expected_identity=stack.get("identity"),
                           actual_identity=actual_stack.get("identity"))
        audit.flag("source_stack_count_and_completeness",
                   len(stack_replay) == 102,
                   unique_stacks=len(stack_replay),
                   available=sum(item["status"] == "ok" for item in stack_replay.values()),
                   unavailable=[{"anesthesia": k[0], "pool": list(k[1]),
                                 "reasons": v.get("reasons", [])}
                                for k, v in stack_replay.items() if v["status"] != "ok"])
        capture["source_stacks"] = [stack["summary"] for _, stack in sorted(stack_replay.items())]

        # Fit-parameter/source replay: source-only weighted scalers/RMS, model
        # constraints, zero-error-mean product structure, seed diagnostics, and
        # independently recomputed final source joint log likelihood.
        fit_by_key: dict[tuple[str, tuple[str, ...], str, float], Mapping[str, Any]] = {}
        fit_by_identity: dict[str, Mapping[str, Any]] = {}
        run_sha = current_hashes["shape/run.py"]
        model_sha = current_hashes["shape/model.py"]
        eta_grid = (0.05, 0.1, 0.25, 0.5, 1.0)
        for fit in shape_fits:
            anesthesia = str(fit["anesthesia"])
            pool = tuple(str(a) for a in fit["pool_animals"])
            arm = str(fit["arm"])
            eta = float(fit["eta"])
            fit_by_key[(anesthesia, pool, arm, eta)] = fit
            fit_by_identity[str(fit["fit_identity"])] = fit
            stack = stack_replay.get((anesthesia, pool), {"status": "unavailable"})
            expected_identity, expected_identity_payload = shape_fit_identity(
                dataset, anesthesia, pool, arm, eta, stack, run_sha, model_sha)
            identity_ok = (fit.get("fit_identity") == expected_identity
                           and fit.get("identity_payload") == expected_identity_payload)
            audit.flag("shape_fit_role_free_identity:" + anesthesia + ":" + ",".join(pool)
                       + ":" + arm + ":" + str(eta), identity_ok,
                       expected=expected_identity, actual=fit.get("fit_identity"),
                       fit_kind=fit.get("fit_kind"))
            if eta not in eta_grid:
                audit.flag("shape_eta_grid:" + str(fit.get("fit_identity")), False, eta=eta)
            params = fit.get("parameters")
            if fit.get("status") != "ok" or not isinstance(params, Mapping):
                fit_replay.append({"fit_identity": fit.get("fit_identity"),
                                   "status": fit.get("status"),
                                   "expected_stack_status": stack.get("status"),
                                   "failure": fit.get("failure")})
                continue
            expected_keys = {"schema", "pi", "mu_x", "cov_xx", "cov_ee", "feature",
                             "output_scale", "eta", "seed", "diagnostics"}
            structure_ok = set(params) == expected_keys
            audit.flag("shape_zero_mean_product_parameterization:" + str(fit.get("fit_identity")),
                       structure_ok and params.get("schema") ==
                           "toyoshima_residual_cards_shape_mixture_v1",
                       parameter_keys=sorted(params),
                       no_error_mean_or_XE_parameter=structure_ok)
            if stack.get("status") != "ok":
                audit.flag("shape_fit_has_available_source_stack:" + str(fit.get("fit_identity")),
                           False, source_status=stack.get("status"))
                continue
            X = np.asarray(stack[arm], dtype=np.float64)
            e = np.asarray(stack["e"], dtype=np.float64)
            w = np.asarray(stack["w"], dtype=np.float64)
            expected_mu, expected_scale = weighted_scaler(X, w)
            actual_feature = params["feature"]
            audit.compare("source_feature_scaler",
                          np.asarray(actual_feature["mean"], dtype=np.float64), expected_mu,
                          atol=TOL["scaler_rms"][0], rtol=TOL["scaler_rms"][1],
                          key=str(fit.get("fit_identity")) + ":mean")
            audit.compare("source_feature_scaler",
                          np.asarray(actual_feature["scale"], dtype=np.float64), expected_scale,
                          atol=TOL["scaler_rms"][0], rtol=TOL["scaler_rms"][1],
                          key=str(fit.get("fit_identity")) + ":scale")
            expected_rms = weighted_rms(e, w)
            audit.compare("source_output_RMS", np.asarray(params["output_scale"], dtype=np.float64),
                          expected_rms, atol=TOL["scaler_rms"][0],
                          rtol=TOL["scaler_rms"][1], key=str(fit.get("fit_identity")))
            audit.flag("shape_eta_and_seed:" + str(fit.get("fit_identity")),
                       float(params["eta"]) == eta and eta in eta_grid
                       and int(params["seed"]) in range(8),
                       eta=eta, seed=params.get("seed"))
            pi = np.asarray(params["pi"], dtype=np.float64)
            mux = np.asarray(params["mu_x"], dtype=np.float64)
            cxx = np.asarray(params["cov_xx"], dtype=np.float64)
            cee = np.asarray(params["cov_ee"], dtype=np.float64)
            cov_ok = (pi.shape == (2,) and np.isfinite(pi).all()
                      and 0.05 <= pi[0] <= 0.95
                      and abs(float(pi.sum()) - 1.0) <= 1e-14
                      and mux.shape == (2, X.shape[1])
                      and cxx.shape == (2, X.shape[1], X.shape[1])
                      and cee.shape == (2, 2, 2)
                      and np.isfinite(mux).all() and np.isfinite(cxx).all()
                      and np.isfinite(cee).all())
            min_eig_x = []
            min_eig_e = []
            if cov_ok:
                for k in range(2):
                    min_eig_x.append(float(np.linalg.eigvalsh(0.5 * (cxx[k] + cxx[k].T)).min()))
                    min_eig_e.append(float(np.linalg.eigvalsh(0.5 * (cee[k] + cee[k].T)).min()))
                    cov_ok = cov_ok and np.allclose(cxx[k], cxx[k].T, atol=1e-12, rtol=0.0)
                    cov_ok = cov_ok and np.allclose(cee[k], cee[k].T, atol=1e-12, rtol=0.0)
                    cov_ok = cov_ok and min_eig_x[-1] > 0.0 and min_eig_e[-1] > 0.0
            eta_one_candidate = eta == 1.0
            eta_one_identity = np.stack([np.eye(2, dtype=np.float64)] * 2)
            if cov_ok:
                cov_ok = cov_ok and (not eta_one_candidate or np.array_equal(cee, eta_one_identity))
            audit.flag("shape_covariance_and_pi_constraints:" + str(fit.get("fit_identity")),
                       cov_ok, min_eigenvalue_x=min_eig_x, min_eigenvalue_e=min_eig_e,
                       pi=pi.tolist(), eta_one_covariance_is_identity=(
                           not eta_one_candidate or np.array_equal(cee, eta_one_identity)))
            diagnostics = params["diagnostics"]
            attempts = list(diagnostics.get("attempts", []))
            attempts_ok = ([int(item["seed"]) for item in attempts] == list(range(8))
                           and int(diagnostics.get("max_iterations", -1)) == 500
                           and int(diagnostics.get("components", -1)) == 2
                           and float(diagnostics.get("eta", -1.0)) == eta
                           and all(int(item.get("iterations", 0)) <= 500 for item in attempts))
            valid_attempts = [item for item in attempts
                              if item.get("status") == "ok"
                              and item.get("loglik") is not None
                              and math.isfinite(float(item["loglik"]))]
            selected_attempt = (None if not valid_attempts else
                                min(valid_attempts,
                                    key=lambda item: (-float(item["loglik"]), int(item["seed"]))))
            attempts_ok = attempts_ok and selected_attempt is not None
            attempts_ok = attempts_ok and int(params["seed"]) == int(selected_attempt["seed"])
            # Independent weighted source joint log likelihood under the
            # forced-zero product density p(X) p(e; mean 0 | component).
            xz = (X - expected_mu[None, :]) / expected_scale[None, :]
            ez = e / expected_rms[None, :]
            component_logs = []
            for k in range(2):
                component_logs.append(
                    math.log(float(pi[k]))
                    + gaussian_logpdf_rows(xz, np.broadcast_to(mux[k], xz.shape), cxx[k])
                    + gaussian_logpdf_rows(ez, np.zeros_like(ez), cee[k]))
            joint_rows = logsumexp(np.column_stack(component_logs), axis=1)
            joint_ll = float(np.sum(w * joint_rows))
            audit.compare("source_joint_loglik", diagnostics.get("loglik"), joint_ll,
                          atol=1e-9, rtol=1e-10, key=str(fit.get("fit_identity")))
            if selected_attempt is not None:
                audit.compare("source_joint_loglik", selected_attempt.get("loglik"), joint_ll,
                              atol=1e-9, rtol=1e-10,
                              key=str(fit.get("fit_identity")) + ":best_attempt")
            audit.flag("shape_seed_attempt_diagnostics:" + str(fit.get("fit_identity")),
                       attempts_ok, selected_seed=params.get("seed"),
                       best_seed=None if selected_attempt is None else selected_attempt["seed"],
                       valid_attempts=len(valid_attempts), attempts=len(attempts),
                       max_iterations=diagnostics.get("max_iterations"),
                       converged=diagnostics.get("converged"),
                       independent_joint_loglik=joint_ll)
            cee_equal = bool(np.array_equal(cee[0], cee[1])) if cee.shape == (2, 2, 2) else False
            eta_one = eta == 1.0
            fit_replay.append({
                "fit_identity": fit.get("fit_identity"),
                "fit_kind": fit.get("fit_kind"), "anesthesia": anesthesia,
                "pool_animals": list(pool), "arm": arm, "eta": eta,
                "status": fit.get("status"), "seed": int(params["seed"]),
                "attempt_statuses": [{"seed": int(a["seed"]), "status": a["status"],
                                       "iterations": a.get("iterations"),
                                       "loglik": finite_or_none(a.get("loglik"))}
                                      for a in attempts],
                "feature_mean": expected_mu.tolist(), "feature_scale": expected_scale.tolist(),
                "output_RMS": expected_rms.tolist(),
                "independent_source_joint_loglik": joint_ll,
                "stored_source_joint_loglik": finite_or_none(diagnostics.get("loglik")),
                "min_eigenvalue_x": min_eig_x, "min_eigenvalue_e": min_eig_e,
                "pi": pi.tolist(), "error_covariances_equal": cee_equal,
                "eta_one_implies_X_independence": eta_one,
                "independent_error_density_X_invariant": bool(eta_one or cee_equal),
            })
        capture["shape_fit_parameter_replay"] = {
            "fit_count": len(shape_fits), "successful_parameter_count": len(fit_replay),
            "fits": fit_replay,
        }

        audit.flag("fit_identity_index_unique",
                   len(fit_by_identity) == len(shape_fits) == 868,
                   fit_count=len(shape_fits), unique_identity_count=len(fit_by_identity))
        # Replay all 1,660 directed score cells independently. A score's cached
        # parameter identity is role-free; h/v roles remain distinct here.
        directed_cells = selection.get("directed_validation_score_cells", [])
        score_cell_failures: list[dict[str, Any]] = []
        score_cell_max_abs = 0.0
        score_rows_count = 0
        outer_cv_scores: dict[tuple[str, str, str, float], list[float | None]] = defaultdict(list)
        for cell in directed_cells:
            fit_identity = str(cell.get("fit_identity"))
            fit = fit_by_identity.get(fit_identity)
            identity_payload = (fit.get("identity_payload", {})
                                if fit is not None else {})
            anesthesia = str(identity_payload.get("anesthesia", ""))
            outer = str(cell["outer_target_animal"])
            validation = str(cell["validation_animal"])
            pool = tuple(str(a) for a in cell["pool_animals"])
            arm = str(cell["arm"])
            eta = float(cell["eta"])
            key_fit = fit_by_key.get((anesthesia, pool, arm, eta))
            policy = ppolicy_by_pool.get((anesthesia, pool))
            actual_policy_identity = str(cell.get("validation_policy_identity"))
            expected_policy_identity = (str(policy.get("policy_identity")) if policy else None)
            identity_ok = (expected_policy_identity is not None
                           and actual_policy_identity == expected_policy_identity
                           and fit is not None and key_fit is fit
                           and str(identity_payload.get("anesthesia")) == anesthesia
                           and fit_identity == str(fit.get("fit_identity"))
                           and tuple(fit.get("pool_animals", [])) == pool
                           and str(fit.get("arm")) == arm
                           and float(fit.get("eta")) == eta
                           and tuple(cell.get("validation_policy_pool_animals", [])) == pool
                           and list(cell.get("validation_policy_source_records", [])) ==
                               pool_records(tables, anesthesia, pool)
                           and list(cell.get("validation_source_records", [])) ==
                               pool_records(tables, anesthesia, [validation]))
            audit.flag("directed_cell_role_and_Ppolicy_identity:" + outer + ":" + validation
                       + ":" + arm + ":" + str(eta), identity_ok,
                       expected_policy_identity=expected_policy_identity,
                       actual_policy_identity=actual_policy_identity,
                       role_pool=pool)
            pred = policy_predict(anesthesia, pool, validation)
            expected_cell_score: float | None = None
            row_expected: dict[int, float | None] = {}
            row_status_expected: dict[int, str] = {}
            if fit is not None and fit.get("status") == "ok" and isinstance(fit.get("parameters"), Mapping) \
                    and pred.get("status") == "ok":
                params = fit["parameters"]
                X = pred[arm]
                error = np.asarray(pred["e"], dtype=np.float64)
                avail = np.asarray(pred["target_available"], dtype=bool)
                y = np.asarray(pred["Y"], dtype=np.float64)
                m = np.asarray(pred["m_P"], dtype=np.float64)
                for pos, index in enumerate(pred["indices"]):
                    idx = int(index)
                    if not avail[pos]:
                        row_expected[idx] = None
                        row_status_expected[idx] = "target_label_unavailable"
                    elif not np.isfinite(y[pos]).all():
                        row_expected[idx] = None
                        row_status_expected[idx] = "nonfinite_label"
                    elif not np.isfinite(m[pos]).all():
                        row_expected[idx] = None
                        row_status_expected[idx] = "nonfinite_prediction"
                    elif not np.isfinite(error[pos]).all() or not np.isfinite(X[pos]).all():
                        row_expected[idx] = None
                        row_status_expected[idx] = "nonfinite_score_input"
                    else:
                        score = float(-0.5 * shape_logq(params, X[pos], error[pos])[0])
                        row_expected[idx] = score if math.isfinite(score) else None
                        row_status_expected[idx] = "scored" if math.isfinite(score) else "nonfinite_nll2"
                if row_expected and all(value is not None for value in row_expected.values()):
                    expected_cell_score = record_equal_nll(
                        np.asarray([row_expected[int(i)] for i in pred["indices"]], dtype=np.float64),
                        pred["indices"], rows)
            actual_rows = cell.get("row_scores", [])
            actual_by_index = {int(item["index"]): item for item in actual_rows}
            all_rows_match = len(actual_by_index) == len(row_expected)
            for idx, expected_score in row_expected.items():
                actual = actual_by_index.get(idx)
                if actual is None:
                    all_rows_match = False
                    continue
                score_actual = actual.get("nll2")
                score_status = str(actual.get("status"))
                status_expected = row_status_expected[idx]
                if score_status != status_expected:
                    all_rows_match = False
                if expected_score is None and score_actual is None:
                    pass
                elif expected_score is None or score_actual is None:
                    all_rows_match = False
                else:
                    diff = abs(float(score_actual) - expected_score)
                    score_cell_max_abs = max(score_cell_max_abs, diff)
                    score_rows_count += 1
                    allowed = TOL["raw_nll2"][0] + TOL["raw_nll2"][1] * abs(expected_score)
                    audit.compare("directed_shape_raw_nll2", score_actual, expected_score,
                                  atol=TOL["raw_nll2"][0], rtol=TOL["raw_nll2"][1],
                                  key=f"{outer}:{validation}:{arm}:{eta}:{idx}")
                    if diff > allowed:
                        all_rows_match = False
            actual_summary = cell.get("record_equal_raw_nll2")
            audit.compare("directed_shape_record_equal_nll2", actual_summary,
                          expected_cell_score, atol=TOL["raw_nll2"][0],
                          rtol=TOL["raw_nll2"][1],
                          key=f"{outer}:{validation}:{arm}:{eta}")
            if not all_rows_match:
                score_cell_failures.append({"outer": outer, "validation": validation,
                                            "arm": arm, "eta": eta,
                                            "fit_status": cell.get("fit_status"),
                                            "context_status": cell.get("score_status"),
                                            "rows_expected": len(row_expected),
                                            "rows_actual": len(actual_rows)})
            outer_cv_scores[(anesthesia, outer, arm, eta)].append(expected_cell_score)
            directed_replay.append({
                "outer_target_animal": outer, "validation_animal": validation,
                "anesthesia": anesthesia, "pool_animals": list(pool), "arm": arm,
                "eta": eta, "fit_identity": cell.get("fit_identity"),
                "validation_policy_identity": expected_policy_identity,
                "rows": len(row_expected), "expected_record_equal_raw_nll2": expected_cell_score,
                "actual_record_equal_raw_nll2": finite_or_none(actual_summary),
                "max_abs_raw_row_nll2_difference": max((
                    abs(float(actual_by_index[idx]["nll2"]) - float(value))
                    for idx, value in row_expected.items()
                    if value is not None and idx in actual_by_index
                    and actual_by_index[idx].get("nll2") is not None), default=0.0),
                "all_rows_match": all_rows_match,
            })
        directed_context_count = len({(str(cell["anesthesia"]),
                                       str(cell["outer_target_animal"]),
                                       str(cell["validation_animal"]))
                                      for cell in directed_replay})
        audit.flag("all_directed_shape_score_cells_replayed",
                   len(directed_cells) == 1660 and directed_context_count == 166
                   and not score_cell_failures,
                   directed_contexts=directed_context_count, expected_contexts=166,
                   directed_cells=len(directed_cells), expected_cells=1660,
                   numeric_row_scores=score_rows_count,
                   max_abs_raw_nll2_difference=score_cell_max_abs,
                   failures=score_cell_failures[:20])
        # Verify strict larger-eta selection per held animal and arm from the
        # independently recomputed directed score cells.
        eta_selection_replay = []
        for unit, unit_result in results.get("units", {}).items():
            anesthesia = str(unit_result["anesthesia"])
            outer = str(unit_result["target_animal"])
            source = [animal for animal in anesthesia_groups[anesthesia] if animal != outer]
            for arm in ("X0", "X1"):
                vals_by_eta: dict[float, list[float | None]] = {
                    eta: outer_cv_scores.get((anesthesia, outer, arm, eta), [])
                    for eta in eta_grid
                }
                means: dict[float, float | None] = {}
                valid: dict[float, float] = {}
                for eta, vals in vals_by_eta.items():
                    if len(vals) != len(source) or any(v is None for v in vals):
                        means[eta] = None
                    else:
                        mean = math.fsum(float(v) for v in vals) / len(vals)
                        means[eta] = mean
                        valid[eta] = mean
                ordered_eta = sorted(valid.items(), key=lambda item: (item[1], -item[0]))
                expected_eta = None if not ordered_eta else ordered_eta[0][0]
                winner_margin = (None if len(ordered_eta) < 2 else
                                 float(ordered_eta[1][1] - ordered_eta[0][1]))
                actual_choice = unit_result.get("eta", {}).get(arm, {})
                actual_eta = actual_choice.get("eta")
                actual_eta = None if actual_eta is None else float(actual_eta)
                actual_score = actual_choice.get("score")
                expected_score = None if expected_eta is None else means[expected_eta]
                audit.compare("outer_eta_selected_validation_score", actual_score,
                              expected_score, atol=TOL["raw_nll2"][0],
                              rtol=TOL["raw_nll2"][1], key=str(unit) + ":" + arm)
                actual_candidates = actual_choice.get("candidates", {})
                candidate_keys = {float(str(key).removeprefix("eta=")): value
                                  for key, value in actual_candidates.items()}
                candidate_match = set(candidate_keys) == set(means)
                for eta_key, value in means.items():
                    stored = candidate_keys.get(eta_key)
                    if value is None and stored is None:
                        continue
                    if value is None or stored is None:
                        candidate_match = False
                    elif abs(float(value) - float(stored)) > (
                            TOL["raw_nll2"][0] + TOL["raw_nll2"][1] * abs(value)):
                        candidate_match = False
                audit.flag("strict_eta_selection:" + str(unit),
                           expected_eta == actual_eta and candidate_match,
                           arm=arm, expected_eta=expected_eta, actual_eta=actual_eta,
                           winner_margin=winner_margin,
                           candidate_means={str(k): v for k, v in means.items()})
                eta_selection_replay.append({"unit": unit, "arm": arm,
                                             "expected_eta": expected_eta,
                                             "actual_eta": actual_eta,
                                             "winner_margin": winner_margin,
                                             "candidate_means": {str(k): v for k, v in means.items()},
                                             "actual_candidate_means": actual_candidates,
                                             "selected_score_expected": expected_score,
                                             "selected_score_actual": actual_score})
        capture["directed_validation_replay"] = {
            "directed_contexts": len({(x["anesthesia"], x["outer_target_animal"],
                                       x["validation_animal"])
                                      for x in directed_replay}),
            "numeric_row_scores": score_rows_count,
            "max_abs_raw_nll2_difference": score_cell_max_abs,
            "cells": directed_replay,
            "eta_selection": eta_selection_replay,
        }

        # Outer held-animal row scores on original selected full-P mean only.
        # No H_mean outcome is referenced or used for this calculation.
        expected_outer: dict[int, dict[str, Any]] = {}
        eta_distribution: dict[str, Counter] = {"X0": Counter(), "X1": Counter()}
        all_finite = True
        max_m_error = 0.0
        max_score_error = 0.0
        outer_fit_failures = []
        for unit, unit_result in results.get("units", {}).items():
            anesthesia = str(unit_result["anesthesia"])
            target = str(unit_result["target_animal"])
            anchor = anchor_by_unit.get(str(unit))
            if anchor is None or anchor.get("parts") is None:
                outer_fit_failures.append({"unit": unit, "stage": "anchor_missing"})
                continue
            # Original P anchors are not Ppolicy(Q); recompute G only, then use
            # exact old selected anchor model, preserving its fixed rho/eta.
            records = pool_records(tables, anesthesia, [target])
            nuisance_key = ("anchor", anesthesia, tuple(anchor["pool"]))
            if nuisance_key not in nuisance_cache:
                source_records = pool_records(tables, anesthesia, anchor["pool"])
                nuisance_cache[nuisance_key] = old_runner._fit_nuisance(
                    old_background, dataset, source_records)[0]
            block = old_runner._block(dataset, records, nuisance_cache[nuisance_key], old_background)
            indices = np.asarray(block.get("indices", []), dtype=np.int64)
            if block.get("status") != old_data.STATUS_OBSERVED:
                outer_fit_failures.append({"unit": unit, "stage": "target_prefix", "status": block.get("status")})
                continue
            Xb = np.asarray(block["X_b"], dtype=np.float64)
            Y = np.asarray(block["Y"], dtype=np.float64)
            g = np.asarray(block["g"], dtype=np.float64)
            d = np.asarray(block["d"], dtype=np.float64)
            cond = p_conditional(anchor["parts"], Xb, np.zeros_like(Y))
            mP = g + anchor["rho"] * d + cond["mean"]
            pref = np.stack([prefix_covariance(
                dataset["states"][str(rows[int(idx)]["record_id"])]["Z"],
                int(rows[int(idx)]["current"])) for idx in indices], axis=0)
            X0 = np.concatenate([Xb, pref], axis=1)
            X1 = np.concatenate([X0, d], axis=1)
            e = Y - mP
            eta_by_arm = {}
            params_by_arm = {}
            for arm in ("X0", "X1"):
                selected_eta = unit_result.get("eta", {}).get(arm, {}).get("eta")
                if selected_eta is None:
                    params_by_arm[arm] = None
                    continue
                eta_value = float(selected_eta)
                eta_distribution[arm][str(eta_value)] += 1
                fit = fit_by_key.get((anesthesia, tuple(
                    animal for animal in anesthesia_groups[anesthesia] if animal != target),
                    arm, eta_value))
                params_by_arm[arm] = (fit.get("parameters") if fit and fit.get("status") == "ok"
                                      else None)
                eta_by_arm[arm] = eta_value
            for pos, idx_value in enumerate(indices):
                idx = int(idx_value)
                label_finite = bool(np.isfinite(Y[pos]).all())
                pred_finite = bool(np.isfinite(mP[pos]).all())
                score_expected: dict[str, float | None] = {}
                status_expected: dict[str, str] = {}
                for arm, X in (("X0", X0), ("X1", X1)):
                    params = params_by_arm[arm]
                    if not label_finite:
                        score_expected[arm] = None
                        status_expected[arm] = "target_label_unavailable" if not block["target_available"][pos] else "nonfinite_label"
                    elif not pred_finite:
                        score_expected[arm] = None
                        status_expected[arm] = "nonfinite_prediction"
                    elif params is None:
                        score_expected[arm] = None
                        status_expected[arm] = "shape_fit_unavailable"
                    else:
                        score = float(-0.5 * shape_logq(params, X[pos], e[pos])[0])
                        score_expected[arm] = score if math.isfinite(score) else None
                        status_expected[arm] = "scored" if math.isfinite(score) else "nonfinite_nll2"
                expected_outer[idx] = {"unit": unit, "record_id": str(rows[idx]["record_id"]),
                                       "animal": str(rows[idx]["animal"]), "target": int(rows[idx]["target"]),
                                       "m_P": mP[pos].tolist() if pred_finite else None,
                                       "Y": Y[pos].tolist(), "e": e[pos].tolist(),
                                       "nll_X0": score_expected["X0"], "nll_X1": score_expected["X1"],
                                       "status_X0": status_expected["X0"],
                                       "status_X1": status_expected["X1"],
                                       "weight": row_weight[str(rows[idx]["record_id"])],
                                       "eta_X0": eta_by_arm.get("X0"),
                                       "eta_X1": eta_by_arm.get("X1")}
            # Check the unit's exact original-P anchor reference copied into result.
            stored_base = unit_result.get("baseline", {})
            audit.flag("result_anchor_no_reselection:" + str(unit),
                       stored_base.get("job_key") == anchor["job"]["key"]
                       and float(stored_base.get("rho")) == anchor["rho"]
                       and float(stored_base.get("eta")) == anchor["eta"]
                       and list(stored_base.get("source_records", [])) == anchor["job"]["source_records"],
                       job_key=anchor["job"]["key"], rho=anchor["rho"], eta=anchor["eta"])
        for idx, expected in expected_outer.items():
            actual = published_rows[idx]
            audit.compare("outer_original_P_mean", actual.get("m_P"), expected["m_P"],
                          atol=TOL["conditional_mean"][0], rtol=TOL["conditional_mean"][1],
                          key=str(idx))
            for arm, field in (("X0", "nll_X0"), ("X1", "nll_X1")):
                actual_score = actual.get(field)
                expected_score = expected[field]
                audit.compare("outer_shape_raw_nll2", actual_score, expected_score,
                              atol=TOL["raw_nll2"][0], rtol=TOL["raw_nll2"][1],
                              key=f"{idx}:{arm}")
                actual_status = str(actual.get(field + "_status"))
                if actual_status != expected["status_" + arm]:
                    audit.flag("outer_status:" + str(idx) + ":" + arm, False,
                               actual=actual_status, expected=expected["status_" + arm])
            max_m_error = max(max_m_error, float(np.max(np.abs(
                np.asarray(actual["m_P"], dtype=np.float64)
                - np.asarray(expected["m_P"], dtype=np.float64))))
                if actual.get("m_P") is not None and expected["m_P"] is not None else 0.0)
            for field in ("nll_X0", "nll_X1"):
                if actual.get(field) is not None and expected[field] is not None:
                    max_score_error = max(max_score_error,
                                          abs(float(actual[field]) - float(expected[field])))
            outer_rows_replay.append({"index": idx, **expected,
                                      "actual_m_P": actual.get("m_P"),
                                      "actual_nll_X0": actual.get("nll_X0"),
                                      "actual_nll_X1": actual.get("nll_X1"),
                                      "actual_status": actual.get("status"),
                                      "actual_X0_status": actual.get("nll_X0_status"),
                                      "actual_X1_status": actual.get("nll_X1_status")})
            for arm, field in (("X0", "nll_X0"), ("X1", "nll_X1")):
                all_finite = all_finite and (expected[field] is not None
                                             and math.isfinite(float(expected[field])))
        audit.flag("outer_full_registered_rows_replayed",
                   len(expected_outer) == len(rows) == 1176,
                   expected=1176, replayed=len(expected_outer),
                   mean_max_abs_error=max_m_error,
                   score_max_abs_error=max_score_error,
                   unavailable_units=outer_fit_failures)
        capture["outer_row_replay"] = {
            "rows": len(outer_rows_replay), "max_abs_m_P_error": max_m_error,
            "max_abs_score_error": max_score_error,
            "eta_distribution": {arm: dict(counter) for arm, counter in eta_distribution.items()},
            "unit_failures": outer_fit_failures,
            "rows_detail": outer_rows_replay,
        }

        # Fixed-support overall, anesthesia, animal means and finite extremes.
        expected_contrast = None
        if len(expected_outer) == 1176 and all(
                expected_outer[i]["nll_X0"] is not None and expected_outer[i]["nll_X1"] is not None
                for i in range(1176)):
            expected_contrast = math.fsum(
                row_weight[str(rows[i]["record_id"])]
                * (float(expected_outer[i]["nll_X1"]) - float(expected_outer[i]["nll_X0"]))
                for i in range(1176))
        recorded_contrast = results.get("contrast", {})
        audit.compare("primary_full_support_contrast", recorded_contrast.get("value"),
                      expected_contrast, atol=TOL["contrast"][0],
                      rtol=TOL["contrast"][1], key="delta_shape_d_vs_prefix")
        required_missing = [i for i in range(1176) if i not in expected_outer
                            or expected_outer[i]["nll_X0"] is None
                            or expected_outer[i]["nll_X1"] is None]
        audit.flag("primary_contrast_fixed_support_no_renormalization",
                   (recorded_contrast.get("value") is None if required_missing else
                    recorded_contrast.get("value") is not None)
                   and int(recorded_contrast.get("registered_rows", -1)) == 1176
                   and int(recorded_contrast.get("missing_rows", -1)) == len(required_missing),
                   expected_missing_rows=len(required_missing),
                   actual_missing_rows=recorded_contrast.get("missing_rows"),
                   contrast=recorded_contrast.get("value"))
        per_arm_expected: dict[str, float | None] = {}
        for arm, field in (("X0", "nll_X0"), ("X1", "nll_X1")):
            missing = [idx for idx in range(1176)
                       if idx not in expected_outer or expected_outer[idx][field] is None]
            value = None if missing else math.fsum(
                row_weight[str(rows[idx]["record_id"])] * float(expected_outer[idx][field])
                for idx in range(1176))
            per_arm_expected[arm] = value
            got = results.get("per_arm", {}).get(arm, {})
            audit.compare("outer_per_arm_fixed_weight_mean", got.get("mean"), value,
                          atol=TOL["contrast"][0], rtol=TOL["contrast"][1], key=arm)
            audit.flag("outer_per_arm_full_support:" + arm,
                       int(got.get("required_rows", -1)) == 1176
                       and int(got.get("missing_rows", -1)) == len(missing)
                       and (got.get("mean") is None if missing else got.get("mean") is not None),
                       expected_missing=len(missing), actual_missing=got.get("missing_rows"))
        def group_mean(indices: Sequence[int], field: str) -> float | None:
            if not indices or any(i not in expected_outer or expected_outer[i][field] is None
                                  for i in indices):
                return None
            total = math.fsum(row_weight[str(rows[i]["record_id"])] for i in indices)
            return math.fsum(row_weight[str(rows[i]["record_id"])]
                             * float(expected_outer[i][field]) for i in indices) / total
        summary_rows = [
            {
                "unit": rows[idx].get("unit"),
                "animal": rows[idx].get("animal"),
                "weight": row_weight[str(rows[idx]["record_id"])],
                "nll_X0": expected_outer.get(idx, {}).get("nll_X0"),
                "nll_X1": expected_outer.get(idx, {}).get("nll_X1"),
            }
            for idx in range(len(rows))
        ]
        anesthesia_summary = build_anesthesia_descriptives(summary_rows)
        partition = anesthesia_summary["partition"]
        audit.flag("anesthesia_row_unit_partition", partition["valid"],
                   row_count=len(rows), group_counts=partition["group_counts"],
                   group_weight_mass=partition["group_weight_mass"],
                   total_weight_mass=partition["total_weight_mass"],
                   malformed_rows=partition["malformed_rows"])
        audit.compare("anesthesia_partition_total_weight",
                      partition["total_weight_mass"], 1.0,
                      atol=TOL["row_weight"][0], rtol=0.0)
        for anesthesia, expected_mass in (("0", 10 / 17), ("1", 7 / 17)):
            audit.compare(f"anesthesia_partition_weight_mass_{anesthesia}",
                          partition["group_weight_mass"].get(anesthesia, 0.0),
                          expected_mass, atol=TOL["row_weight"][0], rtol=0.0)
        anesthesia_summaries = anesthesia_summary["anesthesia"]
        animal_summaries = anesthesia_summary["animal_unit"]
        extreme = []
        for idx, entry in expected_outer.items():
            if entry["e"] is None or not np.isfinite(np.asarray(entry["e"], dtype=np.float64)).all():
                continue
            e_norm = float(np.linalg.norm(np.asarray(entry["e"], dtype=np.float64)))
            delta = (None if entry["nll_X0"] is None or entry["nll_X1"] is None else
                     float(entry["nll_X1"]) - float(entry["nll_X0"]))
            extreme.append({"index": idx, "record_id": entry["record_id"],
                            "animal": entry["animal"], "target": entry["target"],
                            "error_norm": e_norm, "nll_X0": entry["nll_X0"],
                            "nll_X1": entry["nll_X1"], "delta": delta,
                            "weighted_delta_contribution": (None if delta is None else
                                entry["weight"] * delta)})
        capture["descriptive_and_extremes"] = {
            "overall_fixed_weight_means": per_arm_expected,
            "anesthesia_fixed_weight_means": anesthesia_summaries,
            "animal_unit_fixed_weight_means": animal_summaries,
            "anesthesia_partition": partition,
            "animal_unit_weight_rule": (
                "Within each animal×AN unit, retain the frozen target-row weights "
                "and normalize only within that unit; descriptive only, not an "
                "equal-animal aggregate or an additional estimand."
            ),
            "top_abs_error_norm": sorted(extreme, key=lambda x: x["error_norm"], reverse=True)[:10],
            "top_nll_X0": sorted(extreme, key=lambda x: float("-inf") if x["nll_X0"] is None else x["nll_X0"], reverse=True)[:10],
            "top_nll_X1": sorted(extreme, key=lambda x: float("-inf") if x["nll_X1"] is None else x["nll_X1"], reverse=True)[:10],
            "top_abs_weighted_delta_contribution": sorted(
                [x for x in extreme if x["weighted_delta_contribution"] is not None],
                key=lambda x: abs(x["weighted_delta_contribution"]), reverse=True)[:10],
        }
        # Preserve rowwise label/prediction/status lineage, including any
        # forecast whose future Y is unavailable; never drop an origin.
        for i, row in enumerate(published_rows):
            row_status_ledger.append({"index": i, "record_id": row.get("record_id"),
                                      "status": row.get("status"),
                                      "m_P_available": row.get("m_P") is not None,
                                      "label_available": all(value is not None for value in row.get("Y", [])),
                                      "nll_X0_status": row.get("nll_X0_status"),
                                      "nll_X1_status": row.get("nll_X1_status"),
                                      "nll_X0": row.get("nll_X0"),
                                      "nll_X1": row.get("nll_X1")})
        capture["NA_ledger"] = {
            "registered_rows": len(published_rows),
            "missing_X0": [i for i, row in enumerate(published_rows) if row.get("nll_X0") is None],
            "missing_X1": [i for i, row in enumerate(published_rows) if row.get("nll_X1") is None],
            "missing_common_mean": [i for i, row in enumerate(published_rows) if row.get("m_P") is None],
            "rows": row_status_ledger,
        }

        # Cache integrity summary and all exact job/file identities encountered.
        cache_manifest = [{"key": key, "path": value["path"], "sha256": value["sha256"],
                           "source": value["source"], "status": value["status"]}
                          for key, value in sorted(cache_index.items())]
        cache_counts = Counter(item["source"] for item in cache_manifest)
        cache_identity_failures = [item for item in cache_manifest
                                   if item["source"] in {"new", "legacy"}
                                   and not item.get("identity_ok", True)]
        capture["P_cache_replay"] = {
            "unique_payloads_read": len(cache_manifest),
            "source_counts": dict(cache_counts),
            "cache_manifest_sha256": hash_json(cache_manifest),
            "identity_failures": cache_identity_failures[:20],
            "entries": cache_manifest,
        }
        audit.flag("read_only_P_cache_identity", not cache_identity_failures
                   and not any(item["source"] == "missing" for item in cache_manifest),
                   payloads=len(cache_manifest), sources=dict(cache_counts),
                   manifest_sha256=hash_json(cache_manifest),
                   failures=cache_identity_failures[:10])
        capture["counts"] = {
            "registered_rows": len(rows), "full_P_anchors": len(anchor_records),
            "Ppolicy_count": len(p_policies), "pair_Ppolicy_reused": 83,
            "triple_Ppolicy_replayed": len(candidate_replay),
            "triple_directed_candidate_scores": p_cv_score_count,
            "source_stacks": len(stack_replay),
            "inner_shape_fits": len(inner_fit_rows), "outer_shape_fits": len(outer_fit_rows),
            "shape_fits": len(shape_fits), "directed_validation_cells": len(directed_cells),
            "outer_scored_rows": len(expected_outer),
        }
        forbidden = [name for name in sys.modules
                     if any(name == prefix or name.startswith(prefix + ".")
                            for prefix in FORBIDDEN_PREFIXES)]
        audit.flag("no_producer_imports", not forbidden, modules=forbidden)
        audit.finish_metrics()
        capture["checks"] = audit.checks
        capture["metrics"] = audit.metrics
        capture["status"] = "match" if not audit.failures else "mismatch"
        capture["finished_utc"] = utc_now()
        capture["failure_count"] = len(audit.failures)
        capture["failures"] = audit.failures
    except Exception as error:  # capture an actionable audit failure, do not hide it
        capture["status"] = "audit_error"
        capture["error"] = {"type": type(error).__name__, "message": str(error),
                            "traceback": traceback.format_exc()}
        capture["finished_utc"] = utc_now()
        capture["checks"] = audit.checks
        capture["metrics"] = audit.metrics
        capture["failure_count"] = None

    REVIEW.mkdir(parents=True, exist_ok=True)
    CAPTURE.write_text(json.dumps(json_clean(capture), sort_keys=True, indent=2,
                                  ensure_ascii=False, allow_nan=False) + "\n",
                       encoding="utf-8")
    print(json.dumps({"capture": str(CAPTURE.relative_to(ROOT)),
                      "status": capture.get("status"),
                      "failure_count": capture.get("failure_count"),
                      "counts": capture.get("counts"),
                      "capture_sha256": sha256(CAPTURE)},
                     sort_keys=True, ensure_ascii=False))
    return 0 if capture.get("status") == "match" else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--refresh-an-partition"]:
        raise SystemExit(refresh_anesthesia_partition())
    raise SystemExit(main())
