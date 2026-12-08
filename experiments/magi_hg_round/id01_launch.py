"""Synthetic ID0/ID1 identification for the frozen MAGI-HG launch.

The lane is deliberately dimensionless.  It does not read an animal, fish,
human, stimulation or Blind-6 outcome.  ID0 checks exact linear-system
identifiability and finite-sample replacement behaviour; ID1 runs the frozen
paired true/pseudo Monte Carlo for baseline and response-kernel contrasts.

Run the frozen lane with::

    python -m experiments.magi_hg_round.id01_launch

The common :mod:`experiments.magi_hg_round.launch_contract` helper loads the
pinned protocol and writes the exclusive ``id`` artifact.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from math import ceil, sqrt
from pathlib import Path
import sys
from typing import Iterable, Sequence

import numpy as np

from .launch_contract import ROOT, load_protocol, write_artifact

Z95 = 1.959963984540054
EPS = 1e-12

INTERPRETATION_LIMITS = [
    "Synthetic only: no fish, mouse, human, stimulation or Blind-6 outcome is read or scored.",
    "ID0 demonstrates exact within-model recovery and observation-equivalent similarity transforms; it is not evidence about a biological generative model.",
    "ID0 replacement deltas are oracle-latent one-at-a-time synthetic ablations, not causal attribution for any historical biological result.",
    "ID1 contrasts are conditional on the frozen simulator, fixed kernels, normalized residual variance and declared SNR grid; they are not a biological noise floor.",
    "SNR is normalized as per-bin response power divided by unit stationary residual variance; no post hoc rescaling of a cell is allowed.",
    "Monte Carlo intervals are binomial Wilson intervals over synthetic replicates and do not include simulator-model uncertainty.",
    "A null threshold means no registered SNR level met the frozen engineering rule; no interpolation or lower-SNR extrapolation is performed.",
    "The two-region latent state and interaction are synthetic nuisance constructions; missing or weakly observed directions are not imputed from real data.",
]


# ---------------------------------------------------------------------------
# small numerical helpers
# ---------------------------------------------------------------------------


def _max_abs(a: np.ndarray, b: np.ndarray | None = None) -> float:
    return float(np.max(np.abs(a if b is None else a - b)))


def _rank(a: np.ndarray, *extra: np.ndarray, tol: float = 1e-10) -> int:
    stacked = np.vstack((a, *extra)) if extra else a
    return int(np.linalg.matrix_rank(stacked, tol=tol))


def _wilson95(passes: int, n: int) -> list[float]:
    """Two-sided Wilson score interval for a binomial rate."""
    if n <= 0:
        raise ValueError("Wilson interval requires at least one replicate")
    p = passes / n
    denom = 1.0 + Z95 * Z95 / n
    centre = (p + Z95 * Z95 / (2.0 * n)) / denom
    half = Z95 * sqrt(p * (1.0 - p) / n + Z95 * Z95 / (4.0 * n * n)) / denom
    return [float(max(0.0, centre - half)), float(min(1.0, centre + half))]


def _rate_summary(passes: int, n: int) -> dict:
    p = passes / n if n else 0.0
    return {
        "passes": int(passes),
        "n": int(n),
        "rate": float(p),
        "wilson95": _wilson95(passes, n),
        "mc_standard_error": float(sqrt(p * (1.0 - p) / n)) if n else None,
    }


def _mean_summary(values: Iterable[float]) -> dict:
    x = np.asarray(list(values), dtype=float)
    if x.size == 0:
        return {"n": 0, "mean": None, "sd": None, "q05": None, "q50": None, "q95": None}
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if x.size > 1 else 0.0
    half = Z95 * sd / sqrt(x.size)
    return {
        "n": int(x.size),
        "mean": mean,
        "sd": sd,
        "mc_mean_ci95": [mean - half, mean + half],
        "q05": float(np.quantile(x, 0.05)),
        "q50": float(np.quantile(x, 0.50)),
        "q95": float(np.quantile(x, 0.95)),
    }


def _lstsq(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    return coef


# ---------------------------------------------------------------------------
# ID0: exact recovery and observation equivalence
# ---------------------------------------------------------------------------


def _two_region_system() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.array([[0.82, 0.11], [-0.06, 0.76]], dtype=float)
    b = np.array([[1.00, 0.25], [0.35, 0.90]], dtype=float)
    c = np.array([[1.00, 0.35], [0.15, 0.95]], dtype=float)
    assert np.max(np.abs(np.linalg.eigvals(a))) < 1.0
    assert abs(np.linalg.det(c)) > 0.1
    return a, b, c


def _simulate_linear(
    a: np.ndarray,
    b: np.ndarray,
    u: np.ndarray,
    x0: np.ndarray,
    *,
    c: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    n = len(u)
    x = np.empty((n + 1, a.shape[0]), dtype=float)
    x[0] = x0
    for t in range(n):
        x[t + 1] = a @ x[t] + b @ u[t]
    y = None if c is None else x[:-1] @ c.T
    return x, y


def exact_full_observation(seed: int, steps: int = 512) -> dict:
    """Recover A, B, C and x0 exactly from full state observations."""
    a, b, c = _two_region_system()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 17]))
    u = rng.uniform(0.15, 1.00, size=(steps, 2))
    x0 = np.array([0.40, -0.20], dtype=float)
    x, y = _simulate_linear(a, b, u, x0, c=c)

    reg = np.column_stack((x[:-1], u))
    coef = _lstsq(reg, x[1:])
    a_hat, b_hat = coef[:2].T, coef[2:].T
    c_hat = _lstsq(x[:-1], y).T
    x0_hat = np.linalg.solve(c_hat, y[0])

    gram = u.T @ u
    errors = {
        "transition_max_abs": _max_abs(a_hat, a),
        "input_gain_max_abs": _max_abs(b_hat, b),
        "decoder_max_abs": _max_abs(c_hat, c),
        "initial_state_max_abs": _max_abs(x0_hat, x0),
    }
    return {
        "steps": int(steps),
        "input": {
            "all_entries_positive": bool(np.all(u > 0.0)),
            "total_energy": float(np.sum(u * u)),
            "gram": gram.tolist(),
            "rank": _rank(gram),
            "min_eigenvalue": float(np.linalg.eigvalsh(gram)[0]),
        },
        "recovery": errors,
        "exact": bool(max(errors.values()) < 1e-9),
        "truth": {"A": a.tolist(), "B": b.tolist(), "C": c.tolist(), "x0": x0.tolist()},
    }


def similarity_transform(seed: int, steps: int = 512) -> dict:
    """Show the T-similarity orbit has identical observations but different parameters."""
    a, b, c = _two_region_system()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 17]))
    u = rng.uniform(0.15, 1.00, size=(steps, 2))
    x0 = np.array([0.40, -0.20], dtype=float)
    x, y = _simulate_linear(a, b, u, x0, c=c)

    t = np.array([[1.25, -0.45], [0.30, 0.90]], dtype=float)
    inv = np.linalg.inv(t)
    a_t, b_t, c_t = t @ a @ inv, t @ b, c @ inv
    x_t = x @ t.T
    y_t = x_t[:-1] @ c_t.T

    reg = np.column_stack((x_t[:-1], u))
    coef = _lstsq(reg, x_t[1:])
    a_hat = coef[:2].T
    b_hat = coef[2:].T
    c_hat = _lstsq(x_t[:-1], y_t).T
    recovered = {
        "transition_max_abs": _max_abs(a_hat, a_t),
        "input_gain_max_abs": _max_abs(b_hat, b_t),
        "decoder_max_abs": _max_abs(c_hat, c_t),
    }
    return {
        "T": t.tolist(),
        "condition_number": float(np.linalg.cond(t)),
        "transformed": {"A": a_t.tolist(), "B": b_t.tolist(), "C": c_t.tolist()},
        "max_output_difference": _max_abs(y_t, y),
        "max_latent_state_difference": _max_abs(x_t, x),
        "parameter_discrepancy": {
            "transition": _max_abs(a_t, a),
            "input_gain": _max_abs(b_t, b),
            "decoder": _max_abs(c_t, c),
        },
        "recovery_of_transformed": recovered,
        "output_equivalent": bool(_max_abs(y_t, y) < 1e-10),
        "parameters_equal": bool(max(_max_abs(a_t, a), _max_abs(b_t, b), _max_abs(c_t, c)) < 1e-10),
        "latent_state_equal": bool(_max_abs(x_t, x) < 1e-10),
        "interpretation": (
            "Both systems generate the same observed sequence with the same input. "
            "Without an observation of the latent state, the similarity orbit is not "
            "distinguishable from outputs; latent parameters are not identified."
        ),
    }


def _designs(n_steps: int) -> dict[str, np.ndarray]:
    if n_steps % 2:
        raise ValueError("equal-energy design requires an even number of steps")
    signs = np.ones(n_steps, dtype=float)
    signs[1::2] = -1.0
    rank1 = signs[:, None] * np.array([[1.0, 1.0]]) / sqrt(2.0)
    full = np.empty((n_steps, 2), dtype=float)
    full[0::2] = np.array([[1.0, 1.0]]) / sqrt(2.0)
    full[1::2] = np.array([[1.0, -1.0]]) / sqrt(2.0)
    zero = np.zeros((n_steps, 2), dtype=float)
    return {"rank1": rank1, "full_rank": full, "zero_energy": zero}


def _fisher_record(u: np.ndarray) -> dict:
    fisher = u.T @ u
    eig = np.linalg.eigvalsh(fisher)
    rank = _rank(fisher)
    _, _, vh = np.linalg.svd(fisher)
    null_vectors = []
    if rank < u.shape[1]:
        for row in vh[rank:]:
            if np.linalg.norm(row) > 1e-12:
                null_vectors.append((row / np.linalg.norm(row)).tolist())
    return {
        "total_energy": float(np.sum(u * u)),
        "fisher": fisher.tolist(),
        "eigenvalues_descending": eig[::-1].tolist(),
        "rank": rank,
        "condition_number": None if rank < u.shape[1] else float(eig[-1] / eig[0]),
        "null_directions": null_vectors,
        "null_response_norm": [float(np.linalg.norm(fisher @ np.asarray(v))) for v in null_vectors],
        "zero_direction": bool(rank < u.shape[1]),
    }


def equal_energy_fisher(n_steps: int = 256) -> dict:
    """Compare equal-energy rank-one and full-rank input information."""
    designs = _designs(n_steps)
    records = {name: _fisher_record(u) for name, u in designs.items()}
    rank1, full, zero = records["rank1"], records["full_rank"], records["zero_energy"]
    return {
        "steps": int(n_steps),
        "noise_variance": 1.0,
        "definition": "Fisher for a directly observed two-region state with unit measurement noise: F = sum_t u_t u_t^T / sigma^2.",
        "designs": records,
        "equal_energy": bool(
            abs(rank1["total_energy"] - full["total_energy"]) < 1e-12
            and abs(rank1["total_energy"] - n_steps) < 1e-12
        ),
        "rank1_vs_full": {
            "rank1_rank": rank1["rank"],
            "full_rank": full["rank"],
            "rank1_is_singular": rank1["rank"] < 2,
            "full_is_nonsingular": full["rank"] == 2,
            "equal_energy_by_construction": True,
        },
        "zero_energy_case": {
            "rank": zero["rank"],
            "fisher": zero["fisher"],
            "interpretation": "No input direction is excited, so all input-gain parameters have zero Fisher information.",
        },
    }


def _observability(a: np.ndarray, c: np.ndarray, n: int = 2) -> np.ndarray:
    blocks = [c]
    for _ in range(1, n):
        blocks.append(blocks[-1] @ a)
    return np.vstack(blocks)


def _output_jacobian(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    x0: np.ndarray,
    u: np.ndarray,
    parameter: str,
) -> np.ndarray:
    """Exact derivative of the observed trajectory wrt one scalar parameter."""
    n = len(u)
    x = _simulate_linear(a, b, u, x0)[0]
    dx = np.zeros_like(x0, dtype=float)
    rows = []
    for t in range(n):
        rows.append(c @ dx)
        if parameter.startswith("B"):
            r, col = int(parameter[1]), int(parameter[2])
            d_b = np.zeros_like(b)
            d_b[r, col] = 1.0
            dx = a @ dx + d_b @ u[t]
        elif parameter.startswith("A"):
            r, col = int(parameter[1]), int(parameter[2])
            d_a = np.zeros_like(a)
            d_a[r, col] = 1.0
            dx = a @ dx + d_a @ x[t]
        else:
            raise ValueError(f"unknown parameter {parameter!r}")
    return np.asarray(rows, dtype=float)


def _parameter_fisher(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    x0: np.ndarray,
    u: np.ndarray,
    names: Sequence[str],
) -> dict:
    # The derivatives are linear in the parameter, so one recursion per entry
    # gives the exact Jacobian; stack outputs into (T*n_outputs, n_parameters).
    columns = []
    for name in names:
        jac = _output_jacobian(a, b, c, x0, u, name)
        columns.append(jac.reshape(-1))
    j = np.column_stack(columns)
    fisher = j.T @ j
    eig = np.linalg.eigvalsh(fisher)
    rank = _rank(fisher)
    _, _, vh = np.linalg.svd(fisher)
    nulls = [row.tolist() for row in vh[rank:] if np.linalg.norm(row) > 1e-12]
    return {
        "parameter_names": list(names),
        "column_norms": {name: float(np.linalg.norm(col)) for name, col in zip(names, columns)},
        "fisher": fisher.tolist(),
        "eigenvalues_descending": eig[::-1].tolist(),
        "rank": rank,
        "null_directions": nulls,
        "condition_number": None if rank < len(names) else float(eig[-1] / eig[0]),
    }


def observability_and_sensitivity(n_steps: int = 32) -> dict:
    """Separate state observability, input-rank conditioning and missing outputs."""
    a_uncoupled = np.array([[0.88, 0.00], [0.18, 0.76]], dtype=float)
    a_coupled = a_uncoupled.copy()
    a_coupled[0, 1] = 0.24
    c_missing = np.array([[1.0, 0.0]], dtype=float)
    c_full = np.eye(2, dtype=float)
    designs = _designs(n_steps)
    u_full = designs["full_rank"]
    u_rank1 = designs["rank1"]
    x0 = np.array([0.55, -0.35], dtype=float)
    b_identity = np.eye(2, dtype=float)
    names = ("B00", "B01", "B10", "B11")

    def fisher_case(a: np.ndarray, c: np.ndarray, u: np.ndarray) -> dict:
        return _parameter_fisher(a, b_identity, c, x0, u, names)

    cases = {
        "full_observation_full_rank_input": fisher_case(a_uncoupled, c_full, u_full),
        "full_observation_rank1_input": fisher_case(a_uncoupled, c_full, u_rank1),
        "missing_observation_full_rank_input": fisher_case(a_uncoupled, c_missing, u_full),
        "missing_observation_rank1_input": fisher_case(a_uncoupled, c_missing, u_rank1),
    }

    # The hidden state neither reaches nor is read from the observed region in
    # the uncoupled system.  Changing its initial condition or A22 cannot change y.
    x1, y1 = _simulate_linear(a_uncoupled, b_identity, u_full, np.array([0.55, 0.70]), c=c_missing)
    a_other = a_uncoupled.copy()
    a_other[1, 1] = 0.28
    x2, y2 = _simulate_linear(a_other, b_identity, u_full, np.array([0.55, -1.10]), c=c_missing)
    a22 = _output_jacobian(a_uncoupled, b_identity, c_missing, x0, u_full, "A11")

    return {
        "steps": int(n_steps),
        "systems": {
            "A_uncoupled": a_uncoupled.tolist(),
            "A_coupled": a_coupled.tolist(),
            "C_missing": c_missing.tolist(),
            "C_full": c_full.tolist(),
        },
        "observability": {
            "full_observation_rank": _rank(_observability(a_uncoupled, c_full)),
            "missing_uncoupled_rank": _rank(_observability(a_uncoupled, c_missing)),
            "missing_coupled_rank": _rank(_observability(a_coupled, c_missing)),
            "state_dimension": 2,
            "interpretation": "With C=[1,0] and no hidden-to-observed transition the hidden state is unobservable. Coupling raises the Kalman observability rank, independently of input conditioning.",
        },
        "parameter_fisher": cases,
        "missing_direction": {
            "B_hidden_column_norms": [
                cases["missing_observation_full_rank_input"]["column_norms"]["B10"],
                cases["missing_observation_full_rank_input"]["column_norms"]["B11"],
            ],
            "A22_sensitivity_norm": float(np.linalg.norm(a22.ravel())),
            "exactly_zero_hidden_parameter_sensitivity": bool(
                max(
                    cases["missing_observation_full_rank_input"]["column_norms"]["B10"],
                    cases["missing_observation_full_rank_input"]["column_norms"]["B11"],
                    float(np.linalg.norm(a22.ravel())),
                )
                < 1e-12
            ),
        },
        "equivalent_missing_response": {
            "max_output_difference": _max_abs(y2, y1),
            "max_hidden_state_difference": _max_abs(x2, x1),
            "A22_values": [float(a_uncoupled[1, 1]), float(a_other[1, 1])],
            "initial_hidden_values": [0.70, -1.10],
            "output_equivalent": bool(_max_abs(y2, y1) < 1e-12),
            "states_differ": bool(_max_abs(x2, x1) > 1e-3),
            "interpretation": "Missing the second output gives exactly equivalent observed responses for different hidden states and hidden transition parameters; observed-region input gains remain sensitive.",
        },
        "separation": {
            "state_observable_but_parameter_fisher_rank_limited": bool(
                cases["full_observation_rank1_input"]["rank"] < 4
                and _rank(_observability(a_uncoupled, c_full)) == 2
            ),
            "missing_state_but_observed_parameter_sensitive": bool(
                _rank(_observability(a_uncoupled, c_missing)) < 2
                and cases["missing_observation_full_rank_input"]["column_norms"]["B00"] > 0.0
            ),
            "note": "Observability is an output-map property; input-gain Fisher is an excitation property; neither implies the other.",
        },
    }


# ---------------------------------------------------------------------------
# ID0: one-at-a-time truth replacement diagnostic
# ---------------------------------------------------------------------------


def _state_space_trajectory(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    q: float,
    r: float,
    x0: np.ndarray,
    u: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(u)
    w = rng.normal(scale=sqrt(q), size=(n, a.shape[0]))
    v = rng.normal(scale=sqrt(r), size=(n, c.shape[0]))
    x = np.empty((n + 1, a.shape[0]), dtype=float)
    x[0] = x0
    for t in range(n):
        x[t + 1] = a @ x[t] + b @ u[t] + w[t]
    y = x[:n] @ c.T + v
    return x, y


def _kalman_errors(
    a_hat: np.ndarray,
    b_hat: np.ndarray,
    c_hat: np.ndarray,
    q_hat: float,
    r_hat: float,
    x0_hat: np.ndarray,
    x_true: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    *,
    a_filter: np.ndarray | None = None,
    c_filter: np.ndarray | None = None,
    q_filter: float | None = None,
    x0_filter: np.ndarray | None = None,
) -> np.ndarray:
    """Filtered-state squared error for a synthetic test trajectory."""
    a_f = a_hat if a_filter is None else a_filter
    c_f = c_hat if c_filter is None else c_filter
    q_f = q_hat if q_filter is None else q_filter
    x0_f = x0_hat if x0_filter is None else x0_filter
    n = len(y)
    dim = a_hat.shape[0]
    p = np.eye(dim, dtype=float)
    x = x0_f.copy()
    err = np.empty((n, dim), dtype=float)
    for t in range(n):
        if t > 0:
            x = a_f @ x + b_hat @ u[t - 1]
            p = a_f @ p @ a_f.T + q_f * np.eye(dim)
        s = c_f @ p @ c_f.T + r_hat * np.eye(c_f.shape[0])
        k = p @ c_f.T @ np.linalg.inv(s)
        x = x + k @ (y[t] - c_f @ x)
        p = (np.eye(dim) - k @ c_f) @ p
        err[t] = x - x_true[t]
    return err


def replacement_diagnostic(
    seed: int,
    *,
    train_steps: int = 512,
    test_steps: int = 84,
    short_path: int = 18,
) -> dict:
    """Replace decoder, initial state, transition and innovation with truth."""
    if not 1 <= short_path < test_steps:
        raise ValueError("short path must be positive and shorter than the test path")
    a = np.array([[0.80, 0.12], [-0.08, 0.72]], dtype=float)
    b = np.array([[1.00, 0.20], [0.34, 0.88]], dtype=float)
    c = np.array([[1.00, 0.30], [0.12, 0.91]], dtype=float)
    q_true, r_true = 0.08, 0.05
    rng = np.random.default_rng(np.random.SeedSequence([seed, 29]))
    u_train = rng.normal(size=(train_steps, 2))
    x0_train = np.array([0.35, -0.25], dtype=float)
    x_train, y_train = _state_space_trajectory(a, b, c, q_true, r_true, x0_train, u_train, rng)

    reg = np.column_stack((x_train[:-1], u_train))
    coef = _lstsq(reg, x_train[1:])
    a_hat, b_hat = coef[:2].T, coef[2:].T
    c_hat = _lstsq(x_train[:-1], y_train).T
    process_resid = x_train[1:] - x_train[:-1] @ a_hat.T - u_train @ b_hat.T
    q_hat = float(np.mean(process_resid ** 2))
    r_hat = float(np.mean((y_train - x_train[:-1] @ c_hat.T) ** 2))
    x0_hat = np.linalg.pinv(c_hat) @ y_train[0]

    u_test = rng.normal(size=(test_steps, 2))
    x0_test = np.array([-0.20, 0.45], dtype=float)
    x_test, y_test = _state_space_trajectory(a, b, c, q_true, r_true, x0_test, u_test, rng)
    common = dict(
        a_hat=a_hat,
        b_hat=b_hat,
        c_hat=c_hat,
        q_hat=q_hat,
        r_hat=r_hat,
        x0_hat=x0_hat,
        x_true=x_test,
        y=y_test,
        u=u_test,
    )
    variants = {
        "estimated": {},
        "decoder_truth": {"c_filter": c},
        "initial_state_truth": {"x0_filter": x0_test},
        "transition_truth": {"a_filter": a},
        "innovation_truth": {"q_filter": q_true},
        "all_truth": {"a_filter": a, "c_filter": c, "q_filter": q_true, "x0_filter": x0_test},
    }
    errors = {name: _kalman_errors(**common, **kwargs) for name, kwargs in variants.items()}
    ref = errors["estimated"]
    paths = {}
    for label, end in (("short", short_path), ("long", test_steps)):
        base_mse = float(np.mean(ref[:end] ** 2))
        replacements = {}
        for name in ("decoder_truth", "initial_state_truth", "transition_truth", "innovation_truth"):
            mse = float(np.mean(errors[name][:end] ** 2))
            replacements[name] = {
                "mse": mse,
                "delta_vs_estimated": base_mse - mse,
                "relative_delta_vs_estimated": (base_mse - mse) / base_mse if base_mse else None,
            }
        paths[label] = {
            "steps": int(end),
            "estimated_mse": base_mse,
            "all_truth_mse": float(np.mean(errors["all_truth"][:end] ** 2)),
            "replacements": replacements,
        }
    return {
        "settings": {
            "train_steps": int(train_steps),
            "test_steps": int(test_steps),
            "short_path_steps": int(short_path),
            "long_path_steps": int(test_steps),
            "q_true": q_true,
            "r_true": r_true,
            "fit_split": "training trajectory only; test trajectory used only for scoring",
        },
        "fit_errors": {
            "transition_max_abs": _max_abs(a_hat, a),
            "input_gain_max_abs": _max_abs(b_hat, b),
            "decoder_max_abs": _max_abs(c_hat, c),
            "innovation_relative": abs(q_hat - q_true) / q_true,
            "initial_state_max_abs": _max_abs(x0_hat, x0_test),
        },
        "paths": paths,
        "definition": "delta = estimated_mse - replacement_mse; positive means replacing the estimated component with truth improved the filtered-state path.",
        "replacements_are_independent": True,
        "interpretation_limit": "The latent state is generated and available only as an oracle synthetic diagnostic. These one-at-a-time deltas are not causal attribution for any biological outcome.",
    }


def run_id0(protocol: dict, *, steps: int = 512, test_steps: int = 84, short_path: int = 18) -> dict:
    seed = int(protocol["id"]["seed"])
    return {
        "system": {
            "dimensions": 2,
            "stable": bool(np.max(np.abs(np.linalg.eigvals(_two_region_system()[0]))) < 1.0),
            "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(_two_region_system()[0])))),
            "observation_equivalent_orbit": True,
        },
        "exact_recovery": exact_full_observation(seed, steps),
        "similarity_transform": similarity_transform(seed, steps),
        "equal_energy_fisher": equal_energy_fisher(),
        "observability_and_sensitivity": observability_and_sensitivity(),
        "replacement_diagnostic": replacement_diagnostic(
            seed, train_steps=steps, test_steps=test_steps, short_path=short_path
        ),
    }


# ---------------------------------------------------------------------------
# ID1: paired true/pseudo Monte Carlo
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Id1Config:
    seed: int
    replicates: int
    batch: int
    train_trials: int
    unused_trials: int
    test_trials: int
    bin_ms: int
    pre_bins: int
    post_bins: int
    snr_power: tuple[float, ...]
    noise_ar1: tuple[float, ...]
    state_baseline_sd: tuple[float, ...]
    kernel_state_interaction_fraction: tuple[float, ...]
    relative_mse_gate: float
    max_shift_gain: float
    min_empirical_pass_rate: float
    max_null_pass_rate: float

    @classmethod
    def from_protocol(cls, protocol: dict) -> "Id1Config":
        p = protocol["id"]
        cfg = cls(
            seed=int(p["seed"]),
            replicates=int(p["replicates"]),
            batch=int(p["batch"]),
            train_trials=int(p["train_trials"]),
            unused_trials=int(p["unused_trials"]),
            test_trials=int(p["test_trials"]),
            bin_ms=int(p["bin_ms"]),
            pre_bins=int(p["pre_bins"]),
            post_bins=int(p["post_bins"]),
            snr_power=tuple(float(x) for x in p["snr_power"]),
            noise_ar1=tuple(float(x) for x in p["noise_ar1"]),
            state_baseline_sd=tuple(float(x) for x in p["state_baseline_sd"]),
            kernel_state_interaction_fraction=tuple(float(x) for x in p["kernel_state_interaction_fraction"]),
            relative_mse_gate=float(p["relative_mse_gate"]),
            max_shift_gain=float(p["max_shift_gain"]),
            min_empirical_pass_rate=float(p["min_empirical_pass_rate"]),
            max_null_pass_rate=float(p["max_null_pass_rate"]),
        )
        cfg.validate()
        return cfg

    @property
    def total_trials(self) -> int:
        return self.train_trials + self.unused_trials + self.test_trials

    def validate(self) -> None:
        if self.replicates < 1 or self.batch < 1:
            raise ValueError("replicates and batch must be positive")
        if self.train_trials < 1 or self.test_trials < 1 or self.unused_trials < 0:
            raise ValueError("train, unused and test trial counts are invalid")
        if self.pre_bins < 1 or self.post_bins < 1 or self.bin_ms < 1:
            raise ValueError("pre/post bins and bin width must be positive")
        if not self.snr_power or not self.noise_ar1 or not self.state_baseline_sd or not self.kernel_state_interaction_fraction:
            raise ValueError("every ID1 factor must have at least one declared level")
        if min(self.noise_ar1) < 0.0 or max(self.noise_ar1) >= 1.0:
            raise ValueError("AR(1) coefficients must be in [0, 1)")
        if min(self.snr_power) < 0.0:
            raise ValueError("SNR power cannot be negative")
        if not 0.0 <= min(self.state_baseline_sd):
            raise ValueError("state baseline SD cannot be negative")
        if min(self.kernel_state_interaction_fraction) < 0.0 or max(self.kernel_state_interaction_fraction) > 1.0:
            raise ValueError("interaction fraction must be in [0, 1]")
        if not 0.0 <= self.relative_mse_gate < 1.0:
            raise ValueError("relative MSE gate must be in [0, 1)")
        if not 0.0 < self.min_empirical_pass_rate <= 1.0:
            raise ValueError("pass-rate threshold must be in (0, 1]")
        if not 0.0 <= self.max_null_pass_rate < 1.0:
            raise ValueError("null pass-rate ceiling must be in [0, 1)")


@dataclass(frozen=True)
class Id1Cell:
    snr_power: float
    noise_ar1: float
    state_baseline_sd: float
    interaction_fraction: float

    def as_dict(self) -> dict:
        return {
            "snr_power": float(self.snr_power),
            "noise_ar1": float(self.noise_ar1),
            "state_baseline_sd": float(self.state_baseline_sd),
            "kernel_state_interaction_fraction": float(self.interaction_fraction),
        }


def id1_grid(cfg: Id1Config) -> tuple[Id1Cell, ...]:
    return tuple(
        Id1Cell(snr, ar, sd, frac)
        for snr in cfg.snr_power
        for ar in cfg.noise_ar1
        for sd in cfg.state_baseline_sd
        for frac in cfg.kernel_state_interaction_fraction
    )


@lru_cache(maxsize=None)
def _normalized_kernels(post_bins: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(post_bins, dtype=float)
    span = max(post_bins - 1, 1)
    base = np.exp(-0.5 * ((t - 0.35 * span) / (0.18 * span)) ** 2)
    context = np.exp(-0.5 * ((t - 0.75 * span) / (0.22 * span)) ** 2)
    # Zero-mean fixed kernels remove the exact intercept/FIR trade-off.  The
    # baseline model can then be learned from pseudo trials without losing the
    # mean response or double-counting a constant.
    base = base - base.mean()
    context = context - context.mean()
    base = base / sqrt(np.mean(base * base))
    context = context - (context @ base) / (base @ base) * base
    context = context / sqrt(np.mean(context * context))
    base.setflags(write=False)
    context.setflags(write=False)
    return base, context


def _ar1(rng: np.random.Generator, shape: tuple[int, ...], phi: float) -> np.ndarray:
    eps = rng.standard_normal(shape)
    if phi == 0.0:
        return eps
    out = np.empty_like(eps)
    out[..., 0] = eps[..., 0]
    scale = sqrt(1.0 - phi * phi)
    for t in range(1, shape[-1]):
        out[..., t] = phi * out[..., t - 1] + scale * eps[..., t]
    return out


def _simulate_batch(cfg: Id1Config, cell: Id1Cell, batch: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Pair the latent nuisance state, not the held-out residual innovation."""
    z = rng.standard_normal((batch, cfg.total_trials, 2))
    baseline = (cell.state_baseline_sd * z)[..., None]
    post_start = cfg.pre_bins + 40 // cfg.bin_ms
    shape = (*z.shape, post_start + cfg.post_bins)
    noise_true = _ar1(rng, shape, cell.noise_ar1)
    noise_pseudo = _ar1(rng, shape, cell.noise_ar1)
    pre = baseline + noise_true[..., :cfg.pre_bins]
    pseudo_pre = baseline + noise_pseudo[..., :cfg.pre_bins]
    post_pseudo = baseline + noise_pseudo[..., post_start:]
    k0, k1 = _normalized_kernels(cfg.post_bins)
    amplitude = sqrt(cell.snr_power)
    frac = cell.interaction_fraction
    # Interaction coefficient f carries f^2 of expected response power.
    kernel = sqrt(max(0.0, 1.0 - frac * frac)) * k0[None, None, None, :]
    kernel = kernel + frac * z[..., None] * k1[None, None, None, :]
    post_true = baseline + noise_true[..., post_start:] + amplitude * kernel
    eligible = np.isfinite(pre).all(axis=-1) & np.isfinite(pseudo_pre).all(axis=-1)
    return {
        "pre": pre,
        "pseudo_pre": pseudo_pre,
        "post_true": post_true,
        "post_pseudo": post_pseudo,
        "pre_eligible": eligible,
    }


def _fit_models(
    pre_train: np.ndarray,
    pseudo_pre_train: np.ndarray,
    post_true_train: np.ndarray,
    post_pseudo_train: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fit A/B/C and controls on training trials only."""
    q = post_true_train.shape[-1]
    x = pre_train.mean(axis=-1)  # (batch, train, region)
    px = pseudo_pre_train.mean(axis=-1)
    xbar = px.mean(axis=1, keepdims=True)
    ybar = post_pseudo_train.mean(axis=(1, 3), keepdims=True)
    sxx = ((px - xbar) ** 2).sum(axis=1)
    sxy = ((px - xbar)[..., None] * (post_pseudo_train - ybar)).sum(axis=(1, 3))
    denom = q * sxx
    slope = np.divide(sxy, denom, out=np.zeros_like(sxy), where=denom > EPS)
    intercept = ybar[:, 0, :, 0] - slope * xbar[:, 0, :]

    a_fir = (post_true_train - x[..., None]).mean(axis=1)

    baseline_train = intercept[:, None, :, None] + slope[:, None, :, None] * x[..., None]
    residual = post_true_train - baseline_train - a_fir[:, None, :, :]
    xc = x - x.mean(axis=1, keepdims=True)
    c_denom = (xc ** 2).sum(axis=1)
    c_num = (xc[..., None] * residual).sum(axis=1)
    interaction = np.divide(c_num, c_denom[:, :, None], out=np.zeros_like(c_num), where=c_denom[:, :, None] > EPS)

    # B already models the baseline. The interaction is waveform shape, not a second intercept.
    interaction -= interaction.mean(axis=-1, keepdims=True)
    shifted = (post_pseudo_train - px[..., None]).mean(axis=1)

    return {
        "a_fir": a_fir,
        "b_intercept": intercept,
        "b_slope": slope,
        "c_interaction": interaction,
        "c_center": x.mean(axis=1),
        "constant": x.mean(axis=1),
        "shifted_fir": shifted,
    }


def _predict(fits: dict[str, np.ndarray], pre_test: np.ndarray) -> dict[str, np.ndarray]:
    x = pre_test.mean(axis=-1)  # (batch, test, region)
    baseline = fits["b_intercept"][:, None, :, None] + fits["b_slope"][:, None, :, None] * x[..., None]
    fir = fits["a_fir"][:, None, :, :]
    context = (x - fits["c_center"][:, None, :])[..., None]
    return {
        "A": x[..., None] + fir,
        "B": baseline + fir,
        "C": baseline + fir + fits["c_interaction"][:, None, :, :] * context,
        "baseline": baseline,
        "persistence": x[..., None],
        "fit_constant": fits["constant"][:, None, :, None],
        "shifted_pseudo": x[..., None] + fits["shifted_fir"][:, None, :, :],
    }


def _mse(error: np.ndarray) -> np.ndarray:
    return np.mean(error * error, axis=(1, 2, 3))


def _score_batch(
    preds: dict[str, np.ndarray],
    pseudo_preds: dict[str, np.ndarray],
    post_true_test: np.ndarray,
    post_pseudo_test: np.ndarray,
    cfg: Id1Config,
) -> dict[str, np.ndarray]:
    true = post_true_test
    pseudo = post_pseudo_test
    errors = {name: pred - true for name, pred in preds.items() if name != "baseline"}
    mse = {name: _mse(err) for name, err in errors.items()}
    baseline_err = preds["baseline"] - true
    mse["baseline"] = _mse(baseline_err)
    fixed_reference = np.minimum.reduce([mse[x] for x in ("persistence", "fit_constant", "shifted_pseudo")])
    conditional_reference = np.minimum(fixed_reference, mse["baseline"])
    placebo_base = {name: _mse(pseudo_preds[ref] - pseudo)
                    for name, ref in (("A", "persistence"), ("B", "baseline"), ("C", "baseline"))}
    placebo = {name: 1.0 - _mse(pseudo_preds[name] - pseudo) / denom for name, denom in placebo_base.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        gains = {
            "B_over_A": 1.0 - mse["B"] / mse["A"],
            "C_over_B": 1.0 - mse["C"] / mse["B"],
            "A_vs_persistence": 1.0 - mse["A"] / mse["persistence"],
            "B_vs_persistence": 1.0 - mse["B"] / mse["persistence"],
            "C_vs_persistence": 1.0 - mse["C"] / mse["persistence"],
            "B_vs_fit_constant": 1.0 - mse["B"] / mse["fit_constant"],
            "shifted_vs_B": 1.0 - mse["shifted_pseudo"] / mse["B"],
            "placebo_gain": placebo["B"],
            "placebo_gain_A": placebo["A"],
            "placebo_gain_C": placebo["C"],
            "A_vs_controls": 1.0 - mse["A"] / fixed_reference,
            "B_vs_controls": 1.0 - mse["B"] / conditional_reference,
            "C_vs_controls": 1.0 - mse["C"] / conditional_reference,
        }
    b_pass = gains["B_over_A"] >= cfg.relative_mse_gate
    c_pass = gains["C_over_B"] >= cfg.relative_mse_gate
    placebo_ok = placebo["B"] <= cfg.max_shift_gain
    response = {arm: (gains[f"{arm}_vs_controls"] >= cfg.relative_mse_gate) & (pg <= cfg.max_shift_gain)
                for arm, pg in placebo.items()}
    return {
        **{f"mse_{k}": v for k, v in mse.items()},
        **gains,
        "B_pass": b_pass,
        "C_pass": c_pass,
        "placebo_ok": placebo_ok,
        **{f"{arm}_response": passed for arm, passed in response.items()},
        "joint_pass": b_pass & c_pass & response["C"],
    }


def _rate_from_booleans(values: np.ndarray) -> dict:
    x = np.asarray(values, dtype=bool)
    return _rate_summary(int(x.sum()), int(x.size))


def _simulate_cell(
    cfg: Id1Config,
    cell: Id1Cell,
    cell_index: int,
    *,
    n_replicates: int | None = None,
) -> dict:
    n = cfg.replicates if n_replicates is None else int(n_replicates)
    if n < 1:
        raise ValueError("at least one replicate is required")
    keys = (
        "B_over_A", "C_over_B", "A_vs_persistence", "B_vs_persistence",
        "C_vs_persistence", "B_vs_fit_constant", "shifted_vs_B", "placebo_gain",
        "A_vs_controls", "B_vs_controls", "C_vs_controls", "placebo_gain_A", "placebo_gain_C",
        "mse_A", "mse_B", "mse_C", "mse_persistence", "mse_fit_constant", "mse_shifted_pseudo",
    )
    accumulated = {key: [] for key in keys}
    passes = {key: [] for key in ("B_pass", "C_pass", "placebo_ok", "joint_pass", "A_response", "B_response", "C_response")}
    done = 0
    batch_index = 0
    while done < n:
        size = min(cfg.batch, n - done)
        rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, cell_index, batch_index]))
        data = _simulate_batch(cfg, cell, size, rng)
        if not np.all(data["pre_eligible"]):
            raise ValueError("Synthetic pre-baseline eligibility changed across arms")
        train = slice(0, cfg.train_trials)
        test = slice(cfg.train_trials + cfg.unused_trials, cfg.total_trials)
        fits = _fit_models(data["pre"][:, train], data["pseudo_pre"][:, train],
                           data["post_true"][:, train], data["post_pseudo"][:, train])
        preds = _predict(fits, data["pre"][:, test])
        pseudo_preds = _predict(fits, data["pseudo_pre"][:, test])
        score = _score_batch(preds, pseudo_preds, data["post_true"][:, test], data["post_pseudo"][:, test], cfg)
        for key in keys:
            accumulated[key].append(score[key])
        for key in passes:
            passes[key].append(score[key])
        done += size
        batch_index += 1

    def cat(key: str) -> np.ndarray:
        return np.concatenate([np.asarray(x) for x in accumulated[key]])

    def cat_bool(key: str) -> np.ndarray:
        return np.concatenate([np.asarray(x, dtype=bool) for x in passes[key]])

    gains = {key: _mean_summary(cat(key)) for key in keys if not key.startswith("mse_")}
    mses = {key[4:]: _mean_summary(cat(key)) for key in keys if key.startswith("mse_")}
    return {
        "cell": cell.as_dict(),
        "replicates": int(n),
        "batches": int(batch_index),
        "gains": gains,
        "mse": mses,
        "rates": {
            "B_over_A": _rate_from_booleans(cat_bool("B_pass")),
            "C_over_B": _rate_from_booleans(cat_bool("C_pass")),
            "placebo": _rate_from_booleans(cat_bool("placebo_ok")),
            "joint": _rate_from_booleans(cat_bool("joint_pass")),
            **{key: _rate_from_booleans(cat_bool(key)) for key in ("A_response", "B_response", "C_response")},
        },
        "mean_gains": {key: gains[key]["mean"] for key in gains},
        "mean_mse": {key: mses[key]["mean"] for key in mses},
    }


def _first_registered(snr_levels: Sequence[float], rates: Sequence[float | None], minimum: float) -> float | None:
    """First registered level meeting the rate; no interpolation or extrapolation."""
    for snr, rate in zip(snr_levels, rates):
        if rate is not None and np.isfinite(rate) and rate >= minimum:
            return float(snr)
    return None


def _threshold_summary(cfg: Id1Config, cell_results: Sequence[dict]) -> dict:
    levels = list(cfg.snr_power)
    lookup = {
        (r["cell"]["noise_ar1"], r["cell"]["state_baseline_sd"], r["cell"]["kernel_state_interaction_fraction"], r["cell"]["snr_power"]): r
        for r in cell_results
    }
    regimes = sorted({(r["cell"]["noise_ar1"], r["cell"]["state_baseline_sd"], r["cell"]["kernel_state_interaction_fraction"]) for r in cell_results})

    per_regime = {}
    for ar, sd, frac in regimes:
        by_snr = {}
        b_rates, c_rates, joint_rates = [], [], []
        for snr in levels:
            r = lookup[(ar, sd, frac, snr)]
            by_snr[str(snr)] = {
                "B_over_A": r["rates"]["B_over_A"],
                "C_over_B": r["rates"]["C_over_B"],
                "placebo": r["rates"]["placebo"],
                "joint": r["rates"]["joint"],
            }
            b_rates.append(r["rates"]["B_over_A"]["rate"])
            c_rates.append(r["rates"]["C_over_B"]["rate"])
            joint_rates.append(r["rates"]["joint"]["rate"])
        per_regime[f"ar={ar:g}|sd={sd:g}|interaction={frac:g}"] = {
            "noise_ar1": ar,
            "state_baseline_sd": sd,
            "kernel_state_interaction_fraction": frac,
            "by_snr": by_snr,
            "first_registered_snr": {
                "B_over_A": _first_registered(levels, b_rates, cfg.min_empirical_pass_rate),
                "C_over_B": _first_registered(levels, c_rates, cfg.min_empirical_pass_rate),
                "joint": _first_registered(levels, joint_rates, cfg.min_empirical_pass_rate),
            },
        }

    active = [(ar, sd, frac) for ar, sd, frac in regimes if sd > 0.0 and frac > 0.0]
    structural_null = [(ar, sd, frac) for ar, sd, frac in regimes if sd == 0.0 or frac == 0.0]

    def at_level(snr: float, key: str, regimes_: Sequence[tuple[float, float, float]]) -> list[float]:
        return [lookup[(ar, sd, frac, snr)]["rates"][key]["rate"] for ar, sd, frac in regimes_]

    by_ar = {}
    for ar in sorted({regime[0] for regime in regimes}):
        ar_active = [(a, sd, frac) for a, sd, frac in active if a == ar]
        ar_null = [(a, sd, frac) for a, sd, frac in structural_null if a == ar]
        ar_threshold = None
        for snr in levels:
            ar_active_rates = at_level(snr, "joint", ar_active)
            ar_null_rates = at_level(snr, "joint", ar_null)
            if (ar_active_rates and min(ar_active_rates) >= cfg.min_empirical_pass_rate
                    and (not ar_null_rates or max(ar_null_rates) <= cfg.max_null_pass_rate)):
                ar_threshold = {
                    "snr_power": float(snr),
                    "active_joint_rates": ar_active_rates,
                    "structural_null_max_rate": max(ar_null_rates) if ar_null_rates else 0.0,
                }
                break
        by_ar[f"ar={ar:g}"] = {
            "status": "crossed" if ar_threshold is not None else "null",
            "first_registered_threshold": ar_threshold,
            "active_regimes": [f"ar={a:g}|sd={s:g}|interaction={f:g}" for a, s, f in ar_active],
            "structural_null_regimes": [f"ar={a:g}|sd={s:g}|interaction={f:g}" for a, s, f in ar_null],
        }

    any_crossings = [
        (value["first_registered_threshold"]["snr_power"], ar_key, value["first_registered_threshold"])
        for ar_key, value in by_ar.items()
        if value["first_registered_threshold"] is not None
    ]
    any_crossing = None
    if any_crossings:
        snr_value, ar_key, record = min(any_crossings, key=lambda item: item[0])
        any_crossing = {"noise_ar1": ar_key, **record}

    threshold = None
    best = None
    for snr in levels:
        active_rates = at_level(snr, "joint", active)
        null_rates = at_level(snr, "joint", structural_null)
        min_active = min(active_rates) if active_rates else 0.0
        max_null = max(null_rates) if null_rates else 0.0
        record = {
            "snr_power": float(snr),
            "active_joint_rates": active_rates,
            "min_active_joint_rate": float(min_active),
            "structural_null_joint_rates": null_rates,
            "max_structural_null_joint_rate": float(max_null),
            "meets_engineering_rate": bool(min_active >= cfg.min_empirical_pass_rate),
            "meets_null_ceiling": bool(max_null <= cfg.max_null_pass_rate),
        }
        if best is None or min_active > best["min_active_joint_rate"]:
            best = record
        if threshold is None and record["meets_engineering_rate"] and record["meets_null_ceiling"]:
            threshold = record

    if threshold is None:
        status = "null"
        reason = (
            "No registered SNR level had every active-effect cell at or above the frozen "
            f"empirical pass rate ({cfg.min_empirical_pass_rate:g}) while every structural-null "
            f"cell stayed at or below the null ceiling ({cfg.max_null_pass_rate:g}); narrower "
            "per-regime or any-active-regime crossings are reported without promotion."
        )
    else:
        status = "crossed"
        reason = "First registered SNR level meeting both the active-cell engineering rate and the structural-null ceiling."

    # Worst active cell at the threshold (or best observed level when null) gives
    # the Monte Carlo interval attached to the headline rate.
    headline = threshold if threshold is not None else best
    intervals = []
    for (ar, sd, frac) in active:
        r = lookup[(ar, sd, frac, headline["snr_power"])]
        intervals.append({
            "regime": f"ar={ar:g}|sd={sd:g}|interaction={frac:g}",
            "B_over_A": r["rates"]["B_over_A"],
            "C_over_B": r["rates"]["C_over_B"],
            "joint": r["rates"]["joint"],
        })
    return {
        "status": status,
        "reason": reason,
        "rule": {
            "registered_snr_levels": levels,
            "active_effect_regimes": [f"ar={a:g}|sd={s:g}|interaction={f:g}" for a, s, f in active],
            "structural_null_regimes": [f"ar={a:g}|sd={s:g}|interaction={f:g}" for a, s, f in structural_null],
            "min_empirical_pass_rate": cfg.min_empirical_pass_rate,
            "max_null_pass_rate": cfg.max_null_pass_rate,
            "relative_mse_gate": cfg.relative_mse_gate,
            "max_shift_gain": cfg.max_shift_gain,
            "rate_criterion": "point estimate >= min_empirical_pass_rate; Wilson intervals are reported but are not used to gate the threshold",
            "no_interpolation": True,
        },
        "first_registered_threshold": None if threshold is None else {
            "snr_power": threshold["snr_power"],
            "active_cell_rates": intervals,
            "structural_null_max_rate": threshold["max_structural_null_joint_rate"],
        },
        "first_registered_threshold_any_active_regime": any_crossing,
        "best_observed": {
            "snr_power": None if best is None else best["snr_power"],
            "min_active_joint_rate": None if best is None else best["min_active_joint_rate"],
            "structural_null_max_rate": None if best is None else best["max_structural_null_joint_rate"],
            "interpretation": "Descriptive only; not a registered threshold when status is null.",
        },
        "monte_carlo": {
            "replicates_per_cell": int(cell_results[0]["replicates"]) if cell_results else 0,
            "interval": "Wilson 95% binomial interval for each rate",
            "headline_snr_power": headline["snr_power"] if headline is not None else None,
            "headline_kind": "registered_threshold" if threshold is not None else "best_observed_descriptive",
            "active_intervals_at_headline": intervals,
        },
        "by_noise_ar1": by_ar,
        "per_regime": per_regime,
    }


def _null_and_control_summary(cfg: Id1Config, cell_results: Sequence[dict]) -> dict:
    def matching(predicate) -> list[dict]:
        return [r for r in cell_results if predicate(r["cell"])]

    full_null = matching(
        lambda c: c["snr_power"] == 0.0 and c["state_baseline_sd"] == 0.0
        and c["kernel_state_interaction_fraction"] == 0.0
    )
    noise_mixture_null = matching(
        lambda c: c["snr_power"] == 0.0 and c["kernel_state_interaction_fraction"] == 0.0
    )
    interaction_null = matching(lambda c: c["kernel_state_interaction_fraction"] == 0.0)
    interaction_null_active_snr = matching(
        lambda c: c["kernel_state_interaction_fraction"] == 0.0 and c["snr_power"] > 0.0
        and c["state_baseline_sd"] > 0.0
    )
    state_null = matching(lambda c: c["state_baseline_sd"] == 0.0)

    def aggregate(rows: Sequence[dict], rate_key: str) -> dict:
        passes = sum(r["rates"][rate_key]["passes"] for r in rows)
        n = sum(r["rates"][rate_key]["n"] for r in rows)
        return {
            **_rate_summary(passes, n),
            "cells": len(rows),
            "max_cell_rate": max((r["rates"][rate_key]["rate"] for r in rows), default=None),
        }

    def cell_rates(rows: Sequence[dict], key: str) -> list[dict]:
        return [
            {
                "cell": r["cell"],
                "rate": r["rates"][key]["rate"],
                "wilson95": r["rates"][key]["wilson95"],
                "passes": r["rates"][key]["passes"],
                "n": r["rates"][key]["n"],
            }
            for r in rows
        ]

    all_cells = list(cell_results)
    mean_control = {}
    for key in ("A_vs_persistence", "B_vs_persistence", "C_vs_persistence", "B_vs_fit_constant", "shifted_vs_B"):
        vals = [r["mean_gains"][key] for r in all_cells if r["mean_gains"][key] is not None]
        mean_control[key] = {
            "mean": float(np.mean(vals)) if vals else None,
            "min_cell_mean": float(np.min(vals)) if vals else None,
            "max_cell_mean": float(np.max(vals)) if vals else None,
        }
    full_joint = aggregate(full_null, "joint")
    noise_c = aggregate(noise_mixture_null, "C_over_B")
    trap_c = aggregate(interaction_null_active_snr, "C_over_B")
    return {
        "full_null": {
            "definition": "snr_power=0, state_baseline_sd=0, interaction_fraction=0",
            "joint": full_joint,
            "B_over_A": aggregate(full_null, "B_over_A"),
            "C_over_B": aggregate(full_null, "C_over_B"),
            "placebo": aggregate(full_null, "placebo"),
            "pulse_null_response_max_rate": {
                arm: max(r["rates"][f"{arm}_response"]["rate"] for r in all_cells if r["cell"]["snr_power"] == 0.0)
                for arm in ("A", "B", "C")
            },
            "max_null_pass_rate": cfg.max_null_pass_rate,
            "within_null_ceiling": bool(full_joint["rate"] <= cfg.max_null_pass_rate),
        },
        "noise_mixture_null": {
            "definition": "snr_power=0 and interaction_fraction=0; state baseline may vary. B/A may detect a real baseline contrast, while C/B must remain null.",
            "joint": aggregate(noise_mixture_null, "joint"),
            "B_over_A": aggregate(noise_mixture_null, "B_over_A"),
            "C_over_B": noise_c,
            "placebo": aggregate(noise_mixture_null, "placebo"),
            "cells": cell_rates(noise_mixture_null, "C_over_B"),
            "C_over_B_within_null_ceiling": bool(noise_c["rate"] <= cfg.max_null_pass_rate),
        },
        "interaction_null": {
            "definition": "kernel_state_interaction_fraction=0; C/B must not pass",
            "all_snr": {
                "joint": aggregate(interaction_null, "joint"),
                "C_over_B": aggregate(interaction_null, "C_over_B"),
                "cells": cell_rates(interaction_null, "C_over_B"),
            },
            "active_signal_subset": {
                "definition": "snr_power>0 and state_baseline_sd>0; empirical C-overfit trap check",
                "joint": aggregate(interaction_null_active_snr, "joint"),
                "C_over_B": trap_c,
                "cells": cell_rates(interaction_null_active_snr, "C_over_B"),
                "C_over_B_within_null_ceiling": bool(trap_c["rate"] <= cfg.max_null_pass_rate),
            },
        },
        "state_null": {
            "definition": "state_baseline_sd=0; no observable pre-state conditioning",
            "joint": aggregate(state_null, "joint"),
            "B_over_A": aggregate(state_null, "B_over_A"),
        },
        "placebo_all_cells": aggregate(all_cells, "placebo"),
        "controls": {
            "definition": {
                "persistence": "per-trial pre-mean repeated across post bins",
                "fit_constant": "mean true training pre-baseline, broadcast across post bins",
                "shifted_pseudo": "FIR fitted at independent pseudo windows in training and added to the same true-test pre-baseline",
            },
            "mean_gain_vs_B": mean_control,
            "note": "Response gates need 2% against every locked control and the matched held-out pseudo bound; B/C must also beat context baseline alone. Joint adds separate B/A and C/B increments.",
        },
    }


def simulate_id1(protocol: dict, cfg: Id1Config | None = None, *, n_replicates: int | None = None) -> dict:
    cfg = Id1Config.from_protocol(protocol) if cfg is None else cfg
    cells = id1_grid(cfg)
    expected = len(cfg.snr_power) * len(cfg.noise_ar1) * len(cfg.state_baseline_sd) * len(cfg.kernel_state_interaction_fraction)
    if len(cells) != expected:
        raise ValueError("ID1 grid enumeration does not match the frozen factors")
    results = [
        _simulate_cell(cfg, cell, index, n_replicates=n_replicates)
        for index, cell in enumerate(cells)
    ]
    return {
        "design": {
            "replicates": int(cfg.replicates if n_replicates is None else n_replicates),
            "batch_size": int(cfg.batch),
            "batches_per_cell": int(ceil((cfg.replicates if n_replicates is None else n_replicates) / cfg.batch)),
            "n_cells": len(results),
            "factors": {
                "snr_power": list(cfg.snr_power),
                "noise_ar1": list(cfg.noise_ar1),
                "state_baseline_sd": list(cfg.state_baseline_sd),
                "kernel_state_interaction_fraction": list(cfg.kernel_state_interaction_fraction),
            },
            "split": {
                "train_trials": cfg.train_trials,
                "unused_trials": cfg.unused_trials,
                "test_trials": cfg.test_trials,
                "train_slice": [0, cfg.train_trials],
                "unused_slice": [cfg.train_trials, cfg.train_trials + cfg.unused_trials],
                "test_slice": [cfg.train_trials + cfg.unused_trials, cfg.total_trials],
                "unit": "trial pair; shared latent state but independent AR noise at true and pseudo windows",
            },
            "time": {
                "bin_ms": cfg.bin_ms,
                "pre_bins": cfg.pre_bins,
                "post_bins": cfg.post_bins,
                "pre_ms": cfg.pre_bins * cfg.bin_ms,
                "post_ms": cfg.post_bins * cfg.bin_ms,
                "artifact_guard_ms": 40,
            },
            "array_shapes": {
                "pre": ["batch", f"total_trials={cfg.total_trials}", 2, cfg.pre_bins],
                "pseudo_pre": ["batch", f"total_trials={cfg.total_trials}", 2, cfg.pre_bins],
                "post_true": ["batch", f"total_trials={cfg.total_trials}", 2, cfg.post_bins],
                "post_pseudo": ["batch", f"total_trials={cfg.total_trials}", 2, cfg.post_bins],
            },
            "snr_definition": "The fixed base and state-dependent kernels k0 and k1 each have mean square 1 over post bins and are orthogonal. With interaction fraction f, the kernel is sqrt(1-f^2) k0 + f z k1, so mean per-bin response power is snr_power and residual stationary variance is 1. Declared snr_power is therefore per-bin response power divided by residual power.",
            "kernel_shapes": {
                "k0": _normalized_kernels(cfg.post_bins)[0].tolist(),
                "k1_orthogonal": _normalized_kernels(cfg.post_bins)[1].tolist(),
                "k0_mean": float(np.mean(_normalized_kernels(cfg.post_bins)[0])),
                "k1_mean": float(np.mean(_normalized_kernels(cfg.post_bins)[1])),
                "k0_mean_square": float(np.mean(_normalized_kernels(cfg.post_bins)[0] ** 2)),
                "k1_mean_square": float(np.mean(_normalized_kernels(cfg.post_bins)[1] ** 2)),
                "k0_k1_dot": float(np.dot(*_normalized_kernels(cfg.post_bins))),
                "interaction_power_fraction": "f^2; base power fraction 1-f^2",
            },
            "pre_baseline_eligibility": "The intersection of finite true and pseudo pre-baselines is held fixed across all seven comparisons.",
            "noise": {
                "stationary_variance": 1.0,
                "ar1_coefficients": list(cfg.noise_ar1),
                "innovation_variance_for_ar1": [1.0 - ar * ar for ar in cfg.noise_ar1],
            },
            "gates": {
                "relative_mse_gate": cfg.relative_mse_gate,
                "max_shift_gain": cfg.max_shift_gain,
                "min_empirical_pass_rate": cfg.min_empirical_pass_rate,
                "max_null_pass_rate": cfg.max_null_pass_rate,
            },
            "models": {
                "A": "fixed FIR on the same trial's pre-pulse mean",
                "B": "context baseline learned on paired pseudo training using its own pre-state; same fixed FIR as A",
                "C": "B plus a zero-mean per-lag context kernel learned on residuals in true training",
                "placebo": "Each fitted true pulse kernel evaluated on held-out pseudo with its corresponding pseudo-window baseline",
            },
        },
        "cells": results,
        "thresholds": _threshold_summary(cfg, results),
        "null_checks": _null_and_control_summary(cfg, results),
    }


# ---------------------------------------------------------------------------
# payload, provenance and command
# ---------------------------------------------------------------------------


def _code_hashes() -> dict[str, str]:
    return {
        str(Path(__file__).resolve().relative_to(ROOT)): sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        str((Path(__file__).resolve().parent / "launch_contract.py").relative_to(ROOT)): sha256(
            (Path(__file__).resolve().parent / "launch_contract.py").read_bytes()
        ).hexdigest(),
    }


def _runtime() -> dict:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }


def build_payload(protocol: dict) -> dict:
    """Build the full ID lane payload without writing it."""
    cfg = Id1Config.from_protocol(protocol)
    if (cfg.replicates, cfg.batch, cfg.train_trials, cfg.unused_trials, cfg.test_trials,
            cfg.pre_bins, cfg.post_bins, cfg.bin_ms) != (1024, 128, 28, 4, 16, 18, 28, 10):
        raise ValueError("ID1 protocol no longer matches the frozen 1024/128/28/4/16/18/28/10 design")
    if len(cfg.snr_power) != 9:
        raise ValueError("ID1 protocol must retain nine registered SNR levels")
    if (len(cfg.noise_ar1), len(cfg.state_baseline_sd), len(cfg.kernel_state_interaction_fraction)) != (2, 2, 2):
        raise ValueError("ID1 protocol must retain the frozen 2x2x2 nuisance/interaction grid")
    id0 = run_id0(protocol)
    id1 = simulate_id1(protocol, cfg)
    return {
        "schema": "magi_hg.longitudinal_launch.id_results.v1",
        "lane": "id",
        "data": "synthetic only; no animal, fish, human, stimulation or Blind-6 outcomes",
        "provenance": {
            "seed": int(protocol["id"]["seed"]),
            "seed_streams": "ID0 uses SeedSequence([seed, fixed_component_tag]); ID1 uses SeedSequence([seed, cell_index, batch_index])",
            "code_sha256": _code_hashes(),
            "runtime": _runtime(),
            "protocol_schema": protocol.get("schema"),
            "frozen_constants": {
                "replicates": cfg.replicates,
                "batch": cfg.batch,
                "train_trials": cfg.train_trials,
                "unused_trials": cfg.unused_trials,
                "test_trials": cfg.test_trials,
                "pre_bins": cfg.pre_bins,
                "post_bins": cfg.post_bins,
                "bin_ms": cfg.bin_ms,
            },
        },
        "id0": id0,
        "id1": id1,
        "interpretation_limits": list(INTERPRETATION_LIMITS),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the frozen synthetic ID0/ID1 identification lane.")
    parser.add_argument("--no-write", action="store_true", help="compute and print only the headline status")
    args = parser.parse_args(argv)
    protocol = load_protocol()
    payload = build_payload(protocol)
    if args.no_write:
        summary = {
            "id0_exact": payload["id0"]["exact_recovery"]["exact"],
            "id0_similarity_output_equivalent": payload["id0"]["similarity_transform"]["output_equivalent"],
            "id1_status": payload["id1"]["thresholds"]["status"],
            "id1_first_registered_threshold": payload["id1"]["thresholds"]["first_registered_threshold"],
            "id1_full_null_joint": payload["id1"]["null_checks"]["full_null"]["joint"],
        }
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0
    path = write_artifact(protocol, "id", payload)
    print(f"[MAGI-HG ID] wrote {path}", flush=True)
    print(
        f"[MAGI-HG ID] status={payload['id1']['thresholds']['status']} "
        f"first={payload['id1']['thresholds']['first_registered_threshold']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
