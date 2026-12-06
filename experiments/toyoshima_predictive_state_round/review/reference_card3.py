#!/usr/bin/env python3
"""Independent Card 3 numerical reference; reads only pinned source data and frozen protocol."""
from __future__ import annotations

import hashlib
import json
import math
import platform
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = Path("experiments/toyoshima_predictive_state_round")
PLAN_PATH = Path("experiments/toyoshima_state_sufficiency/source_plan.json")
PROTOCOL_PATH = BASE / "protocol.json"
GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
HORIZONS = (1, 2)


def read_json(rel: Path) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with (ROOT / path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cycle_boundary(first_frame: float, half_period_frames: float, cycle: int) -> int:
    return math.floor(float(first_frame) + 2 * int(cycle) * float(half_period_frames))


def affine_residual_rms2_exact(values: np.ndarray, first_frame: int) -> Fraction:
    """Exact binary-input residual mean square, via centered sufficient statistics."""
    n = int(values.size)
    ys = [Fraction.from_float(float(value)) for value in values]
    sum_y = sum(ys, Fraction(0))
    sum_xy = sum((Fraction(first_frame + i) * y for i, y in enumerate(ys)), Fraction(0))
    sum_y2 = sum((y * y for y in ys), Fraction(0))
    sum_x = Fraction(n * first_frame + n * (n - 1) // 2)
    sum_x2 = sum((Fraction((first_frame + i) ** 2) for i in range(n)), Fraction(0))
    sxx = sum_x2 - sum_x * sum_x / n
    if sxx <= 0:
        raise ValueError("local affine trend needs at least two frame indices")
    sxy = sum_xy - sum_x * sum_y / n
    syy = sum_y2 - sum_y * sum_y / n
    sse = syy - sxy * sxy / sxx
    if sse < 0:
        raise ArithmeticError("exact affine residual sum of squares became negative")
    return sse / n


def compute_state(signal: np.ndarray, cycles: list[tuple[int, int]]) -> dict:
    """Compute ψ from exact binary input moments and z by an independent QR projection."""
    if len(cycles) != 3 or any(upper <= lower for lower, upper in cycles):
        raise ValueError(f"invalid state geometry: {cycles}")
    if any(cycles[i][1] != cycles[i + 1][0] for i in range(2)):
        raise ValueError(f"noncontiguous state geometry: {cycles}")
    first, last = cycles[0][0], cycles[-1][1]
    y = np.asarray(signal[first:last], dtype=np.float64)
    if y.size != last - first or not np.isfinite(y).all():
        return {"status": "nonfinite_frame", "vector": None, "s2_exact": None}

    exact_means = []
    centers = []
    for lower, upper in cycles:
        values = signal[lower:upper]
        exact_means.append(
            sum((Fraction.from_float(float(value)) for value in values), Fraction(0))
            / int(upper - lower)
        )
        centers.append(Fraction(lower + upper - 1, 2))
    coeffs = (centers[2] - centers[1], centers[0] - centers[2], centers[1] - centers[0])
    denom = sum((abs(value) for value in coeffs), Fraction(0))
    if denom == 0:
        return {"status": "invalid_geometry", "vector": None, "s2_exact": None}
    u_tilde = sum((a * b for a, b in zip(coeffs, exact_means)), Fraction(0)) / denom
    s2_exact = affine_residual_rms2_exact(signal[first:last], first)
    if s2_exact == 0:
        return {"status": "zero_local_scale", "vector": None, "s2_exact": "0/1"}

    frames = np.arange(first, last, dtype=np.float64)
    centered = frames - float(frames.mean())
    design = np.column_stack((np.ones(y.size, dtype=np.float64), centered))
    q_affine, _ = np.linalg.qr(design, mode="reduced")
    residual_y = y - q_affine @ (q_affine.T @ y)
    s2_qr = float(np.mean(residual_y * residual_y))
    s2 = float(s2_exact)
    if not math.isfinite(s2_qr) or s2_qr <= 0 or not math.isfinite(s2) or s2 <= 0:
        return {"status": "invalid_local_scale", "vector": None, "s2_exact": f"{s2_exact.numerator}/{s2_exact.denominator}"}

    psi = float(u_tilde) / math.sqrt(s2)
    phase = np.empty(y.size, dtype=np.float64)
    for lower, upper in cycles:
        phase[lower - first : upper - first] = (
            np.arange(lower, upper, dtype=np.float64) - lower + 0.5
        ) / (upper - lower)
    qvalues = {}
    qchecks = {}
    for name, wave in (("cos", np.cos(2.0 * math.pi * phase)), ("sin", np.sin(2.0 * math.pi * phase))):
        residual_q = wave - q_affine @ (q_affine.T @ wave)
        rms_q = math.sqrt(float(np.mean(residual_q * residual_q)))
        if not math.isfinite(rms_q) or rms_q <= 0:
            return {"status": "degenerate_shape_basis", "vector": None, "s2_exact": f"{s2_exact.numerator}/{s2_exact.denominator}"}
        q = residual_q / rms_q
        qvalues[name] = float(np.mean(q * residual_y) / math.sqrt(s2))
        qchecks[name] = {
            "q_rms_error": abs(math.sqrt(float(np.mean(q * q))) - 1.0),
            "q_affine_orthogonality_max": float(np.max(np.abs(q_affine.T @ q))),
        }
    vector = np.asarray((psi, qvalues["cos"], qvalues["sin"]), dtype=np.float64)
    if not np.isfinite(vector).all():
        return {"status": "nonfinite_state", "vector": None, "s2_exact": f"{s2_exact.numerator}/{s2_exact.denominator}"}
    return {
        "status": "supported",
        "vector": vector,
        "s2_exact": f"{s2_exact.numerator}/{s2_exact.denominator}",
        "s2_qr": s2_qr,
        "s2_exact_float": s2,
        "s2_qr_abs_diff": abs(s2_qr - s2),
        "qchecks": qchecks,
        "signal_affine_orthogonality_max": float(np.max(np.abs(q_affine.T @ residual_y))),
        "psi": psi,
        "z_cos": qvalues["cos"],
        "z_sin": qvalues["sin"],
    }


def weighted_normalizer(values: np.ndarray, weights: tuple[Fraction, ...]) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or len(weights) != values.shape[0]:
        raise ValueError("normalizer expects n×3 states and n weights")
    total = sum(weights, Fraction(0))
    if total <= 0:
        return {"status": "no_source_states", "mean": None, "variance": None, "scale": None}
    w = np.asarray([float(value / total) for value in weights], dtype=np.float64)
    means = np.empty(3, dtype=np.float64)
    variances = np.empty(3, dtype=np.float64)
    scales = np.empty(3, dtype=np.float64)
    zero_components = []
    for component in range(3):
        column = values[:, component]
        if np.all(column == column[0]):
            means[component] = column[0]
            variances[component] = 0.0
            scales[component] = 0.0
            zero_components.append(component)
            continue
        mean = math.fsum(float(weight * value) for weight, value in zip(w, column))
        variance = math.fsum(float(weight * (value - mean) ** 2) for weight, value in zip(w, column))
        means[component] = mean
        variances[component] = variance
        scales[component] = math.sqrt(variance) if variance > 0.0 else 0.0
        if variance == 0.0:
            zero_components.append(component)
    return {
        "status": "zero_state_component" if zero_components else "supported",
        "mean": means,
        "variance": variances,
        "scale": scales,
        "zero_components": zero_components,
        "weights_sum_exact": f"{total.numerator}/{total.denominator}",
    }


def make_pairs(traces: dict, stratum: tuple[int, str], horizon: int, animals: set[str] | None = None) -> list[dict]:
    result = []
    an, neuron = stratum
    for trace in traces.values():
        if trace["AN"] != an or trace["neuron"] != neuron or not trace["present"]:
            continue
        if animals is not None and trace["animal"] not in animals:
            continue
        states = trace["states"]
        indices = sorted(states)
        if not indices:
            continue
        for index in range(indices[0], indices[-1] + 1):
            left = states.get(index)
            right = states.get(index + horizon)
            if left is None or right is None:
                continue
            if left["status"] != "supported" or right["status"] != "supported":
                continue
            result.append({
                "animal": trace["animal"], "record_id": trace["record_id"],
                "AN": an, "neuron": neuron, "state_index": index, "horizon": horizon,
                "input_id": left["state_id"], "target_id": right["state_id"],
            })
    return sorted(result, key=lambda row: (int(row["animal"]), int(row["record_id"]), row["state_index"]))


def pair_weights(pairs: list[dict]) -> tuple[Fraction, ...]:
    donor_records: dict[str, set[str]] = defaultdict(set)
    counts = Counter()
    for row in pairs:
        donor_records[row["animal"]].add(row["record_id"])
        counts[(row["animal"], row["record_id"])] += 1
    donors = len(donor_records)
    if donors == 0:
        return tuple()
    return tuple(
        Fraction(1, donors * len(donor_records[row["animal"]]) * counts[(row["animal"], row["record_id"])])
        for row in pairs
    )


def normalizer_states(pairs_by_horizon: tuple[list[dict], list[dict]], state_index: dict[str, dict]) -> tuple[list[dict], tuple[Fraction, ...]]:
    distinct = {}
    for pairs in pairs_by_horizon:
        for row in pairs:
            distinct[row["input_id"]] = state_index[row["input_id"]]
            distinct[row["target_id"]] = state_index[row["target_id"]]
    states = sorted(distinct.values(), key=lambda row: (int(row["animal"]), int(row["record_id"]), row["state_index"]))
    donor_records: dict[str, set[str]] = defaultdict(set)
    counts = Counter()
    for row in states:
        donor_records[row["animal"]].add(row["record_id"])
        counts[(row["animal"], row["record_id"])] += 1
    donors = len(donor_records)
    if donors == 0:
        return [], tuple()
    weights = tuple(
        Fraction(1, donors * len(donor_records[row["animal"]]) * counts[(row["animal"], row["record_id"])])
        for row in states
    )
    return states, weights


def normalized_matrix(rows: list[dict], state_index: dict[str, dict], mean: np.ndarray, scale: np.ndarray, which: str) -> np.ndarray:
    ids = [row[which] for row in rows]
    return (np.stack([state_index[state_id]["vector"] for state_id in ids]) - mean) / scale


def fit_affine(x: np.ndarray, y: np.ndarray, weights: tuple[Fraction, ...], lam: float) -> np.ndarray:
    """Augmented multi-output LS for sum_i w_i||y-b-Ax||² + λ||A||²_F."""
    if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape or x.shape[1] != 3 or len(weights) != len(x):
        raise ValueError("affine fit expects paired n×3 x/y and n weights")
    w = np.asarray([float(value) for value in weights], dtype=np.float64)
    if not math.isclose(float(w.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("training transition weights must sum to one")
    root = np.sqrt(w)
    design = np.column_stack((np.ones(len(x), dtype=np.float64), x))
    augmented_design = np.vstack((design * root[:, None], np.column_stack((np.zeros(3), math.sqrt(lam) * np.eye(3)))))
    augmented_target = np.vstack((y * root[:, None], np.zeros((3, 3), dtype=np.float64)))
    beta, _, rank, singular = np.linalg.lstsq(augmented_design, augmented_target, rcond=None)
    if rank != 4 or not np.isfinite(beta).all():
        raise np.linalg.LinAlgError(f"affine ridge failed: rank={rank}")
    return beta


def predict_affine(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
    return beta[0] + x @ beta[1:, :]


def weighted_joint_loss(y: np.ndarray, predicted: np.ndarray, weights: tuple[Fraction, ...]) -> float:
    if y.shape != predicted.shape or y.ndim != 2 or y.shape[1] != 3 or len(weights) != len(y):
        raise ValueError("joint loss expects paired n×3 target/prediction and weights")
    w = np.asarray([float(value) for value in weights], dtype=np.float64)
    if not math.isclose(float(w.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("evaluation transition weights must sum to one")
    return float(np.dot(w, np.mean((y - predicted) ** 2, axis=1)))


def choose_lambda(stratum: tuple[int, str], horizon: int, outer_animal: str, pairs_by_horizon: tuple[list[dict], list[dict]], state_index: dict[str, dict]) -> dict:
    all_source_animals = sorted({row["animal"] for pairs in pairs_by_horizon for row in pairs}, key=int)
    validation_animals = sorted({row["animal"] for row in pairs_by_horizon[horizon - 1]}, key=int)
    scores = {lam: [] for lam in GRID}
    split_rows = []
    for validation_animal in validation_animals:
        train_animals = set(all_source_animals) - {validation_animal}
        inner_pairs_all = tuple(
            [row for row in pairs if row["animal"] in train_animals]
            for pairs in pairs_by_horizon
        )
        normal_states, normal_weights = normalizer_states(inner_pairs_all, state_index)
        norm = weighted_normalizer(
            np.stack([row["vector"] for row in normal_states]) if normal_states else np.empty((0, 3)),
            normal_weights,
        )
        validation_pairs = [row for row in pairs_by_horizon[horizon - 1] if row["animal"] == validation_animal]
        train_pairs = inner_pairs_all[horizon - 1]
        if norm["status"] != "supported" or not train_pairs or not validation_pairs:
            split_rows.append({
                "validation_animal": validation_animal, "status": "unsupported_inner_split",
                "normalizer_status": norm["status"], "train_pairs": len(train_pairs), "validation_pairs": len(validation_pairs),
            })
            continue
        train_weights = pair_weights(train_pairs)
        val_weights = pair_weights(validation_pairs)
        x_train = normalized_matrix(train_pairs, state_index, norm["mean"], norm["scale"], "input_id")
        y_train = normalized_matrix(train_pairs, state_index, norm["mean"], norm["scale"], "target_id")
        x_val = normalized_matrix(validation_pairs, state_index, norm["mean"], norm["scale"], "input_id")
        y_val = normalized_matrix(validation_pairs, state_index, norm["mean"], norm["scale"], "target_id")
        row_scores = {}
        for lam in GRID:
            beta = fit_affine(x_train, y_train, train_weights, lam)
            pred = predict_affine(beta, x_val)
            value = weighted_joint_loss(y_val, pred, val_weights)
            scores[lam].append(value)
            row_scores[str(lam)] = value
        split_rows.append({
            "validation_animal": validation_animal, "status": "supported",
            "normalizer_state_count": len(normal_states), "normalizer_mean": norm["mean"].tolist(),
            "normalizer_scale": norm["scale"].tolist(), "train_pairs": len(train_pairs),
            "validation_pairs": len(validation_pairs), "validation_loss_by_lambda": row_scores,
        })
    if not validation_animals or any(row["status"] != "supported" for row in split_rows):
        return {"status": "tuning_unsupported", "selected_lambda": None, "scores": {}, "splits": split_rows}
    means = {lam: math.fsum(scores[lam]) / len(scores[lam]) for lam in GRID}
    selected = min(GRID, key=lambda lam: (means[lam], -lam))
    return {
        "status": "supported", "selected_lambda": selected,
        "scores": {str(lam): means[lam] for lam in GRID}, "splits": split_rows,
    }


def synthetic_fixture() -> dict:
    constant = np.full((7, 3), 0.1, dtype=np.float64)
    constant_weights = tuple(Fraction(1, 7) for _ in range(7))
    constant_norm = weighted_normalizer(constant, constant_weights)
    assert constant_norm["status"] == "zero_state_component"
    assert constant_norm["mean"].tolist() == [0.1, 0.1, 0.1]
    assert constant_norm["variance"].tolist() == [0.0, 0.0, 0.0]
    assert constant_norm["scale"].tolist() == [0.0, 0.0, 0.0]

    mean = np.asarray((2.0, -1.0, 0.5))
    scale = np.asarray((0.4, 2.0, 1.5))
    source_z = math.sqrt(3.0) * np.vstack((np.eye(3), -np.eye(3)))
    source_states = mean + source_z * scale
    norm = weighted_normalizer(source_states, tuple(Fraction(1, 6) for _ in range(6)))
    assert norm["status"] == "supported"
    assert np.max(np.abs(norm["mean"] - mean)) < 1e-14
    assert np.max(np.abs(norm["scale"] - scale)) < 1e-14

    x0 = np.asarray((
        (-2.0, 0.1, 0.3), (-1.0, 1.0, 0.2), (0.5, -0.7, 1.5),
        (2.0, 1.3, -0.8), (1.1, 0.2, 2.0), (-0.2, -1.6, 0.5), (0.4, 0.5, -1.1),
    ))
    raw_pairs = mean + x0 * scale
    x = (raw_pairs - norm["mean"]) / norm["scale"]
    assert np.max(np.abs(x - x0)) < 1e-14
    w = np.asarray((1, 2, 1, 3, 1, 2, 4), dtype=np.float64) / 14.0
    pair_mean = np.sum(w[:, None] * x, axis=0)
    pair_var = np.sum(w[:, None] * (x - pair_mean) ** 2, axis=0)
    assert np.max(np.abs(pair_var - 1.0)) > 0.1

    true_a = np.asarray(((0.55, -0.20, 0.10), (0.30, 0.40, -0.15), (-0.35, 0.25, 0.60)))
    true_b = np.asarray((0.20, -0.10, 0.05))
    noise = np.asarray((
        (0.03, -0.02, 0.01), (-0.01, 0.02, -0.03), (0.02, 0.01, 0.00),
        (-0.02, 0.00, 0.01), (0.01, -0.03, 0.02), (0.00, 0.02, -0.01),
        (-0.01, 0.01, 0.03),
    ))
    y = true_b + x @ true_a.T + noise
    weights = tuple(Fraction(int(v), 14) for v in (1, 2, 1, 3, 1, 2, 4))
    lam = 0.7
    beta = fit_affine(x, y, weights, lam)
    wf = np.asarray([float(value) for value in weights])
    design = np.column_stack((np.ones(len(x)), x))
    gram = design.T @ (wf[:, None] * design)
    penalty = np.diag((0.0, 1.0, 1.0, 1.0))
    rhs = design.T @ (wf[:, None] * y)
    independent_beta = np.linalg.solve(gram + lam * penalty, rhs)
    factor3_beta = np.linalg.solve(gram + 3.0 * lam * penalty, rhs)
    pair_column_l2 = np.sqrt(np.sum(wf[:, None] * x * x, axis=0))
    extra_column_beta = np.linalg.solve(
        gram + lam * np.diag((0.0, *(pair_column_l2 * pair_column_l2))), rhs
    )
    pred = predict_affine(beta, x)
    transposed_pred = beta[0] + x @ beta[1:, :].T
    rollout1 = predict_affine(beta, x)
    rollout2 = predict_affine(beta, rollout1)
    double_normalized = predict_affine(beta, (rollout1 - norm["mean"]) / norm["scale"])
    errors = {
        "augmented_vs_normal_equation_max_abs": float(np.max(np.abs(beta - independent_beta))),
        "factor3_penalty_beta_max_abs_difference": float(np.max(np.abs(beta - factor3_beta))),
        "extra_column_l2_beta_max_abs_difference": float(np.max(np.abs(beta - extra_column_beta))),
        "transpose_prediction_max_abs_difference": float(np.max(np.abs(pred - transposed_pred))),
        "double_normalization_rollout_max_abs_difference": float(np.max(np.abs(rollout2 - double_normalized))),
    }
    assert errors["augmented_vs_normal_equation_max_abs"] < 1e-12
    assert errors["factor3_penalty_beta_max_abs_difference"] > 1e-3
    assert errors["extra_column_l2_beta_max_abs_difference"] > 1e-4
    assert errors["transpose_prediction_max_abs_difference"] > 1e-3
    assert errors["double_normalization_rollout_max_abs_difference"] > 1e-3
    return {
        "constant_nonzero_component": {
            "value": 0.1, "status": constant_norm["status"],
            "variance": constant_norm["variance"].tolist(), "scale": constant_norm["scale"].tolist(),
        },
        "affine_ridge_fixture": {
            "mean": norm["mean"].tolist(), "scale": norm["scale"].tolist(),
            "weighted_pair_input_variance": pair_var.tolist(), "lambda": lam,
            "A_output_by_input": beta[1:, :].T.tolist(), "intercept": beta[0].tolist(),
            "objective": "sum_i w_i ||y_i-(b+A x_i)||_2^2 + lambda ||A||_F^2",
            "checks": errors,
        },
    }


def load_source(protocol: dict, plan: dict) -> tuple[dict, dict, dict]:
    records = {str(row["sample_id"]): row for row in plan["records"]}
    labels_by_record = {}
    channels = {}
    pin_checks = []
    traces = {}
    state_index = {}
    counts = Counter()
    feature_checks = {"s2_qr_abs_diff_max": 0.0, "q_rms_error_max": 0.0,
                      "q_affine_orthogonality_max": 0.0, "signal_affine_orthogonality_max": 0.0}

    for record_id, record in records.items():
        for kind in ("signal", "labels"):
            expected = record[kind]
            path = Path(expected["path"])
            actual_sha = digest(path)
            if actual_sha != expected["sha256"]:
                raise AssertionError(f"pinned {kind} hash changed for record {record_id}")
            pin_checks.append({"record_id": record_id, "kind": kind, "sha256": actual_sha})
        label_text = (ROOT / record["labels"]["path"]).read_text(encoding="utf-8").splitlines()
        if len(label_text) != int(record["labels"]["line_count"]) or len(label_text) != len(set(label_text)) or any(not line for line in label_text):
            raise AssertionError(f"label file shape/uniqueness failure: record {record_id}")
        labels_by_record[record_id] = label_text
        for neuron in NEURONS:
            positions = [i for i, label in enumerate(label_text) if label == neuron]
            expected = record["labels"]["literal_primary_rows"][neuron]
            if expected["status"] == "present":
                if positions != [int(expected["line_1based"]) - 1]:
                    raise AssertionError(f"literal label mismatch: record {record_id}/{neuron}")
                channels[(record_id, neuron)] = positions[0]
            elif positions:
                raise AssertionError(f"unexpected literal label for missing slot: {record_id}/{neuron}")
            trace_key = f"record={record_id}|neuron={neuron}"
            trace = {
                "trace_key": trace_key, "record_id": record_id, "animal": str(record["animal"]),
                "AN": int(record["anesthesia"]), "neuron": neuron,
                "present": expected["status"] == "present", "slot_status": expected["status"],
                "states": {},
            }
            traces[trace_key] = trace
            if not trace["present"]:
                counts["missing_label_slots"] += 1
                continue
            counts["present_traces"] += 1
            array_path = ROOT / record["signal"]["path"]
            signal = np.load(array_path, mmap_mode="r", allow_pickle=False)
            if str(signal.dtype) != record["signal"]["dtype"] or list(signal.shape) != record["signal"]["shape"]:
                raise AssertionError(f"signal array contract mismatch: record {record_id}")
            if signal.shape[1] != 6000:
                raise AssertionError(f"unexpected source frame count: record {record_id}")
            channel = channels[(record_id, neuron)]
            for state_index_in_trace in range((int(record["N"]) - 4) // 3):
                cycle_start = 4 + 3 * state_index_in_trace
                cycle_numbers = range(cycle_start, cycle_start + 3)
                cycles = [(cycle_boundary(record["first_frame"], record["half_period_frames"], k),
                           cycle_boundary(record["first_frame"], record["half_period_frames"], k + 1))
                          for k in cycle_numbers]
                if cycles[-1][1] > int(record["frames"]):
                    raise AssertionError(f"complete block extends beyond trace: {trace_key}/{state_index_in_trace}")
                if any(upper <= lower for lower, upper in cycles):
                    raise AssertionError(f"empty cycle in state block: {trace_key}/{state_index_in_trace}")
                old_anchor_refs = ((3 * state_index_in_trace, "H"), (3 * state_index_in_trace - 3, "C"), (3 * state_index_in_trace - 6, "F"))
                comparable = False
                for old_anchor, old_block in old_anchor_refs:
                    if 0 <= old_anchor < len(record["anchors"]):
                        if record["anchors"][old_anchor][old_block]["cycle_frame_bounds"] != [list(pair) for pair in cycles]:
                            raise AssertionError(f"new state bounds diverge from pinned old geometry: {trace_key}/{state_index_in_trace}")
                        comparable = True
                        break
                if not comparable:
                    raise AssertionError(f"new state has no existing geometry cross-check: {trace_key}/{state_index_in_trace}")
                feature = compute_state(signal[channel], cycles)
                state_id = f"{trace_key}|state={state_index_in_trace}"
                state_row = {
                    "state_id": state_id, "trace_key": trace_key, "record_id": record_id,
                    "animal": trace["animal"], "AN": trace["AN"], "neuron": neuron,
                    "state_index": state_index_in_trace, "cycle_start": cycle_start,
                    "cycle_interval": [cycle_start, cycle_start + 3],
                    "cycle_frame_bounds": [list(pair) for pair in cycles],
                    "frame_bounds": [cycles[0][0], cycles[-1][1]],
                    **feature,
                }
                trace["states"][state_index_in_trace] = state_row
                state_index[state_id] = state_row
                counts["states_total"] += 1
                counts[f"state_status_{feature['status']}"] += 1
                if feature["status"] == "supported":
                    feature_checks["s2_qr_abs_diff_max"] = max(feature_checks["s2_qr_abs_diff_max"], feature["s2_qr_abs_diff"])
                    feature_checks["signal_affine_orthogonality_max"] = max(feature_checks["signal_affine_orthogonality_max"], feature["signal_affine_orthogonality_max"])
                    for qrow in feature["qchecks"].values():
                        feature_checks["q_rms_error_max"] = max(feature_checks["q_rms_error_max"], qrow["q_rms_error"])
                        feature_checks["q_affine_orthogonality_max"] = max(feature_checks["q_affine_orthogonality_max"], qrow["q_affine_orthogonality_max"])
            del signal
    counts["record_neuron_slots"] = len(traces)
    return traces, state_index, {"counts": dict(counts), "pins": pin_checks, "feature_checks": feature_checks, "records": records}


def score_hierarchy(record_losses: list[dict], methods: tuple[str, ...], plan: dict) -> dict:
    groups: dict[tuple[str, int, str], dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in record_losses:
        unit = (row["animal"], row["AN"], row["neuron"])
        for method in methods:
            groups[unit][row["record_id"]][method].append(float(row[method]))
    unit_losses = {}
    for unit, records in groups.items():
        unit_losses[unit] = {}
        for method in methods:
            record_values = [float(np.mean(records[record][method])) for record in sorted(records, key=int)]
            unit_losses[unit][method] = float(np.mean(record_values))
    animal_an_units: dict[str, dict[int, dict[str, dict[str, list[float]]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for (animal, an, neuron), metrics in unit_losses.items():
        for method, value in metrics.items():
            animal_an_units[animal][an][method][neuron].append(value)
    animal_losses = {}
    for animal, ans in animal_an_units.items():
        animal_losses[animal] = {}
        for method in methods:
            an_values = []
            for an in sorted(ans):
                neuron_values = []
                for neuron in sorted(ans[an][method]):
                    neuron_values.extend(ans[an][method][neuron])
                if neuron_values:
                    an_values.append(float(np.mean(neuron_values)))
            if an_values:
                animal_losses[animal][method] = float(np.mean(an_values))
    all_animals = sorted({str(record["animal"]) for record in plan["records"]}, key=int)
    summary = {"scored_animals": sorted(animal_losses, key=int), "scored_animal_count": len(animal_losses), "animal_slots": len(all_animals), "unit_count": len(unit_losses)}
    for method in methods:
        values = [animal_losses[animal][method] for animal in sorted(animal_losses, key=int) if method in animal_losses[animal]]
        summary[method] = {
            "mean": float(np.mean(values)) if values else None,
            "median": float(np.median(values)) if values else None,
            "scored_animals": len(values),
        }
    baseline = "source_mean" if "source_mean" in methods else None
    comparisons = {}
    if baseline:
        for method in methods:
            if method == baseline:
                continue
            common = sorted(set(animal_losses) & {a for a, m in animal_losses.items() if method in m and baseline in m}, key=int)
            diffs = [animal_losses[animal][method] - animal_losses[animal][baseline] for animal in common]
            comparisons[f"{method}_minus_source_mean"] = {
                "mean": float(np.mean(diffs)) if diffs else None,
                "median": float(np.median(diffs)) if diffs else None,
                "improved_animals": int(sum(value < 0 for value in diffs)),
                "worse_animals": int(sum(value > 0 for value in diffs)),
                "paired_animals": len(diffs),
            }
    summary["animal_equal_comparisons"] = comparisons
    summary["unit_losses"] = [
        {"animal": unit[0], "AN": unit[1], "neuron": unit[2], **metrics}
        for unit, metrics in sorted(unit_losses.items(), key=lambda item: (int(item[0][0]), item[0][1], item[0][2]))
    ]
    summary["animal_losses"] = [
        {"animal": animal, **metrics} for animal, metrics in sorted(animal_losses.items(), key=lambda item: int(item[0]))
    ]
    return summary


def run_reference() -> dict:
    protocol = read_json(PROTOCOL_PATH)
    plan = read_json(PLAN_PATH)
    card = protocol["card3"]
    if "non-overlapping three-cycle blocks [4+3j, 7+3j)" not in card["state"]:
        raise AssertionError("frozen Card 3 state contract changed")
    fixture = synthetic_fixture()
    traces, state_index, source = load_source(protocol, plan)
    strata = sorted({(trace["AN"], trace["neuron"]) for trace in traces.values()}, key=lambda key: (key[0], NEURONS.index(key[1])))
    pair_cache = {
        (stratum, horizon): make_pairs(traces, stratum, horizon)
        for stratum in strata for horizon in HORIZONS
    }
    counts = source["counts"]
    pair_counts = {"h1": 0, "h2": 0}
    pair_counts_by_stratum = []
    for stratum in strata:
        row = {"AN": stratum[0], "neuron": stratum[1]}
        for h in HORIZONS:
            value = pair_cache[(stratum, h)]
            pair_counts[f"h{h}"] += len(value)
            row[f"h{h}_pairs"] = len(value)
            row[f"h{h}_donors"] = len({r["animal"] for r in value})
            row[f"h{h}_records"] = len({r["record_id"] for r in value})
        pair_counts_by_stratum.append(row)

    # All expected target units/record slots are retained, including absent literal labels.
    unit_slots: dict[tuple[str, int, str], dict] = {}
    for record_id, record in source["records"].items():
        for neuron in NEURONS:
            key = (str(record["animal"]), int(record["anesthesia"]), neuron)
            unit = unit_slots.setdefault(key, {"animal": key[0], "AN": key[1], "neuron": neuron, "expected_records": [], "present_records": [], "missing_records": []})
            unit["expected_records"].append(record_id)
            if traces[f"record={record_id}|neuron={neuron}"]["present"]:
                unit["present_records"].append(record_id)
            else:
                unit["missing_records"].append(record_id)
    if len(unit_slots) != 76 or len(traces) != 80 or counts["present_traces"] != 65 or counts["missing_label_slots"] != 15:
        raise AssertionError("new-domain slot counts disagree with frozen cohort")

    # This explicitly guards the changed source repeat denominator: ASER animal 23, AN 0 has only record 23 present.
    aser23 = unit_slots[("23", 0, "ASER")]
    if aser23["expected_records"] != ["23", "24"] or aser23["present_records"] != ["23"]:
        raise AssertionError(f"unexpected animal 23 ASER repeat coverage: {aser23}")

    fits_by_key = {}
    all_prediction_rows = []
    record_loss_rows = {1: [], 2: []}
    unit_status_rows = []
    normalizer_rows = []
    tuning_rows = []
    outer_fit_count = 0
    outer_fit_rows = []
    source_pair_totals = Counter()
    inner_split_count = 0
    candidate_fit_count = 0
    for unit_key, unit in sorted(unit_slots.items(), key=lambda item: (int(item[0][0]), item[0][1], NEURONS.index(item[0][2]))):
        animal, an, neuron = unit_key
        if not unit["present_records"]:
            unit_status_rows.append({**unit, "h1_status": "no_present_trace", "h2_status": "no_present_trace"})
            continue
        stratum = (an, neuron)
        outer_pairs = tuple(
            [row for row in pair_cache[(stratum, h)] if row["animal"] != animal]
            for h in HORIZONS
        )
        normal_states, normal_weights = normalizer_states(outer_pairs, state_index)
        norm = weighted_normalizer(
            np.stack([row["vector"] for row in normal_states]) if normal_states else np.empty((0, 3)),
            normal_weights,
        )
        normalizer_rows.append({
            "outer_animal": animal, "AN": an, "neuron": neuron,
            "status": norm["status"], "state_count": len(normal_states),
            "mean": None if norm["mean"] is None else norm["mean"].tolist(),
            "variance": None if norm["variance"] is None else norm["variance"].tolist(),
            "scale": None if norm["scale"] is None else norm["scale"].tolist(),
            "zero_components": norm.get("zero_components", []),
            "weight_sum_exact": norm.get("weights_sum_exact"),
            "distinct_source_state_ids": [row["state_id"] for row in normal_states],
            "distinct_source_state_weights": [
                {"state_id": row["state_id"], "weight": f"{weight.numerator}/{weight.denominator}"}
                for row, weight in zip(normal_states, normal_weights)
            ],
        })
        if norm["status"] != "supported":
            unit_status_rows.append({**unit, "h1_status": "source_normalizer_unsupported", "h2_status": "source_normalizer_unsupported"})
            continue
        fit_rows = {}
        for h in HORIZONS:
            tune = choose_lambda(stratum, h, animal, outer_pairs, state_index)
            tuning_rows.append({"outer_animal": animal, "AN": an, "neuron": neuron, "horizon": h, **tune})
            inner_split_count += len(tune["splits"])
            candidate_fit_count += len(tune["splits"]) * len(GRID)
            source_pairs = outer_pairs[h - 1]
            target_pairs = [row for row in pair_cache[(stratum, h)] if row["animal"] == animal]
            source_pair_totals[f"h{h}"] += len(source_pairs)
            if tune["status"] != "supported" or not source_pairs or tune["selected_lambda"] is None:
                fit_rows[h] = {"status": "tuning_or_source_unsupported", "target_pairs": target_pairs}
                continue
            source_weights = pair_weights(source_pairs)
            x_train = normalized_matrix(source_pairs, state_index, norm["mean"], norm["scale"], "input_id")
            y_train = normalized_matrix(source_pairs, state_index, norm["mean"], norm["scale"], "target_id")
            beta = fit_affine(x_train, y_train, source_weights, float(tune["selected_lambda"]))
            target_mean = np.sum(np.asarray([float(w) for w in source_weights])[:, None] * y_train, axis=0)
            target_weights = pair_weights(target_pairs) if target_pairs else tuple()
            x_target = normalized_matrix(target_pairs, state_index, norm["mean"], norm["scale"], "input_id") if target_pairs else np.empty((0, 3))
            y_target = normalized_matrix(target_pairs, state_index, norm["mean"], norm["scale"], "target_id") if target_pairs else np.empty((0, 3))
            if h == 1:
                fitted = {"status": "supported", "beta": beta, "target_mean": target_mean,
                          "target_pairs": target_pairs, "target_weights": target_weights,
                          "x_target": x_target, "y_target": y_target}
            else:
                fitted = {"status": "supported", "beta": beta, "target_mean": target_mean,
                          "target_pairs": target_pairs, "target_weights": target_weights,
                          "x_target": x_target, "y_target": y_target}
            fit_rows[h] = fitted
            weight_groups = {}
            for source_pair, source_weight in zip(source_pairs, source_weights):
                group_key = (source_pair["animal"], source_pair["record_id"])
                group = weight_groups.setdefault(group_key, {
                    "animal": group_key[0], "record_id": group_key[1],
                    "pair_count": 0, "transition_weight_exact": f"{source_weight.numerator}/{source_weight.denominator}",
                    "record_weight_exact": "0/1",
                })
                if group["transition_weight_exact"] != f"{source_weight.numerator}/{source_weight.denominator}":
                    raise AssertionError(f"within-record source weights differ: {group_key}")
                group["pair_count"] += 1
                group["record_weight_exact"] = f"{(Fraction(group['record_weight_exact']) + source_weight).numerator}/{(Fraction(group['record_weight_exact']) + source_weight).denominator}"
            outer_fit_rows.append({
                "outer_animal": animal, "AN": an, "neuron": neuron, "horizon": h,
                "selected_lambda": tune["selected_lambda"], "B_intercept_and_slopes": beta.tolist(),
                "A_output_by_input": beta[1:, :].T.tolist(), "intercept": beta[0].tolist(),
                "source_pair_count": len(source_pairs), "source_weight_groups": [
                    weight_groups[key] for key in sorted(weight_groups, key=lambda value: (int(value[0]), int(value[1])))
                ],
                "source_target_mean": target_mean.tolist(),
            })
            outer_fit_count += 1
        fits_by_key[unit_key] = {"normalizer": norm, "fits": fit_rows}

        h1 = fit_rows.get(1, {"status": "missing"})
        h2 = fit_rows.get(2, {"status": "missing"})
        status_row = {**unit, "h1_status": h1["status"], "h2_status": h2["status"]}
        status_row["h1_scored_records"] = len({row["record_id"] for row in h1.get("target_pairs", [])}) if h1["status"] == "supported" else 0
        status_row["h2_scored_records"] = len({row["record_id"] for row in h2.get("target_pairs", [])}) if h2["status"] == "supported" else 0
        unit_status_rows.append(status_row)

        if h1["status"] == "supported":
            pred = predict_affine(h1["beta"], h1["x_target"])
            persistence = h1["x_target"]
            source_mean = np.broadcast_to(h1["target_mean"], pred.shape)
            for row, y, p, per, sm in zip(h1["target_pairs"], h1["y_target"], pred, persistence, source_mean):
                loss = {
                    "T1": float(np.mean((y - p) ** 2)),
                    "persistence": float(np.mean((y - per) ** 2)),
                    "source_mean": float(np.mean((y - sm) ** 2)),
                }
                record_loss_rows[1].append({"animal": animal, "AN": an, "neuron": neuron, "record_id": row["record_id"], **loss})
                all_prediction_rows.append({
                    "outer_animal": animal, "AN": an, "neuron": neuron, "record_id": row["record_id"],
                    "horizon": 1, "state_index": row["state_index"], "input_id": row["input_id"], "target_id": row["target_id"],
                    "input": h1["x_target"][h1["target_pairs"].index(row)].tolist(), "target": y.tolist(),
                    "T1": p.tolist(), "persistence": per.tolist(), "source_mean": sm.tolist(), "losses": loss,
                })
        if h1["status"] == "supported" and h2["status"] == "supported":
            beta1 = h1["beta"]
            x2 = h2["x_target"]
            p1 = predict_affine(beta1, x2)
            p12 = predict_affine(beta1, p1)
            pred2 = predict_affine(h2["beta"], x2)
            persistence2 = x2
            source_mean2 = np.broadcast_to(h2["target_mean"], pred2.shape)
            for index, (row, y, p2, p12row, per, sm) in enumerate(zip(
                h2["target_pairs"], h2["y_target"], pred2, p12, persistence2, source_mean2
            )):
                loss = {
                    "T2": float(np.mean((y - p2) ** 2)),
                    "T1_squared": float(np.mean((y - p12row) ** 2)),
                    "persistence": float(np.mean((y - per) ** 2)),
                    "source_mean": float(np.mean((y - sm) ** 2)),
                }
                record_loss_rows[2].append({"animal": animal, "AN": an, "neuron": neuron, "record_id": row["record_id"], **loss})
                all_prediction_rows.append({
                    "outer_animal": animal, "AN": an, "neuron": neuron, "record_id": row["record_id"],
                    "horizon": 2, "state_index": row["state_index"], "input_id": row["input_id"], "target_id": row["target_id"],
                    "input": x2[index].tolist(), "target": y.tolist(), "T2": p2.tolist(),
                    "T1_squared": p12row.tolist(), "persistence": per.tolist(), "source_mean": sm.tolist(), "losses": loss,
                })

    summaries = {
        "h1": score_hierarchy(record_loss_rows[1], ("T1", "persistence", "source_mean"), plan),
        "h2": score_hierarchy(record_loss_rows[2], ("T2", "T1_squared", "persistence", "source_mean"), plan),
    }
    output = {
        "schema": "toyoshima_predictive_state_round.independent_card3_reference.v1",
        "protocol_sha256": digest(PROTOCOL_PATH),
        "source_plan_sha256": digest(PLAN_PATH),
        "source_pins": source["pins"],
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        "methods": {
            "state": "complete nonoverlap 3-cycle blocks starting cycle 4; ψ from exact Fraction moments of float32-stored values; z_cos/z_sin from QR residualization against [1,t] and the Card 2 cycle-phase basis",
            "normalizer": "outer/inner training-only distinct state blocks in union of eligible h1/h2 pairs; donor→record→distinct-state equal; weighted population variance; exact equal component values produce variance zero and undefined joint model",
            "source_weights": "per stratum/horizon donor→record→transition equal from available complete pairs only; donor record denominator includes only records with present literal trace and at least one eligible transition",
            "fit": "augmented multi-output least squares for sum_i w_i ||y-b-Ax||² + λ||A||_F²; unpenalized intercept; no extra column-L2; CV and score loss divide by 3 components",
            "cv": "per outer target animal and AN×neuron stratum; each validation animal equally weighted after its record→transition loss; inner normalizer/weights recomputed from inner training donors only; exact ties prefer larger λ",
            "rollout": "T1² applies the same standardized-coordinate T1 map twice; no second normalization; T2 maps S_j directly to S_(j+2)",
            "scoring": "transition equal within record, available records equal within unit, units equal within AN, ANs equal within animal, scored animals equal; all unsupported slots retained",
        },
        "lambda_grid": list(GRID), "fixture": fixture,
        "counts": {
            **counts, "unit_slots": len(unit_slots), "physical_animals": len({r["animal"] for r in source["records"].values()}),
            "strata": len(strata), "h1_pairs": pair_counts["h1"], "h2_pairs": pair_counts["h2"],
            "source_pair_total_by_outer_fit": dict(source_pair_totals),
            "state_count_distribution": {
                str(count): int(number) for count, number in sorted(Counter(
                    len(trace["states"]) for trace in traces.values() if trace["present"]
                ).items())
            },
            "outer_affine_fits": outer_fit_count, "inner_validation_splits": inner_split_count,
            "inner_lambda_candidate_fits": candidate_fit_count,
            "outer_scored_h1_transitions": len([r for r in all_prediction_rows if r["horizon"] == 1]),
            "outer_scored_h2_transitions": len([r for r in all_prediction_rows if r["horizon"] == 2]),
        },
        "feature_numerics": source["feature_checks"],
        "animal23_AN0_ASER_repeat_audit": {
            "expected_records": aser23["expected_records"], "present_records": aser23["present_records"],
            "missing_records": aser23["missing_records"],
            "rule": "record 24 has missing_label and is excluded from both transition rows and R_a; present record 23 is the sole available repeat",
        },
        "pairs_by_stratum": pair_counts_by_stratum,
        "outer_normalizers": normalizer_rows,
        "tuning": tuning_rows,
        "unit_status": unit_status_rows,
        "record_losses": {"h1": record_loss_rows[1], "h2": record_loss_rows[2]},
        "hierarchical_summaries": summaries,
        "outer_fits": outer_fit_rows,
        "state_features": [
            {
                "state_id": row["state_id"], "record_id": row["record_id"], "animal": row["animal"],
                "AN": row["AN"], "neuron": row["neuron"], "state_index": row["state_index"],
                "cycle_interval": row["cycle_interval"], "cycle_frame_bounds": row["cycle_frame_bounds"],
                "status": row["status"], "s2_exact": row["s2_exact"],
                "vector": None if row["vector"] is None else row["vector"].tolist(),
            }
            for row in sorted(state_index.values(), key=lambda value: (int(value["record_id"]), NEURONS.index(value["neuron"]), value["state_index"]))
        ],
        "predictions": all_prediction_rows,
        "limits": [
            "Reference only: it does not compare against Card 3 producer artifacts or validate their bindings.",
            "Nonoverlap removes frame overlap only; transitions remain dependent within animal and trace.",
            "These processed-observation maps do not test local calibration, time-block transfer, measured inputs, causal control, or general Markovity.",
        ],
    }
    output_path = ROOT / BASE / "review/card3_reference.json"
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "independent_reference_complete",
        "output": str(output_path.relative_to(ROOT)),
        "protocol_sha256": output["protocol_sha256"],
        "source_plan_sha256": output["source_plan_sha256"],
        "counts": output["counts"],
        "feature_numerics": output["feature_numerics"],
        "fixture": output["fixture"],
        "animal23_AN0_ASER_repeat_audit": output["animal23_AN0_ASER_repeat_audit"],
        "h1": {key: value for key, value in summaries["h1"].items() if key not in ("unit_losses", "animal_losses")},
        "h2": {key: value for key, value in summaries["h2"].items() if key not in ("unit_losses", "animal_losses")},
    }, indent=2, sort_keys=True))
    return output


if __name__ == "__main__":
    run_reference()
