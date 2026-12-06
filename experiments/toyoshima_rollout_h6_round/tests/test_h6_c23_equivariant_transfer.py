from __future__ import annotations

import os

for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import json
import sys
from pathlib import Path

import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_c23_equivariant_transfer_card as c23


def _orthogonal(rng: np.random.Generator, determinant: int) -> np.ndarray:
    matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if int(np.sign(np.linalg.det(matrix))) != determinant:
        matrix[:, 0] *= -1.0
    return matrix


def _record(rng: np.random.Generator, *, n_frames: int = 220, H: int = 2, starts: list[int] | None = None) -> dict[str, object]:
    events = list(starts or [21, 41, 61, 81])
    return {
        "H": H,
        "x": rng.normal(size=(n_frames, 3)),
        "phi_true": rng.normal(size=(n_frames, 6, 3)),
        "event_starts": np.asarray(events, dtype=np.int64),
    }


def _features(record: dict[str, object], anchors: list[int], *, phi: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    scalar = np.stack([c23._scalar_feature(record, origin) for origin in anchors])
    iso = np.stack([c23._iso_feature(record, origin, phi) for origin in anchors])
    return scalar, iso


def _covariance(errors: np.ndarray) -> np.ndarray:
    per_record = [np.einsum("nic,njc->ij", row, row) / (row.shape[0] * 3.0) for row in errors]
    steps = np.mean(np.stack(per_record), axis=0)
    steps = (steps + steps.T) * 0.5 + c23.COV_JITTER * np.eye(6)
    np.linalg.cholesky(steps)
    return steps


def test_log_defined_quiet_prefix_uses_invalid_onsets_and_12h_cap() -> None:
    quiet, first = c23._quiet_prefix_window(
        [{"start": 39, "valid": False}, {"start": 50, "target": 4}], 10,
    )
    assert (quiet, first) == (39, 39)
    assert c23._quiet_prefix_window([{"start": 166, "valid": False}], 10) == (120, 166)
    assert c23._quiet_prefix_window([], 10) == (120, None)


def test_rank_deficient_design_reports_undefined_condition_without_hiding_rank() -> None:
    gram = np.asarray([[1.0, 1.0], [1.0, 1.0]])
    rhs = np.asarray([2.0, 2.0])
    beta, diagnostic = c23._fit_ridge(gram, rhs, 0.1)
    assert diagnostic["rank"] == 1
    assert diagnostic["condition"] is None
    assert diagnostic["condition_status"] == "rank_deficient"
    assert np.isfinite(beta).all()

def test_record_loader_recomputes_and_matches_the_locked_quiet_prefix(tmp_path: Path, monkeypatch) -> None:
    rng = np.random.default_rng(2304)
    record_id = "synthetic"
    raw_path = tmp_path / f"{record_id}_gcamp.txt"
    target_path = tmp_path / f"{record_id}_stim_neurons.txt"
    start_path = tmp_path / f"{record_id}_stim_volume_i.txt"
    log_path = tmp_path / f"{record_id}.json"
    raw = rng.uniform(20.0, 100.0, size=(500, 5))
    np.savetxt(raw_path, raw)
    np.savetxt(target_path, np.asarray([1], dtype=np.int64), fmt="%d")
    np.savetxt(start_path, np.asarray([8], dtype=np.int64), fmt="%d")
    log_path.write_text(json.dumps({"events": [{
        "start_frame": 8, "end_frame": 9, "duration_frames": 1,
        "target_index": 1, "valid": True,
    }]}), encoding="utf-8")
    monkeypatch.setattr(c23.h6_c22, "_event_log_path", lambda _record_id: log_path)
    manifest = {"source_path": str(raw_path), "frame_count": "500", "rate_hz": "0.4"}
    preflight = {
        "nominal_n_frames": 500, "H_step": 2,
        "quiet_prefix_end": 8, "first_possible_logged_onset": 8,
    }
    loaded = c23._load_record(record_id, manifest, preflight)
    assert loaded["H"] == 2
    assert loaded["quiet_end"] == 8
    assert loaded["event_starts"].tolist() == [8]
    mutated_raw = raw.copy()
    mutated_raw[8:] = np.clip(mutated_raw[8:] + 80.0, 0.0, 200.0)
    np.savetxt(raw_path, mutated_raw)
    loaded_after_suffix_change = c23._load_record(record_id, manifest, preflight)
    for field in ("mean", "scale", "components", "eigenvalues"):
        np.testing.assert_array_equal(
            getattr(loaded_after_suffix_change["chart"], field),
            getattr(loaded["chart"], field),
        )


def test_independent_source_and_target_o3_reflections_preserve_coefficients_means_and_es() -> None:
    rng = np.random.default_rng(2301)
    scalar_truth = rng.normal(size=24)
    iso_truth = rng.normal(size=12)
    base_sources: dict[str, dict[str, object]] = {}
    source_targets: dict[str, np.ndarray] = {}
    source_errors: list[np.ndarray] = []
    for index in range(4):
        anchors = [20, 24, 28, 32, 36, 40]
        record = _record(rng, starts=[origin + 1 for origin in anchors])
        scalar, iso = _features(record, anchors)
        noise = 0.03 * rng.normal(size=(len(anchors), 6, 3))
        target = c23._predict(scalar, scalar_truth) + c23._predict(iso, iso_truth) + noise
        base_sources[str(index)] = record
        source_targets[str(index)] = target
        source_errors.append(noise)

    scalar_rows = {
        record_id: {"scalar": _features(record, [20, 24, 28, 32, 36, 40])[0], "target": source_targets[record_id]}
        for record_id, record in base_sources.items()
    }
    gram, rhs, _ = c23._aggregate_gram(scalar_rows, "scalar", "target")
    scalar_beta, _ = c23._fit_ridge(gram, rhs, 0.01)
    iso_rows: dict[str, dict[str, np.ndarray]] = {}
    for record_id, record in base_sources.items():
        scalar, iso = _features(record, [20, 24, 28, 32, 36, 40])
        iso_rows[record_id] = {"iso": iso, "target": source_targets[record_id] - c23._predict(scalar, scalar_beta)}
    iso_gram, iso_rhs, _ = c23._aggregate_gram(iso_rows, "iso", "target")
    iso_beta, _ = c23._fit_ridge(iso_gram, iso_rhs, 0.01)

    rotated_sources: dict[str, dict[str, object]] = {}
    rotated_scalar_rows: dict[str, dict[str, np.ndarray]] = {}
    rotated_iso_rows: dict[str, dict[str, np.ndarray]] = {}
    rotated_errors: list[np.ndarray] = []
    for index, (record_id, record) in enumerate(base_sources.items()):
        q = _orthogonal(rng, -1 if index % 2 == 0 else 1)
        rotated = dict(record)
        rotated["x"] = np.asarray(record["x"]) @ q.T
        rotated["phi_true"] = np.asarray(record["phi_true"]) @ q.T
        rotated_sources[record_id] = rotated
        scalar, iso = _features(rotated, [20, 24, 28, 32, 36, 40])
        rotated_target = source_targets[record_id] @ q.T
        rotated_scalar_rows[record_id] = {"scalar": scalar, "target": rotated_target}
        rotated_iso_rows[record_id] = {"iso": iso, "target": rotated_target - c23._predict(scalar, scalar_beta)}
        rotated_errors.append(source_errors[index] @ q.T)
    rotated_g, rotated_r, _ = c23._aggregate_gram(rotated_scalar_rows, "scalar", "target")
    rotated_scalar_beta, _ = c23._fit_ridge(rotated_g, rotated_r, 0.01)
    rotated_iso_g, rotated_iso_r, _ = c23._aggregate_gram(rotated_iso_rows, "iso", "target")
    rotated_iso_beta, _ = c23._fit_ridge(rotated_iso_g, rotated_iso_r, 0.01)
    np.testing.assert_allclose(rotated_scalar_beta, scalar_beta, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(rotated_iso_beta, iso_beta, rtol=1e-10, atol=1e-10)

    target_record = _record(rng, starts=[151, 171, 191])
    target_anchors = [150, 170]
    target_scalar, target_iso = _features(target_record, target_anchors)
    target_mean = c23._predict(target_scalar, scalar_beta) + c23._predict(target_iso, iso_beta)
    target_truth = target_mean + rng.normal(scale=0.2, size=target_mean.shape)
    q_target = _orthogonal(rng, -1)
    rotated_target = dict(target_record)
    rotated_target["x"] = np.asarray(target_record["x"]) @ q_target.T
    rotated_target["phi_true"] = np.asarray(target_record["phi_true"]) @ q_target.T
    rot_scalar, rot_iso = _features(rotated_target, target_anchors)
    rotated_mean = c23._predict(rot_scalar, rotated_scalar_beta) + c23._predict(rot_iso, rotated_iso_beta)
    np.testing.assert_allclose(rotated_mean, target_mean @ q_target.T, rtol=1e-11, atol=1e-11)

    source_error_array = np.stack(source_errors)
    rotated_error_array = np.stack(rotated_errors)
    covariance = _covariance(source_error_array)
    rotated_covariance = _covariance(rotated_error_array)
    np.testing.assert_allclose(rotated_covariance, covariance, rtol=1e-11, atol=1e-11)
    assert np.linalg.eigvalsh(covariance).min() > 0.0
    cov9 = c23._covariance_subset(covariance, c23.W24_STEPS)
    normals = rng.normal(size=(2, 128, 9))
    normals_rotated = normals.reshape(2, 128, 3, 3) @ q_target.T
    score = c23._score_distribution(target_mean[0, 1:4], target_truth[0, 1:4], cov9, normals)
    rotated_score = c23._score_distribution(
        (target_mean[0, 1:4] @ q_target.T), (target_truth[0, 1:4] @ q_target.T),
        cov9, normals_rotated.reshape(2, 128, 9),
    )
    np.testing.assert_allclose(rotated_score["energy_score"], score["energy_score"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(rotated_score["nll"], score["nll"], rtol=1e-11, atol=1e-11)
    assert rotated_score["joint_coverage"] == score["joint_coverage"]


def test_directional_increment_reduces_heldout_error_with_identifiable_iso_design() -> None:
    rng = np.random.default_rng(2302)
    n_train, n_test = 300, 120
    scalar_beta = rng.normal(scale=0.2, size=24)
    iso_beta = rng.normal(scale=0.3, size=12)
    scalar = rng.normal(size=(n_train + n_test, 6, 3, 24))
    iso = rng.normal(size=(n_train + n_test, 6, 3, 12))
    target = c23._predict(scalar, scalar_beta) + c23._predict(iso, iso_beta)
    target += rng.normal(scale=0.005, size=target.shape)
    train_scalar = {"source": {"scalar": scalar[:n_train], "residual": target[:n_train]}}
    gram, rhs, _ = c23._aggregate_gram(train_scalar, "scalar", "residual")
    fitted_scalar, _ = c23._fit_ridge(gram, rhs, 1e-4)
    train_iso = {"source": {
        "iso": iso[:n_train],
        "residual": target[:n_train] - c23._predict(scalar[:n_train], fitted_scalar),
    }}
    iso_gram, iso_rhs, _ = c23._aggregate_gram(train_iso, "iso", "residual")
    fitted_iso, diagnostics = c23._fit_ridge(iso_gram, iso_rhs, 1e-4)
    scalar_error = target[n_train:] - c23._predict(scalar[n_train:], fitted_scalar)
    shared_error = scalar_error - c23._predict(iso[n_train:], fitted_iso)
    assert diagnostics["rank"] == 12
    assert float(np.mean(shared_error**2)) < 0.1 * float(np.mean(scalar_error**2))


def _fold_record(rng: np.random.Generator, record_id: str, *, target: bool = False) -> dict[str, object]:
    H = 2
    starts = [11, 21, 31, 41, 51, 61, 83, 85, 101, 105]
    if target:
        starts = [11, 21, 31, 41, 51, 61, 71, 81, 301]
    return {
        "record_id": record_id, "H": H, "quiet_end": 8,
        "edges": np.arange(0, 141, 10, dtype=np.int64),
        "x": rng.normal(size=(500, 3)), "phi_true": rng.normal(size=(500, 6, 3)),
        "event_starts": np.asarray(starts, dtype=np.int64),
    }


def test_target_suffix_and_early_labels_cannot_change_source_selection_or_main_forecast() -> None:
    rng = np.random.default_rng(2303)
    source_ids = ["s0", "s1", "s2"]
    records: dict[str, dict[str, object]] = {record_id: _fold_record(rng, record_id) for record_id in source_ids}
    target_id = "t"
    records[target_id] = _fold_record(rng, target_id, target=True)
    outer_sources = c23._outer_source_ids([*source_ids, target_id], target_id)
    assert outer_sources == source_ids
    assert target_id not in outer_sources

    selected_before, _ = c23._select_scalar_lambda(records, outer_sources)
    assert selected_before is not None
    source_model = c23._fit_final_source(records, outer_sources, selected_before, 0.1)
    covariance_before, _ = c23._source_calibration_covariance(records, outer_sources, source_model)

    target = records[target_id]

    budget_anchors = [10, 20, 30, 40, 50, 60, 70, 80]
    (scalar8_before, _), _ = c23._adapt_target(
        target, source_model, budget_anchors,
        selected_scalar_lambda=selected_before, selected_iso_lambda=0.1,
    )
    changed_target = dict(target)
    changed_x = np.asarray(target["x"]).copy()
    for origin in budget_anchors:
        changed_x[origin + np.arange(1, 7) * int(target["H"])] += rng.normal(scale=1.0, size=(6, 3))
    changed_target["x"] = changed_x
    records[target_id] = changed_target
    (scalar8_after, _), _ = c23._adapt_target(
        changed_target, source_model, budget_anchors,
        selected_scalar_lambda=selected_before, selected_iso_lambda=0.1,
    )
    assert not np.allclose(scalar8_before["scalar_beta"], scalar8_after["scalar_beta"])

    selected_after, _ = c23._select_scalar_lambda(records, outer_sources)
    assert selected_after == selected_before
    source_model_after = c23._fit_final_source(records, outer_sources, selected_after, 0.1)
    covariance_after, _ = c23._source_calibration_covariance(records, outer_sources, source_model_after)
    np.testing.assert_array_equal(source_model_after["scalar_beta"], source_model["scalar_beta"])
    np.testing.assert_array_equal(source_model_after["iso_beta"], source_model["iso_beta"])
    np.testing.assert_array_equal(covariance_after, covariance_before)

    test_origin = 350
    before_arrays = c23._event_arrays(target, [test_origin], source_model["ar"])
    after_arrays = c23._event_arrays(changed_target, [test_origin], source_model["ar"])
    before_forecast = before_arrays["baseline"] + c23._predict(before_arrays["scalar"], source_model["scalar_beta"])
    after_forecast = after_arrays["baseline"] + c23._predict(after_arrays["scalar"], source_model["scalar_beta"])
    np.testing.assert_array_equal(after_forecast, before_forecast)

    suffix_changed = dict(changed_target)
    suffix_x = np.asarray(changed_target["x"]).copy()
    suffix_x[test_origin + np.arange(1, 7) * int(target["H"])] += 50.0
    suffix_changed["x"] = suffix_x
    suffix_arrays = c23._event_arrays(suffix_changed, [test_origin], source_model["ar"])
    suffix_forecast = suffix_arrays["baseline"] + c23._predict(suffix_arrays["scalar"], source_model["scalar_beta"])
    np.testing.assert_array_equal(suffix_forecast, before_forecast)
