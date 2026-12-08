"""Guards for the M3 A/B/C neural backbone, basis and prefix audit."""
from __future__ import annotations

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from experiments.magi_hg_round import m3_ibl_abc_neural as neural
from experiments.magi_hg_round import m3_ibl_launch as m3
from experiments.magi_hg_round.m0_ibl_sources import IntakeError

WINDOWS = ((10, 190), (580, 760), (760, 940))
PANEL = [list(range(600, 620)), list(range(10, 30))]
IDS = [cluster for region in PANEL for cluster in region]


def _protocol() -> dict:
    return {
        "information": {
            "origin_offsets_s": {"fit_inclusive": [1, 150], "eval_inclusive": [0, 150]},
            "target_horizons_ms": [100, 500, 1000, 5000, 15000, 30000],
        },
        "interventions": {"bin_ms": [1000, 250, 100],
                          "dimensions": [2, 4, 8, 16, 40]},
    }


def _synthetic_phases(rng: np.random.Generator, windows=WINDOWS) -> list[dict]:
    phases = []
    ids = np.asarray(IDS, dtype=np.int64)
    for start, end in windows:
        seconds = end - start
        native = seconds * 10
        base = rng.uniform(0.35, 2.0, size=40)
        phase = rng.uniform(0.0, 2.0 * np.pi, size=40)
        bin_index = np.arange(native, dtype=np.float64)[:, None]
        modulation = 1.0 + 0.28 * np.sin(2.0 * np.pi * bin_index / 690.0 + phase[None, :])
        counts = rng.poisson(base[None, :] * modulation)
        times, clusters = [], []
        for row_index in range(native):
            row = counts[row_index]
            total = int(row.sum())
            if total:
                units = np.repeat(np.arange(40, dtype=np.int64), row)
                times.append(start + row_index * 0.1 + rng.random(total) * 0.1)
                clusters.append(ids[units])
        phases.append({"span": [int(start), int(end)],
                       "times": np.concatenate(times),
                       "clusters": np.concatenate(clusters).astype(np.int64)})
    return phases


def _fit_reference(regions_1s: list[np.ndarray]) -> dict:
    rates = regions_1s[0] / 20.0
    mean = rates.mean(axis=0)
    scale = rates.std(axis=0)
    x, y = rates[:-1] - mean, rates[1:] - mean
    denominator = np.einsum("td,td->d", x, x)
    rho = np.clip(np.einsum("td,td->d", x, y) / denominator, 0.0, neural.RHO_BOUND)
    return {"mean_hz_per_unit": mean.tolist(), "rho": rho.tolist(),
            "scale_hz_per_unit": scale.tolist(), "source": "synthetic"}


def _counts_for_phases(phases: list[dict], bin_ms: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    edges = [m3._phase_edges(phase["span"][0], phase["span"][1], bin_ms) for phase in phases]
    units = [m3._unit_counts(phase["times"], phase["clusters"], IDS, edge)
             for phase, edge in zip(phases, edges, strict=True)]
    return units, [m3._region_counts(counts) for counts in units]


def _build_spec(phases: list[dict], windows=WINDOWS) -> dict:
    _, regions_1s = _counts_for_phases(phases, 1000)
    witness = {name: {"counts": regions_1s[index], "source": "synthetic"}
               for index, name in enumerate(neural.PHASES)}
    return {"panel": copy.deepcopy(PANEL), "windows": [list(row) for row in windows],
            "witness": witness, "fit_reference": _fit_reference(regions_1s)}


def _synthetic_animal(seed: int = 71, windows=WINDOWS):
    rng = np.random.default_rng(seed)
    phases = _synthetic_phases(rng, windows)
    spec = _build_spec(phases, windows)
    return spec, {"phases": phases}, _protocol()


def test_prepare_absolute_origins_and_exact_target_windows():
    spec, admitted, protocol = _synthetic_animal()
    data = neural.prepare(spec, admitted, protocol)

    assert data.horizons_ms == neural.HORIZONS_MS
    assert data.fit_origins_s.dtype.kind == "i" and data.eval_origins_s.dtype.kind == "i"
    np.testing.assert_array_equal(data.fit_origins_s,
                                  np.arange(WINDOWS[0][0] + 1, WINDOWS[0][0] + 151))
    np.testing.assert_array_equal(data.eval_origins_s,
                                  np.arange(WINDOWS[2][0], WINDOWS[2][0] + 151))
    assert data.fit_origins_s[0] == 11 and data.fit_origins_s[-1] == 160
    assert data.eval_origins_s[0] == 760 and data.eval_origins_s[-1] == 910

    assert data.targets_fit.shape == (150, 6, 2)
    assert data.targets_eval.shape == (151, 6, 2)
    assert data.base_fit.shape == data.targets_fit.shape
    assert data.base_eval.shape == data.targets_eval.shape
    assert data.global_fit.shape == (150, 1) and data.global_eval.shape == (151, 1)

    _, regions_100 = _counts_for_phases(admitted["phases"], 100)
    _, regions_1s = _counts_for_phases(admitted["phases"], 1000)
    np.testing.assert_array_equal(data.targets_fit[0, 0], regions_100[0][10] / 2.0)
    np.testing.assert_array_equal(data.targets_fit[0, 1],
                                  regions_100[0][10:15].sum(axis=0) / 10.0)
    np.testing.assert_array_equal(data.targets_fit[0, 2], regions_1s[0][1] / 20.0)
    np.testing.assert_array_equal(data.targets_fit[-1, 5], regions_1s[0][179] / 20.0)
    np.testing.assert_array_equal(data.targets_eval[0, 0], regions_100[2][0] / 2.0)
    np.testing.assert_array_equal(data.targets_eval[0, 3], regions_1s[2][4] / 20.0)
    np.testing.assert_array_equal(data.targets_eval[-1, 5], regions_1s[2][179] / 20.0)

    region_100 = np.zeros((1800, 2), dtype=np.int64)
    region_100[10] = [1, 2]
    region_100[15] = [5, 6]
    region_1s = np.zeros((180, 2), dtype=np.int64)
    region_1s[1] = [7, 8]
    endpoint_targets = neural._targets_for_origins(
        region_1s, region_100, np.array([1], dtype=np.int64), neural.HORIZONS_MS)
    assert endpoint_targets[0, 0, 0] == 0.5 and endpoint_targets[0, 0, 1] == 1.0
    assert endpoint_targets[0, 1, 0] == 0.1 and endpoint_targets[0, 1, 1] == 0.2
    assert endpoint_targets[0, 2, 0] == 7.0 / 20.0

    with pytest.raises(IntakeError, match="escaped"):
        neural._targets_for_origins(np.zeros((179, 2), dtype=np.int64),
                                    np.zeros((1790, 2), dtype=np.int64),
                                    np.array([150], dtype=np.int64), neural.HORIZONS_MS)


def test_prepare_conserves_counts_and_rejects_witness_or_conservation_corruption(monkeypatch):
    spec, admitted, protocol = _synthetic_animal(seed=73)
    data = neural.prepare(spec, admitted, protocol)
    for bin_ms in neural.BIN_MS:
        assert data.conservation["bin_ms"][str(bin_ms)]["unit_max_abs_diff"] == 0
        assert data.conservation["bin_ms"][str(bin_ms)]["region_max_abs_diff"] == 0
    assert data.conservation["one_second_witness"]["fit"]["max_abs_diff"] == 0

    broken_witness = copy.deepcopy(spec)
    broken_witness["witness"]["fit"]["counts"] = np.array(
        broken_witness["witness"]["fit"]["counts"], dtype=np.int64, copy=True)
    broken_witness["witness"]["fit"]["counts"][0, 0] += 1
    with pytest.raises(IntakeError, match="witness"):
        neural.prepare(broken_witness, admitted, protocol)

    original = m3._unit_counts

    def corrupt_fine(times, clusters, ids, edges):
        counts = original(times, clusters, ids, edges)
        if len(edges) >= 2 and np.isclose(np.diff(edges)[0], 0.1):
            counts = np.array(counts, copy=True)
            counts[0, 0] += 1
        return counts

    monkeypatch.setattr(m3, "_unit_counts", corrupt_fine)
    with pytest.raises(IntakeError, match="conserve"):
        neural.prepare(spec, admitted, protocol)


def test_unreleased_observations_and_an_unused_embargo_do_not_enter_predictions():
    spec, admitted, protocol = _synthetic_animal(seed=79)
    data = neural.prepare(spec, admitted, protocol)
    with_embargo = copy.deepcopy(admitted)
    with_embargo["embargo"] = {"times": np.array([195.25, 196.25]),
                               "clusters": np.array([IDS[0], IDS[1]])}
    same = neural.prepare(spec, with_embargo, protocol)
    np.testing.assert_array_equal(same.targets_fit, data.targets_fit)
    np.testing.assert_array_equal(same.base_eval, data.base_eval)
    np.testing.assert_array_equal(same.global_eval, data.global_eval)

    changed = copy.deepcopy(admitted)
    evaluation = changed["phases"][2]
    evaluation["times"] = np.concatenate([evaluation["times"],
                                          [float(WINDOWS[2][0] + 155.25)]])
    evaluation["clusters"] = np.concatenate([evaluation["clusters"],
                                             np.asarray([IDS[0]], dtype=np.int64)])
    changed_spec = _build_spec(changed["phases"])
    changed_data = neural.prepare(changed_spec, changed, protocol)

    np.testing.assert_array_equal(changed_data.base_eval, data.base_eval)
    np.testing.assert_array_equal(changed_data.global_eval, data.global_eval)
    np.testing.assert_array_equal(neural.neural_predictions(changed_data, 100, 8)[1],
                                  neural.neural_predictions(data, 100, 8)[1])
    np.testing.assert_array_equal(changed_data.targets_eval[:, :2, :],
                                  data.targets_eval[:, :2, :])
    assert not np.array_equal(changed_data.targets_eval[:, 5, :], data.targets_eval[:, 5, :])


def test_basis_is_shared_orthonormal_zero_sum_and_mean_preserving():
    spec, admitted, protocol = _synthetic_animal(seed=83)
    data = neural.prepare(spec, admitted, protocol)
    for basis in data._spatial_basis:
        assert basis.shape == (20, 20)
        np.testing.assert_allclose(basis.T @ basis, np.eye(20), rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(basis[:, 0], np.full(20, 1.0 / np.sqrt(20)),
                                   rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(basis[:, 1:].sum(axis=0), np.zeros(19),
                                   rtol=0.0, atol=1e-12)
    audit = data.basis_audit
    assert audit["source_bin_ms"] == 100 and audit["fit_only"] is True
    assert audit["projected_training_columns_centered"] is True
    assert audit["shared_across_bin_ms"] == list(neural.BIN_MS)
    assert audit["coordinates_per_region_by_dim"]["2"] == 1
    assert audit["coordinates_per_region_by_dim"]["40"] == 20
    json.dumps(audit)


def test_d2_at_1s_is_the_shared_intercept_only_head_and_higher_dims_change_it():
    spec, admitted, protocol = _synthetic_animal(seed=89)
    data = neural.prepare(spec, admitted, protocol)
    fit_prediction, eval_prediction = neural.neural_predictions(data, 1000, 2)
    assert fit_prediction.shape == (150, 6, 2) and eval_prediction.shape == (151, 6, 2)
    for column in range(6):
        for region in range(2):
            intercept = (data.targets_fit[:, column, region]
                         - data.base_fit[:, column, region]).mean()
            np.testing.assert_allclose(
                fit_prediction[:, column, region],
                data.base_fit[:, column, region] + intercept, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(
                eval_prediction[:, column, region],
                data.base_eval[:, column, region] + intercept, rtol=0.0, atol=1e-12)
    assert not np.allclose(fit_prediction, data.base_fit, rtol=0.0, atol=1e-12)
    fine_fit, fine_eval = neural.neural_predictions(data, 100, 8)
    assert fine_fit.shape == fit_prediction.shape and fine_eval.shape == eval_prediction.shape
    assert not np.allclose(fine_eval, eval_prediction, rtol=0.0, atol=1e-12)


def test_d4_first_contrast_detects_an_equal_mean_exchange_that_d2_cannot_see():
    spec, admitted, protocol = _synthetic_animal(seed=113)
    data = neural.prepare(spec, admitted, protocol)
    target_second = 80
    rows, projections = [], []
    for sign in (1, -1):
        row = np.full(40, 1000, dtype=np.int64)
        region_projections = []
        for region in range(2):
            direction = data._spatial_basis[region][:, 1]
            exchange = np.rint(50.0 * direction).astype(np.int64)
            exchange[-1] = -int(exchange[:-1].sum())
            row[region * 20:(region + 1) * 20] += sign * exchange
            region_projections.append(float(exchange @ direction))
        rows.append(row)
        projections.append(region_projections)
    assert all(int(row[:20].sum()) == 20000 and int(row[20:].sum()) == 20000 for row in rows)
    assert all(abs(value) > 1.0 for value in projections[0] + projections[1])

    def clone_with_eval_second(row: np.ndarray):
        phases = list(data._unit_counts[1000])
        arrays = [np.array(counts, copy=True) for counts in phases]
        arrays[2][target_second] = row
        units = dict(data._unit_counts)
        units[1000] = tuple(arrays)
        return replace(data, _unit_counts=units)

    left, right = clone_with_eval_second(rows[0]), clone_with_eval_second(rows[1])
    left_second, _ = neural._second_stats(left._unit_counts[1000][2], 1000,
                                          left._spatial_basis, 4)
    right_second, _ = neural._second_stats(right._unit_counts[1000][2], 1000,
                                           right._spatial_basis, 4)
    assert abs(float(left_second[target_second, 0, 0])) > 1.0
    assert np.isclose(left_second[target_second, 0, 0],
                      -right_second[target_second, 0, 0], rtol=1e-12, atol=1e-12)
    _, d2_left = neural.neural_predictions(left, 1000, 2)
    _, d2_right = neural.neural_predictions(right, 1000, 2)
    np.testing.assert_array_equal(d2_left, d2_right)

    fit4_left, d4_left = neural.neural_predictions(left, 1000, 4)
    fit4_right, d4_right = neural.neural_predictions(right, 1000, 4)
    np.testing.assert_array_equal(fit4_left, fit4_right)
    np.testing.assert_array_equal(d4_left[:target_second + 1], d4_right[:target_second + 1])
    assert not np.array_equal(d4_left[target_second + 1], d4_right[target_second + 1])
    assert not np.array_equal(d4_left, d4_right)


def test_global_proxy_is_the_causal_fit_standardized_five_second_ewma():
    spec, admitted, protocol = _synthetic_animal(seed=97)
    data = neural.prepare(spec, admitted, protocol)
    regions = data._region_counts
    center, scale = neural._standardize_fit(regions[1000][0] / 20.0)
    fit_series = (((regions[1000][0] / 20.0) - center) / scale).mean(axis=1, keepdims=True)
    calibration_series = (((regions[1000][1] / 20.0) - center) / scale).mean(axis=1, keepdims=True)
    evaluation_series = (((regions[1000][2] / 20.0) - center) / scale).mean(axis=1, keepdims=True)
    fit_means = m3._causal_edges(fit_series, 1000, neural.GLOBAL_HALF_LIFE_S)
    calibration_means = m3._causal_edges(calibration_series, 1000, neural.GLOBAL_HALF_LIFE_S)
    evaluation_means = m3._causal_edges(evaluation_series, 1000, neural.GLOBAL_HALF_LIFE_S,
                                        initial=calibration_means[-1])
    np.testing.assert_allclose(data.global_fit, fit_means[data._fit_offsets],
                               rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(data.global_eval, evaluation_means[data._eval_offsets],
                               rtol=0.0, atol=1e-15)
    assert np.any(data.global_fit != 0.0) and np.any(data.global_eval != 0.0)


def test_prefix_audit_is_exact_through_each_cut_and_detects_past_counts():
    spec, admitted, protocol = _synthetic_animal(seed=101)
    data = neural.prepare(spec, admitted, protocol)
    before_fit, before_eval = neural.neural_predictions(data, 100, 40)
    before_counts = np.array(data._unit_counts[100][2], copy=True)

    audit = neural.audit_prefix(data)
    assert audit["pass"] is True
    json.dumps(audit)
    basis_digest, fit_digest = neural._trained_digests(data)
    assert audit["trained_basis_sha256"] == basis_digest
    assert audit["backbone_fit_sha256"] == fit_digest
    for key, cut in (("+60", 60), ("+120", 120)):
        record = audit["cuts"][key]
        assert record["cut_absolute_s"] == WINDOWS[2][0] + cut
        assert record["origins_compared_through_cut"] == cut + 1
        future = record["future_perturbation"]
        assert future["design_d40_bin100_max_abs_diff_through_cut"] == 0.0
        assert future["base_ewma_max_abs_diff_through_cut"] == 0.0
        assert future["base_forecast_max_abs_diff_through_cut"] == 0.0
        assert future["global_proxy_max_abs_diff_through_cut"] == 0.0
        assert future["design_d40_bin100_first_future_max_abs_diff"] > 0.0
        assert future["base_ewma_first_future_max_abs_diff"] > 0.0
        assert future["base_forecast_first_future_max_abs_diff"] > 0.0
        assert future["global_proxy_first_future_max_abs_diff"] > 0.0
        delivered = record["delivered_control"]
        assert delivered["design_d40_bin100_max_abs_diff_at_cut"] > 0.0
        assert delivered["base_ewma_max_abs_diff_at_cut"] > 0.0
        assert delivered["base_forecast_max_abs_diff_at_cut"] > 0.0
        assert delivered["global_proxy_max_abs_diff_at_cut"] > 0.0

    after_fit, after_eval = neural.neural_predictions(data, 100, 40)
    np.testing.assert_array_equal(before_fit, after_fit)
    np.testing.assert_array_equal(before_eval, after_eval)
    np.testing.assert_array_equal(before_counts, data._unit_counts[100][2])

    perturbed = neural._perturb_eval_counts(data, 60, None)
    perturbed_fit, perturbed_eval = neural.neural_predictions(perturbed, 100, 40)
    np.testing.assert_array_equal(perturbed_fit, before_fit)
    through = data._eval_offsets <= 60
    np.testing.assert_array_equal(perturbed_eval[through], before_eval[through])
    assert not np.array_equal(perturbed_eval[~through][0], before_eval[~through][0])


def test_protocol_edges_and_public_design_guards():
    spec, admitted, protocol = _synthetic_animal(seed=107)

    bad_dimensions = copy.deepcopy(protocol)
    bad_dimensions["interventions"]["dimensions"] = [2, 8]
    with pytest.raises(IntakeError, match="dimensions"):
        neural.prepare(spec, admitted, bad_dimensions)

    bad_window = copy.deepcopy(spec)
    bad_window["windows"][2] = [760, 939]
    with pytest.raises(IntakeError, match="180"):
        neural.prepare(bad_window, admitted, protocol)

    nonadjacent = copy.deepcopy(spec)
    nonadjacent["windows"][2] = [761, 941]
    with pytest.raises(IntakeError, match="adjacent"):
        neural.prepare(nonadjacent, admitted, protocol)

    duplicate_panel = copy.deepcopy(spec)
    duplicate_panel["panel"][1][0] = duplicate_panel["panel"][0][0]
    with pytest.raises(IntakeError, match="disjoint"):
        neural.prepare(duplicate_panel, admitted, protocol)

    data = neural.prepare(spec, admitted, protocol)
    with pytest.raises(IntakeError, match="bin width"):
        neural.neural_predictions(data, 500, 2)
    with pytest.raises(IntakeError, match="dimension"):
        neural.neural_predictions(data, 1000, 3)
    with pytest.raises(IntakeError, match="Prepared"):
        neural.audit_prefix(object())
