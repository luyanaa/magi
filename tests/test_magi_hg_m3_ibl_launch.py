"""Consumer-visible guards for the six-animal MAGI-HG M3 launch."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m3_ibl_launch as m3, m3_ibl_launch_intake as intake
from experiments.magi_hg_round.m0_ibl_sources import IntakeError


def test_half_open_bins_conserve_exactly_for_the_fixed_40_unit_panel():
    ids = list(range(40))
    times = np.array([100.0, 100.0001, 100.0999, 100.1, 100.9999,
                      101.0, 101.0001, 279.9999])
    clusters = np.array([7, 7, 8, 7, 8, 7, 8, 7], dtype=np.uint16)
    coarse_edges, fine_edges = m3._phase_edges(100, 280, 1000), m3._phase_edges(100, 280, 100)
    coarse = m3._unit_counts(times, clusters, ids, coarse_edges)
    fine = m3._unit_counts(times, clusters, ids, fine_edges)
    assert coarse.shape == (180, 40) and fine.shape == (1800, 40)
    assert coarse[0, 7] == 3 and coarse[0, 8] == 2
    assert coarse[1, 7] == 1 and coarse[1, 8] == 1
    assert coarse[179, 7] == 1 and coarse[179, 8] == 0
    assert fine.reshape(180, 10, 40).sum(axis=1).tolist() == coarse.tolist()
    assert m3._check_conservation(fine, coarse, 100) == 0
    assert m3._check_conservation(m3._region_counts(fine), m3._region_counts(coarse), 100) == 0
    with pytest.raises(IntakeError, match="escape"):
        m3._unit_counts(np.array([280.0]), np.array([7], dtype=np.uint16), ids, coarse_edges)
    with pytest.raises(IntakeError, match="escape"):
        m3._unit_counts(np.array([99.9999]), np.array([7], dtype=np.uint16), ids, coarse_edges)
    broken = fine.copy()
    broken[0, 7] += 1
    with pytest.raises(IntakeError, match="conserve"):
        m3._check_conservation(broken, coarse, 100)


def test_unit_counts_preserve_unsorted_region_panel_column_order():
    ids = [600, 601, 10, 11]  # Two Isocortex IDs then two TH IDs; not globally sorted.
    times = np.array([0.1, 0.2, 0.3, 0.4, 1.1])
    clusters = np.array([600, 10, 601, 11, 600], dtype=np.uint16)
    counts = m3._unit_counts(times, clusters, ids, m3._phase_edges(0, 2, 1000))
    np.testing.assert_array_equal(counts, np.array([[1, 1, 1, 1], [1, 0, 0, 0]]))
    np.testing.assert_array_equal(m3._region_counts(counts, units_per_region=2),
                                  np.array([[2, 2], [1, 0]]))
    with pytest.raises(IntakeError, match="unique"):
        m3._unit_counts(times, clusters, [600, 600, 10, 11], m3._phase_edges(0, 2, 1000))


def test_behavior_features_use_only_arrived_values_and_never_choice():
    wheel_t = np.arange(-2.0, 10.0, 0.5)
    wheel_x = np.sin(wheel_t)
    starts = np.arange(0.0, 9.0, 2.0)
    trials = {"intervals_0": starts, "intervals_1": starts + 1.5,
              "stimOn_times": starts + 0.2, "feedback_times": starts + 1.0,
              "choice": np.ones(len(starts))}
    edges = np.array([2.0, 4.0])
    base = m3._behavior_features(trials, wheel_t, wheel_x, edges)

    changed_wheel = wheel_x.copy()
    changed_wheel[wheel_t >= 4.0] += 100.0
    changed = {key: value.copy() for key, value in trials.items()}
    for key in ("intervals_0", "intervals_1", "stimOn_times", "feedback_times"):
        changed[key][2:] += 50.0
    np.testing.assert_array_equal(base, m3._behavior_features(changed, wheel_t, changed_wheel, edges))

    exact = wheel_x.copy()
    exact[np.flatnonzero(wheel_t == 2.0)[0]] += 100.0
    assert np.array_equal(m3._behavior_features(trials, wheel_t, exact, edges)[0], base[0])

    last_before = wheel_x.copy()
    last_before[np.flatnonzero(wheel_t < 2.0)[-1]] += 100.0
    assert not np.array_equal(m3._behavior_features(trials, wheel_t, last_before, edges)[0], base[0])

    future_stim = {key: value.copy() for key, value in trials.items()}
    future_stim["stimOn_times"][1] = 3.8  # start 2.0, stim still after t=2.0 and ordered.
    assert np.array_equal(m3._behavior_features(future_stim, wheel_t, wheel_x, edges)[0], base[0])

    no_choice = {key: value.copy() for key, value in trials.items()}
    no_choice["choice"] *= -1.0
    np.testing.assert_array_equal(base, m3._behavior_features(no_choice, wheel_t, wheel_x, edges))


def test_arrived_start_and_stim_are_used_without_future_feedback_or_end():
    wheel_t = np.arange(-2.0, 8.0, 0.5)
    wheel_x = np.sin(wheel_t)
    trials = {"intervals_0": np.array([0.0, 2.0]),
              "intervals_1": np.array([1.5, np.nan]),
              "stimOn_times": np.array([0.2, 2.2]),
              "feedback_times": np.array([1.0, np.nan]),
              "choice": np.array([1.0, 1.0])}
    base = m3._behavior_features(trials, wheel_t, wheel_x, np.array([3.0]))
    # The arrived start at 2.0 and stimulation at 2.2 are used even though the
    # trial has no later feedback/end.
    assert base[0, 1] == pytest.approx(1.0) and base[0, 2] == pytest.approx(0.8)
    future = {key: value.copy() for key, value in trials.items()}
    future["feedback_times"][1] = 5.0
    future["intervals_1"][1] = 5.5
    np.testing.assert_array_equal(
        base, m3._behavior_features(future, wheel_t, wheel_x, np.array([3.0])))
    deleted = {key: value.copy() for key, value in trials.items()}
    deleted["feedback_times"][1] = np.nan
    deleted["intervals_1"][1] = np.nan
    np.testing.assert_array_equal(
        base, m3._behavior_features(deleted, wheel_t, wheel_x, np.array([3.0])))


def test_fit_behavior_is_bounded_to_fit_rows_and_prehistory():
    wheel_t = np.arange(-2.0, 300.0, 0.5)
    wheel_x = np.sin(wheel_t)
    trials = {"intervals_0": np.array([-10.0, 5.0, 100.0, 190.0]),
              "intervals_1": np.array([-9.0, 6.0, 101.0, 192.0]),
              "stimOn_times": np.array([-9.8, 5.2, 100.2, 190.2]),
              "feedback_times": np.array([-9.0, 5.8, 100.8, 190.8]),
              "choice": np.ones(4)}
    origins = np.array([1.0, 100.0, 150.0])
    fit_trials, fit_wheel_t, fit_wheel_x = m3._fit_behavior_inputs(
        trials, wheel_t, wheel_x, 180.0)
    assert all(len(values) == 3 for values in fit_trials.values())
    assert all(values.max() < 180.0 for values in fit_trials.values())
    assert float(fit_wheel_t.max()) < 180.0
    bounded = m3._behavior_features(fit_trials, fit_wheel_t, fit_wheel_x, origins)

    embargo = {key: np.concatenate([value, [190.0]]) for key, value in trials.items()}
    embargo["intervals_1"][-1] = 192.0
    embargo["stimOn_times"][-1] = 190.2
    embargo["feedback_times"][-1] = 190.8
    embargo_wheel_t = np.concatenate([wheel_t, np.arange(180.0, 240.0, 0.5)])
    embargo_wheel_x = np.concatenate([wheel_x, np.sin(np.arange(180.0, 240.0, 0.5))])
    fit2, fit_wheel_t2, fit_wheel_x2 = m3._fit_behavior_inputs(
        embargo, embargo_wheel_t, embargo_wheel_x, 180.0)
    np.testing.assert_array_equal(
        bounded, m3._behavior_features(fit2, fit_wheel_t2, fit_wheel_x2, origins))
    # The gap row is removed by the half-open fit cutoff, not merely by the origin.
    assert 190.0 not in fit2["intervals_0"]


def test_neural_prefix_ignores_future_bins_and_origins_are_paired():
    rng = np.random.default_rng(23)
    counts = rng.poisson(40, size=(180, 40))
    fit = m3._chart_fit(counts, 1000, 2, 0.01, 0.995)
    z_cal = m3._chart_project(fit, rng.poisson(40, size=(180, 40)), 1000)
    z_eval = m3._chart_project(fit, rng.poisson(40, size=(180, 40)), 1000)
    origins, states, means = m3._eval_states(z_cal, z_eval, 1000, 30)
    assert len(origins) == 151 and origins[0] == 0 and origins[-1] == 150
    fit_origins, _, _ = m3._fit_states(m3._chart_project(fit, counts, 1000), 1000, 30)
    assert len(fit_origins) == 150 and fit_origins[0] == 1 and fit_origins[-1] == 150
    before = m3._predict_horizons(fit, states, means, (1, 5, 15, 30), 1000)

    altered = z_eval.copy()
    altered[7:] += 50.0
    _, altered_states, altered_means = m3._eval_states(z_cal, altered, 1000, 30)
    after = m3._predict_horizons(fit, altered_states, altered_means, (1, 5, 15, 30), 1000)
    for horizon in (1, 5, 15, 30):
        np.testing.assert_array_equal(before[horizon][:8], after[horizon][:8])
        assert not np.array_equal(before[horizon][8:], after[horizon][8:])


def test_local_footer_plan_selects_only_overlapping_row_groups():
    stats = [SimpleNamespace(min=0, max=100, has_min_max=True, null_count=0),
             SimpleNamespace(min=101, max=200, has_min_max=True, null_count=0),
             SimpleNamespace(min=201, max=300, has_min_max=True, null_count=0)]
    metadata = SimpleNamespace(
        num_row_groups=3, num_rows=300,
        row_group=lambda group: SimpleNamespace(
            num_rows=100,
            column=lambda index: SimpleNamespace(statistics=stats[group], total_compressed_size=10)))
    schema = SimpleNamespace(get_field_index=lambda name: {"times": 0, "samples": 1, "clusters": 2}[name])
    parquet = SimpleNamespace(metadata=metadata, schema_arrow=schema)
    plans, required, projected = intake._local_plan(parquet, [[10, 50], [250, 280]])
    assert plans == [[0], [2]] and required == [0, 2] and projected == 60
    with pytest.raises(IntakeError, match="recording support"):
        intake._local_plan(parquet, [[10, 350]])
    unordered_stats = [stats[0], SimpleNamespace(min=50, max=150, has_min_max=True, null_count=0), stats[2]]
    metadata.row_group = lambda group: SimpleNamespace(
        num_rows=100,
        column=lambda index: SimpleNamespace(statistics=unordered_stats[group], total_compressed_size=10))
    with pytest.raises(IntakeError, match="not ordered"):
        intake._local_plan(parquet, [[10, 50]])


def test_local_projection_reads_only_selected_row_groups(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    url = "https://example.invalid/data/example/passingSpikes.table.pqt"
    table = pa.table({"times": pa.array(np.arange(300, dtype=float), type=pa.float64()),
                      "samples": pa.array((np.arange(300) * 10 + 100).astype(np.uint64)),
                      "clusters": pa.array((np.arange(300) % 5).astype(np.uint16))})
    path = tmp_path / intake._cache_name(url)
    pq.write_table(table, path, row_group_size=100)
    pin = {"url": url, "bytes": path.stat().st_size,
           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    plans, loaded, audit = intake._local_projection(
        pin, tmp_path, [[10, 20], [210, 220]], [[0], [2]])
    assert plans == [[0], [2]] and sorted(loaded) == [0, 2]
    assert audit["row_groups"] == [0, 2] and audit["rows_in_object"] == 300
    for span, plan in zip([[10, 20], [210, 220]], plans):
        times, _, _ = intake._clip_checked([loaded[group] for group in plan], span)
        assert len(times) == 10 and times[0] == span[0] and times[-1] == span[1] - 1
    with pytest.raises(IntakeError, match="differs from the archived projection"):
        intake._local_projection(pin, tmp_path, [[10, 20], [210, 220]], [[0], [1]])


def test_chronological_fit_calibration_evaluation_support_is_frozen():
    protocol = contract.load_protocol()
    windows = protocol["m3"]["windows_s_half_open"]
    assert set(windows) == {"CSH_ZAD_019", "ZFM-01936", "DY_010",
                            "ZFM-01935", "UCLA006", "MFD_09"}
    for spans in windows.values():
        validated = intake._validate_windows(spans)
        assert len(validated) == 3 and all(end - start == 180 for start, end in validated)
        assert validated[0][1] <= validated[1][0] and validated[1][1] <= validated[2][0]
    with pytest.raises(IntakeError, match="exactly three"):
        intake._validate_windows([[0, 180], [240, 420]])
    with pytest.raises(IntakeError, match="180"):
        intake._validate_windows([[0, 179], [240, 420], [420, 600]])
    with pytest.raises(IntakeError, match="Fit must end"):
        intake._validate_windows([[0, 180], [100, 280], [280, 460]])
    with pytest.raises(IntakeError, match="Calibration must end"):
        intake._validate_windows([[0, 180], [240, 420], [200, 380]])
    with pytest.raises(IntakeError, match="integers"):
        intake._validate_windows([[0.0, 180.0], [240.0, 420.0], [420.0, 600.0]])


def test_physical_targets_are_identical_across_resolutions_and_arms():
    counts = np.arange(360, dtype=np.int64).reshape(180, 2)
    origins = np.arange(0, 151, dtype=np.int64)
    targets = m3._observed_targets(counts, origins, (1, 5, 15, 30))
    np.testing.assert_allclose(targets[1], counts[:151] / 20.0)
    np.testing.assert_allclose(targets[30], counts[29:180] / 20.0)
    np.testing.assert_allclose(targets[5][0], counts[4] / 20.0)
    with pytest.raises(IntakeError, match="target grid"):
        m3._observed_targets(counts, np.array([151]), (30,))


def test_regional_pca_chart_decoder_is_block_diagonal_and_fit_centered():
    rng = np.random.default_rng(31)
    counts = rng.poisson(np.linspace(0.5, 3.0, 40), size=(180, 40))
    fit = m3._chart_fit(counts, 1000, 8, 0.01, 0.995)
    assert fit.kind == "regional_pca" and fit.components_per_region == 4
    assert fit.decoder_w.shape == (8, 2)
    np.testing.assert_array_equal(fit.decoder_w[:4, 1], np.zeros(4))
    np.testing.assert_array_equal(fit.decoder_w[4:, 0], np.zeros(4))
    rates = counts.reshape(180, 2, 20).mean(axis=2)
    np.testing.assert_allclose(fit.decoder_b, rates.mean(axis=0), atol=1e-12, rtol=0.0)
    z = m3._chart_project(fit, counts, 1000)
    np.testing.assert_allclose(z.mean(axis=0), np.zeros(8), atol=1e-12)
    decoded = m3._decode(fit, z)
    np.testing.assert_allclose(decoded.mean(axis=0), rates.mean(axis=0), atol=1e-12)
    assert fit.poles.max() <= 0.995 and len(fit.explained) == 2
    high = m3._chart_fit(counts, 1000, 16, 0.01, 0.995)
    assert high.components_per_region == 8 and high.decoder_w.shape == (16, 2)
    with pytest.raises(IntakeError, match="paired"):
        m3._chart_fit(counts, 1000, 5, 0.01, 0.995)
    with pytest.raises(IntakeError, match="constant"):
        m3._chart_fit(np.zeros((180, 40), dtype=np.int64), 1000, 2, 0.01, 0.995)


def test_within_fit_placebo_is_a_time_permutation_with_different_coefficients():
    rng = np.random.default_rng(47)
    features = rng.normal(size=(150, 4))
    residual = rng.normal(size=(150, 2))
    shifted = m3._shifted_features(features, m3.PLACEBO_SHIFT_ORIGINS)
    assert not np.array_equal(features, shifted)
    for column in range(4):
        assert sorted(shifted[:, column].tolist()) == sorted(features[:, column].tolist())
    aligned = m3._ridge_correction(features, residual, 0.01)
    placebo = m3._ridge_correction(shifted, residual, 0.01)
    assert not np.allclose(aligned["w"], placebo["w"])
    with pytest.raises(IntakeError, match="within-fit"):
        m3._shifted_features(features, 0)
    with pytest.raises(IntakeError, match="within-fit"):
        m3._shifted_features(features, 150)


def _synthetic_animal(seed: int = 71):
    rng = np.random.default_rng(seed)
    windows = [[0, 180], [240, 420], [420, 600]]
    ids = [600 + index for index in range(20)] + [10 + index for index in range(20)]
    phases = []
    for start, end in windows:
        seconds = end - start
        counts = rng.poisson(rng.uniform(0.2, 3.0, 40), size=(seconds, 40))
        times, clusters = [], []
        for second in range(seconds):
            for unit in range(40):
                number = counts[second, unit]
                if number:
                    times.append(start + second + rng.random(number))
                    clusters.append(np.full(number, ids[unit]))
        phases.append({"span": [start, end], "times": np.concatenate(times),
                       "clusters": np.concatenate(clusters).astype(np.uint16)})
    starts = np.arange(0.0, 900.0, 2.0)
    behavior = {"trials": {"intervals_0": starts, "intervals_1": starts + 1.5,
                           "stimOn_times": starts + 0.2, "feedback_times": starts + 1.0,
                           "choice": np.ones(len(starts))},
                "wheel_t": np.arange(-2.0, 900.0, 0.5)}
    behavior["wheel_x"] = np.sin(behavior["wheel_t"])
    edges = [m3._phase_edges(start, end, 1000) for start, end in windows]
    units = [m3._unit_counts(phase["times"], phase["clusters"], ids, edge)
             for phase, edge in zip(phases, edges, strict=True)]
    regions = [m3._region_counts(unit) for unit in units]
    rates = regions[0] / 20.0
    mean = rates.mean(axis=0)
    x, y = rates[:-1] - mean, rates[1:] - mean
    rho = np.clip(np.einsum("td,td->d", x, y) / np.einsum("td,td->d", x, x), 0.0, 0.995)
    spec = {"panel": [ids[:20], ids[20:]], "windows": windows,
            "witness": {name: {"counts": counts, "source": "synthetic"}
                        for name, counts in zip(m3.PHASES, regions, strict=True)},
            "fit_reference": {"mean_hz_per_unit": mean.tolist(), "rho": rho.tolist(),
                              "scale_hz_per_unit": None, "source": "synthetic"}}
    admitted = {"phases": phases, "behavior": behavior}
    core = {"horizons_s": [1, 5, 15, 30], "mean_half_life_s": 60.0, "rho_bound": 0.995,
            "ridge_relative": 0.01, "bin_ms": [1000, 100], "dimensions": [2, 8],
            "contexts": ["C0", "C2"], "sensitivity_bin_ms": 250,
            "sensitivity_dimensions_at_100ms": [4, 16]}
    return spec, admitted, {"m3": {"core": core}}


def test_synthetic_end_to_end_has_eight_core_arms_locked_sensitivities_and_paired_origins():
    spec, admitted, protocol = _synthetic_animal()
    result = m3._evaluate_animal(spec, admitted, protocol)
    labels = {arm["label"]: arm for arm in result["arms"]}
    core = [label for label, arm in labels.items() if arm["kind"] == "core"]
    assert len(core) == 8 and len(labels) == 16
    assert {arm["label"] for arm in result["arms"] if arm["kind"] == "core"} == {
        m3._arm_label(dim, bin_ms, context)
        for dim in (2, 8) for bin_ms in (1000, 100) for context in ("C0", "C2")}
    assert {(arm["dim"], arm["bin_ms"]) for arm in result["arms"] if arm["kind"] == "sensitivity_resolution"} == {
        (2, 250), (8, 250)}
    assert {(arm["dim"], arm["bin_ms"]) for arm in result["arms"] if arm["kind"] == "sensitivity_representation"} == {
        (4, 100), (16, 100)}
    assert len(result["placebos"]) == 8
    assert len(result["contrasts"]) == 20
    assert all(arm["fit"]["stable"] for arm in result["arms"])
    assert all(arm["horizons"][str(h)]["n_origins"] == 151
               for arm in result["arms"] for h in (1, 5, 15, 30))
    assert all(arm["horizons"][str(h)]["matched_mse_hz2"] >= 0.0
               and np.isfinite(arm["horizons"][str(h)]["matched_mse_hz2"])
               for arm in result["arms"] for h in (1, 5, 15, 30))
    assert all(arm["correction"] is None for arm in result["arms"] if arm["context"] == "C0")
    assert all(arm["correction"] is not None for arm in result["arms"] if arm["context"] == "C2")
    assert result["origin_rule"]["evaluation_origin_count"] == 151
    assert len(result["origin_rule"]["origin_target_sha256"]) == 64
    assert set(result["bin_conservation"]) == {"100", "250", "1000"}
    assert result["count_witness"]["fit"]["max_abs_diff"] == 0
    assert set(result["behavior_only"]["horizons"]) == {"1", "5", "15", "30"}

def test_bounded_plans_and_prior_range_receipts_are_required_exactly():
    stats = [SimpleNamespace(min=0, max=100, has_min_max=True, null_count=0),
             SimpleNamespace(min=101, max=200, has_min_max=True, null_count=0),
             SimpleNamespace(min=201, max=300, has_min_max=True, null_count=0)]
    metadata = SimpleNamespace(
        schema=SimpleNamespace(to_arrow_schema=lambda: SimpleNamespace(get_field_index=lambda _: 0)),
        row_group=lambda group: SimpleNamespace(column=lambda _: SimpleNamespace(statistics=stats[group])))
    groups = [{"times": (0, 10), "samples": (10, 20), "clusters": (20, 30)} for _ in range(3)]
    view = SimpleNamespace(metadata=metadata, groups=groups, received=7)
    plans, projected = intake._plan_windows(view, [[50, 150]], 67)
    assert plans == [[0, 1]] and projected == 67
    with pytest.raises(IntakeError, match="byte ceiling"):
        intake._plan_windows(view, [[50, 150]], 66)
    prior = [{"url": "https://example.invalid/pqt", "purpose": "times", "row_group": 0,
              "byte_range_half_open": [0, 10], "bytes": 10, "sha256": "a" * 64, "listed_etag": '"e"'}]
    ledger = [dict(prior[0])]
    assert intake._verify_prior(ledger, prior) == 1 and ledger[0]["matches_prior_receipt"] is True
    with pytest.raises(IntakeError, match="identity"):
        intake._verify_prior([dict(prior[0], sha256="b" * 64)], prior)
    with pytest.raises(IntakeError, match="no archived prior"):
        intake._verify_prior([dict(prior[0], row_group=1)], prior)

