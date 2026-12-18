"""Scoped checks for the frozen synthetic ID0/ID1 launch implementation."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from experiments.magi_hg_round import id01_launch as launch


@pytest.fixture(scope="module")
def protocol() -> dict:
    return launch.load_protocol()


@pytest.fixture(scope="module")
def config(protocol: dict) -> launch.Id1Config:
    return launch.Id1Config.from_protocol(protocol)


def test_frozen_id1_config_and_grid(protocol: dict, config: launch.Id1Config) -> None:
    assert config.seed == protocol["id"]["seed"]
    assert (config.replicates, config.batch) == (1024, 128)
    assert (config.train_trials, config.unused_trials, config.test_trials) == (28, 4, 16)
    assert (config.pre_bins, config.post_bins, config.bin_ms) == (18, 28, 10)
    assert config.snr_power == (0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28)
    assert config.noise_ar1 == (0.0, 0.75)
    assert config.state_baseline_sd == (0.0, 0.5)
    assert config.kernel_state_interaction_fraction == (0.0, 0.5)
    assert len(launch.id1_grid(config)) == 72
    assert launch._normalized_kernels(config.post_bins)[0].shape == (config.post_bins,)


def test_id0_exact_recovery_and_similarity_orbit(protocol: dict) -> None:
    exact = launch.exact_full_observation(protocol["id"]["seed"], steps=96)
    assert exact["exact"] is True
    assert exact["input"]["rank"] == 2
    assert exact["input"]["all_entries_positive"] is True
    assert exact["input"]["min_eigenvalue"] > 0.0
    assert max(exact["recovery"].values()) < 1e-9

    orbit = launch.similarity_transform(protocol["id"]["seed"], steps=96)
    assert orbit["output_equivalent"] is True
    assert orbit["latent_state_equal"] is False
    assert orbit["parameters_equal"] is False
    assert orbit["max_output_difference"] < 1e-10
    assert max(orbit["parameter_discrepancy"].values()) > 1e-2
    assert max(orbit["recovery_of_transformed"].values()) < 1e-9


def test_equal_energy_fisher_rank_and_zero_direction() -> None:
    result = launch.equal_energy_fisher(64)
    designs = launch._designs(64)
    rank1, full = result["designs"]["rank1"], result["designs"]["full_rank"]
    assert result["equal_energy"] is True
    assert rank1["rank"] == 1
    assert full["rank"] == 2
    assert result["zero_energy_case"]["rank"] == 0
    assert np.allclose(result["zero_energy_case"]["fisher"], 0.0)
    assert len(rank1["null_directions"]) == 1
    null = np.asarray(rank1["null_directions"][0])
    assert abs(float(null @ np.array([1.0, 1.0]))) < 1e-12
    assert np.linalg.norm(np.asarray(rank1["fisher"]) @ null) < 1e-12
    assert rank1["null_response_norm"][0] < 1e-12
    assert full["condition_number"] == pytest.approx(1.0)

    for name, key in (("rank1", "rank1"), ("full_rank", "full_rank"), ("zero_energy", "zero_energy")):
        np.testing.assert_allclose(result["designs"][key]["fisher"], designs[name].T @ designs[name], atol=1e-15)
    assert rank1["total_energy"] == pytest.approx(64.0)
    assert full["total_energy"] == pytest.approx(64.0)


def test_observability_missing_direction_and_exact_equivalent_response() -> None:
    result = launch.observability_and_sensitivity(16)
    obs = result["observability"]
    assert obs["full_observation_rank"] == 2
    assert obs["missing_uncoupled_rank"] == 1
    assert obs["missing_coupled_rank"] == 2

    missing = result["parameter_fisher"]["missing_observation_full_rank_input"]
    assert missing["rank"] == 2
    assert missing["column_norms"]["B10"] == 0.0
    assert missing["column_norms"]["B11"] == 0.0
    assert missing["column_norms"]["B00"] > 1.0
    missing_direction = result["missing_direction"]
    assert missing_direction["exactly_zero_hidden_parameter_sensitivity"] is True
    assert missing_direction["A22_sensitivity_norm"] == 0.0

    eq = result["equivalent_missing_response"]
    assert eq["output_equivalent"] is True
    assert eq["states_differ"] is True
    assert eq["max_output_difference"] == 0.0
    assert eq["max_hidden_state_difference"] > 1.0

    rank1 = result["parameter_fisher"]["full_observation_rank1_input"]
    assert rank1["rank"] == 2
    assert rank1["column_norms"]["B00"] == pytest.approx(rank1["column_norms"]["B01"])
    assert result["separation"]["state_observable_but_parameter_fisher_rank_limited"] is True
    assert result["separation"]["missing_state_but_observed_parameter_sensitive"] is True


def test_replacement_diagnostic_has_four_finite_short_long_replacements() -> None:
    result = launch.replacement_diagnostic(6834173, train_steps=128, test_steps=32, short_path=8)
    assert result["replacements_are_independent"] is True
    for label, steps in (("short", 8), ("long", 32)):
        path = result["paths"][label]
        assert path["steps"] == steps
        assert set(path["replacements"]) == {
            "decoder_truth", "initial_state_truth", "transition_truth", "innovation_truth"
        }
        for record in path["replacements"].values():
            assert math.isfinite(record["mse"])
            assert math.isfinite(record["delta_vs_estimated"])
    assert all(math.isfinite(v) for v in result["fit_errors"].values())


def test_id1_fit_uses_only_the_frozen_training_slice(protocol: dict, config: launch.Id1Config, monkeypatch) -> None:
    cell = launch.Id1Cell(0.16, 0.0, 0.5, 0.5)
    seen: dict[str, object] = {}
    original = launch._fit_models

    def spy(pre, pseudo_pre, post_true, post_pseudo):
        seen["trials"] = pre.shape[1]
        seen["batch"] = pre.shape[0]
        return original(pre, pseudo_pre, post_true, post_pseudo)

    monkeypatch.setattr(launch, "_fit_models", spy)
    launch._simulate_cell(config, cell, 0, n_replicates=2)
    assert seen["trials"] == config.train_trials
    assert seen["batch"] == 2

    rng = np.random.default_rng(np.random.SeedSequence([config.seed, 0, 0]))
    data = launch._simulate_batch(config, cell, 3, rng)
    train = slice(0, config.train_trials)
    test = slice(config.train_trials + config.unused_trials, config.total_trials)
    unused = slice(config.train_trials, config.train_trials + config.unused_trials)
    fits_before = launch._fit_models(data["pre"][:, train], data["pseudo_pre"][:, train],
                                    data["post_true"][:, train], data["post_pseudo"][:, train])
    preds_before = launch._predict(fits_before, data["pre"][:, test])
    data["post_true"][:, test] = 1e9
    data["post_pseudo"][:, test] = -1e9
    data["post_true"][:, unused] = 7.0
    data["post_pseudo"][:, unused] = -7.0
    fits_after = launch._fit_models(data["pre"][:, train], data["pseudo_pre"][:, train],
                                   data["post_true"][:, train], data["post_pseudo"][:, train])
    preds_after = launch._predict(fits_after, data["pre"][:, test])
    for key in fits_before:
        np.testing.assert_array_equal(fits_before[key], fits_after[key])
    for key in preds_before:
        np.testing.assert_array_equal(preds_before[key], preds_after[key])


def test_baseline_comes_from_paired_pseudo_not_true_pulses(config: launch.Id1Config) -> None:
    cell = launch.Id1Cell(0.32, 0.0, 0.5, 0.5)
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, 5, 0]))
    data = launch._simulate_batch(config, cell, 3, rng)
    train = slice(0, config.train_trials)
    pre, pseudo_pre, post_true, post_pseudo = (data[name][:, train] for name in ("pre", "pseudo_pre", "post_true", "post_pseudo"))
    base = launch._fit_models(pre, pseudo_pre, post_true, post_pseudo)
    perturbation = pre.mean(axis=-1, keepdims=True) * np.linspace(0, 100.0, config.post_bins)
    changed = launch._fit_models(pre, pseudo_pre, post_true + perturbation, post_pseudo)
    np.testing.assert_array_equal(base["b_intercept"], changed["b_intercept"])
    np.testing.assert_array_equal(base["b_slope"], changed["b_slope"])
    assert not np.array_equal(base["a_fir"], changed["a_fir"])
    assert not np.array_equal(base["c_interaction"], changed["c_interaction"])


def test_zero_energy_pairing_and_power_normalized_kernels(protocol: dict, config: launch.Id1Config) -> None:
    zero = launch.Id1Cell(0.0, 0.75, 0.5, 0.5)
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, 7, 0]))
    data = launch._simulate_batch(config, zero, 4, rng)
    assert not np.array_equal(data["post_true"], data["post_pseudo"])
    energized = launch.Id1Cell(0.32, 0.75, 0.5, 0.5)
    signal = launch._simulate_batch(config, energized, 4, np.random.default_rng(np.random.SeedSequence([config.seed, 7, 0])))
    np.testing.assert_array_equal(signal["post_pseudo"], data["post_pseudo"])
    np.testing.assert_array_equal(signal["pre"], data["pre"])
    assert not np.array_equal(signal["post_true"], data["post_true"])
    assert bool(np.all(data["pre_eligible"])) is True

    k0, k1 = launch._normalized_kernels(config.post_bins)
    assert np.mean(k0) == pytest.approx(0.0, abs=1e-15)
    assert np.mean(k1) == pytest.approx(0.0, abs=1e-15)
    assert np.mean(k0 * k0) == pytest.approx(1.0)
    assert np.mean(k1 * k1) == pytest.approx(1.0)
    assert float(k0 @ k1) == pytest.approx(0.0, abs=1e-12)

    # Unit stationary residual variance is preserved by the AR(1) construction.
    noise = launch._ar1(np.random.default_rng(11), (1, 4000, 1, 64), 0.75)
    assert float(np.var(noise)) == pytest.approx(1.0, abs=0.05)


def test_placebo_uses_heldout_pseudo_and_the_same_baseline(config: launch.Id1Config) -> None:
    cell = launch.Id1Cell(0.64, 0.0, 0.5, 0.5)
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, 3, 0]))
    data = launch._simulate_batch(config, cell, 3, rng)
    train = slice(0, config.train_trials)
    test = slice(config.train_trials + config.unused_trials, config.total_trials)
    fits = launch._fit_models(data["pre"][:, train], data["pseudo_pre"][:, train],
                              data["post_true"][:, train], data["post_pseudo"][:, train])
    preds = launch._predict(fits, data["pre"][:, test])
    pseudo_preds = launch._predict(fits, data["pseudo_pre"][:, test])
    score = launch._score_batch(preds, pseudo_preds, data["post_true"][:, test], data["post_pseudo"][:, test], config)
    base = np.mean((pseudo_preds["baseline"] - data["post_pseudo"][:, test]) ** 2, axis=(1, 2, 3))
    with_fir = np.mean((pseudo_preds["B"] - data["post_pseudo"][:, test]) ** 2, axis=(1, 2, 3))
    expected = 1.0 - with_fir / base
    np.testing.assert_allclose(score["placebo_gain"], expected, atol=1e-15)


def test_joint_gate_requires_beating_the_same_pulse_controls(config: launch.Id1Config) -> None:
    y = np.zeros((1, 16, 2, 28))
    values = {"A": 4.0, "B": 3.0, "C": 2.0, "baseline": 1.0, "persistence": 1.0,
              "fit_constant": 1.1, "shifted_pseudo": 1.2}
    true = {name: np.full_like(y, value) for name, value in values.items()}
    pseudo = {name: np.ones_like(y) for name in values}
    score = launch._score_batch(true, pseudo, y, y, config)
    assert score["B_pass"].item() and score["C_pass"].item() and score["placebo_ok"].item()
    assert not score["C_response"].item() and not score["joint_pass"].item()


def test_id1_reduced_grid_end_to_end_shape(protocol: dict, config: launch.Id1Config) -> None:
    small = replace(config, replicates=4, batch=2)
    result = launch.simulate_id1(protocol, small, n_replicates=4)
    assert len(result["cells"]) == 72
    assert result["design"]["n_cells"] == 72
    assert result["design"]["batches_per_cell"] == 2
    assert result["design"]["split"]["train_trials"] == 28
    assert result["design"]["split"]["unused_trials"] == 4
    assert result["design"]["split"]["test_trials"] == 16
    assert result["design"]["time"] == {
        "bin_ms": 10, "pre_bins": 18, "post_bins": 28, "pre_ms": 180, "post_ms": 280, "artifact_guard_ms": 40
    }
    assert result["thresholds"]["status"] in {"crossed", "null"}
    assert set(result["null_checks"]) == {
        "full_null", "noise_mixture_null", "interaction_null", "state_null",
        "placebo_all_cells", "controls",
    }
    for cell in result["cells"]:
        assert set(cell["rates"]) == {"B_over_A", "C_over_B", "placebo", "joint", "A_response", "B_response", "C_response"}
        assert cell["rates"]["joint"]["n"] == 4
    import json
    json.dumps(result, allow_nan=False)


def _rate(passes: int, n: int = 64) -> dict:
    return launch._rate_summary(passes, n)


def _threshold_cells(config: launch.Id1Config, active_passes: int) -> list[dict]:
    rows = []
    for ar in config.noise_ar1:
        for sd in config.state_baseline_sd:
            for frac in config.kernel_state_interaction_fraction:
                for snr in config.snr_power:
                    active = sd > 0.0 and frac > 0.0
                    joint = active_passes if (active and snr == config.snr_power[-1]) else 0
                    rows.append({
                        "cell": {
                            "noise_ar1": ar,
                            "state_baseline_sd": sd,
                            "kernel_state_interaction_fraction": frac,
                            "snr_power": snr,
                        },
                        "replicates": 64,
                        "rates": {
                            "B_over_A": _rate(0),
                            "C_over_B": _rate(0),
                            "placebo": _rate(64),
                            "joint": _rate(joint),
                        },
                    })
    return rows


def test_threshold_logic_registered_only_and_finite_null(protocol: dict, config: launch.Id1Config) -> None:
    small = replace(
        config,
        snr_power=(0.0, 0.32),
        replicates=64,
        batch=16,
    )
    small.validate()

    crossed = launch._threshold_summary(small, _threshold_cells(small, active_passes=60))
    assert crossed["status"] == "crossed"
    assert crossed["first_registered_threshold"]["snr_power"] == 0.32
    assert crossed["first_registered_threshold_any_active_regime"]["snr_power"] == 0.32
    assert crossed["by_noise_ar1"]["ar=0.75"]["status"] == "crossed"
    for interval in crossed["monte_carlo"]["active_intervals_at_headline"]:
        assert math.isfinite(interval["B_over_A"]["rate"])
        assert math.isfinite(interval["C_over_B"]["rate"])
        assert math.isfinite(interval["joint"]["rate"])
        assert len(interval["joint"]["wilson95"]) == 2

    null = launch._threshold_summary(small, _threshold_cells(small, active_passes=46))
    assert null["status"] == "null"
    assert null["first_registered_threshold"] is None
    assert null["first_registered_threshold_any_active_regime"] is None
    assert null["best_observed"]["snr_power"] == 0.32
    assert math.isfinite(null["best_observed"]["min_active_joint_rate"])
    assert null["by_noise_ar1"]["ar=0.75"]["status"] == "null"

    assert launch._first_registered([0.0, 0.32], [0.79, 0.50], 0.8) is None
    assert launch._first_registered([0.0, 0.32], [0.2, 0.8], 0.8) == 0.32


def test_wilson_intervals_are_finite_at_boundaries() -> None:
    low = launch._wilson95(0, 1024)
    high = launch._wilson95(1024, 1024)
    mid = launch._wilson95(820, 1024)
    assert low[0] == 0.0 and 0.0 < low[1] < 0.01
    assert high[1] == 1.0 and 0.99 < high[0] < 1.0
    assert mid[0] < 0.8 < mid[1]
    assert all(math.isfinite(x) for x in (*low, *high, *mid))
