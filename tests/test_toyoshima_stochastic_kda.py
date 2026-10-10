from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from brain_moe_pinn.diagnostics.toyoshima_spectral_kda import (
    MODEL_NAMES,
    SpectralTransitionModel,
    batch_from_segment,
    fit_calibration_scale,
    free_run_report,
    freeze_protocol,
    load_npz,
    report_test_metrics,
    scale_consistency_report,
    sha256_file,
    write_json,
    _ou_covariance,
    _recover_ou_diffusion_rate,
)
from brain_moe_pinn.diagnostics.covariance_drift import (
    empirical_lag_covariances,
    right_edge_trial_intervals,
)
from brain_moe_pinn.diagnostics.toyoshima_transfer import (
    make_transition_batch,
    project_delay_windows,
    split_raw_time,
    transition_frame_envelope,
)
from brain_moe_pinn.tools.eval_toyoshima_spectral_kda import evaluate
from brain_moe_pinn.tools import train_toyoshima_spectral_kda as trainer
from brain_moe_pinn.diagnostics.finite_sample_gaussian import fit_gaussian_var1
from brain_moe_pinn.tools.train_toyoshima_spectral_kda import (
    _gate_alternate_audit,
    _run_l1_covariance_controls,
)


def _passing_gate_audit() -> dict:
    samples = ("toyoshima_salt__14", "toyoshima_salt__15")
    subjects = ("toyoshima_salt::14", "toyoshima_salt::15")
    return {
        "run_configuration": {
            "source_sample_id": samples[0],
            "target_sample_id": samples[1],
            "lags_s": [2.0, 5.0, 10.0],
        },
        "comparison_contract": {
            "scored_lag_count": 6,
            "all_scored_lags_pass_raw_frame_envelopes": True,
        },
        "basis_runs": {
            "train_only_non_target": {
                "status": "descriptive_observational_audit",
                "pair_members": {
                    "0": {"sample_id": samples[0], "subject": subjects[0]},
                    "1": {"sample_id": samples[1], "subject": subjects[1]},
                },
                "basis": {"excluded_subjects": list(subjects)},
                "projection": {
                    "rank": 14,
                    "shared_channel_names": [f"neuron_{i}" for i in range(11)],
                    "condition_number": 2.0,
                },
                "analysis_contract": {
                    "fit_calibration_test_raw_frame_segments_disjoint": True,
                    "fit_calibration_test_raw_frame_segments_cover_recording": True,
                },
                "lags": {
                    str(horizon): {
                        "status": "scored",
                        "source": {"requested_tau_error_fraction": 0.01},
                        "target": {"requested_tau_error_fraction": 0.012},
                    }
                    for horizon in (2.0, 5.0, 10.0)
                },
            }
        },
    }


def _synthetic_segment(seed: int, frames: int, *, dt_s: float = 0.1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = np.zeros((frames, 14), dtype=np.float64)
    coupling = np.eye(14) * 0.92
    coupling[0, 1] = 0.025
    coupling[1, 0] = -0.018
    control = rng.choice([-1.0, 1.0], size=frames)
    for index in range(1, frames):
        z[index] = coupling @ z[index - 1] + 0.03 * control[index] + 0.12 * rng.standard_normal(14)
    return {
        "z": z,
        "stimulus": control,
        "trial_intervals": np.asarray([[0, frames]], dtype=np.int64),
        "dt_s": np.asarray(dt_s, dtype=np.float64),
        "embed_width_frames": np.asarray(1, dtype=np.int64),
        "raw_start_frame": np.asarray(0, dtype=np.int64),
        "raw_end_frame": np.asarray(frames, dtype=np.int64),
    }


def test_nondiagonal_ou_rate_recovers_exact_finite_step_covariance():
    generator = -0.6 * np.eye(14)
    generator[0, 1] = 0.13
    generator[1, 0] = -0.08
    rate = np.diag(np.linspace(0.12, 0.38, 14))
    rate[0, 2] = rate[2, 0] = 0.015
    finite_step = _ou_covariance(generator, rate, 0.4)
    recovered = _recover_ou_diffusion_rate(generator, finite_step, 0.4)

    np.testing.assert_allclose(recovered, rate, rtol=1e-8, atol=1e-10)


def test_raw_time_split_precedes_tde_embedding_and_transition_windows():
    calcium = np.vstack((np.arange(120, dtype=np.float64),
                         1000.0 + np.arange(120, dtype=np.float64)))
    stimulus = np.zeros(120, dtype=np.float64)
    trials = ((0, 30), (30, 60), (60, 90), (90, 120))
    split = split_raw_time(
        calcium, stimulus, trials, train_fraction=0.5, calibration_fraction=0.25,
        min_train_frames=10, min_calibration_frames=10, min_test_frames=10,
    )
    width = 6
    projector = np.zeros((width * calcium.shape[0], 1), dtype=np.float64)
    projector[0, 0] = 1.0
    split_segments = (
        ("train", split.train_calcium, split.train_stimulus, split.train_trials, 0, 30),
        ("calibration", split.calibration_calcium, split.calibration_stimulus,
         split.calibration_trials, 30, 60),
        ("test", split.test_calcium, split.test_stimulus, split.test_trials, 60, 120),
    )
    for _, raw, control, split_trials, raw_start, raw_end in split_segments:
        z = project_delay_windows(raw, ("a", "b"), ("a", "b"), projector,
                                  embed_width=width)
        assert z[0, 0] == raw[0, 0]
        batch = make_transition_batch(
            z, control, split_trials, dt_s=0.1, lag_frames=2,
            embed_width=width, history_count=1, control_knots=3,
            raw_frame_offset=raw_start,
        )
        envelope = transition_frame_envelope(batch, raw_start, raw_end)
        assert envelope["status"] == "contained"
        assert envelope["no_future_calcium_leakage"] is True
        assert envelope["control_path_within_segment"] is True
        assert batch.start_frame_indices.min() >= raw_start + width - 1


def test_target_exclusion_rank_and_requested_lag_gate():
    expected = ("toyoshima_salt__14", "toyoshima_salt__15")
    basis, projection, subjects = _gate_alternate_audit(_passing_gate_audit(), expected)
    assert projection["rank"] == 14
    assert len(projection["shared_channel_names"]) == 11
    assert set(subjects.values()).issubset(basis["excluded_subjects"])

    bad = _passing_gate_audit()
    bad["basis_runs"]["train_only_non_target"]["basis"]["excluded_subjects"].pop()
    with pytest.raises(ValueError, match="exclude both target animals"):
        _gate_alternate_audit(bad, expected)

    bad_rank = _passing_gate_audit()
    bad_rank["basis_runs"]["train_only_non_target"]["projection"]["rank"] = 13
    with pytest.raises(ValueError, match="full-rank 14D"):
        _gate_alternate_audit(bad_rank, expected)

    bad_lag = _passing_gate_audit()
    bad_lag["basis_runs"]["train_only_non_target"]["lags"]["2.0"]["target"][
        "requested_tau_error_fraction"] = 0.031
    with pytest.raises(ValueError, match="exceeds 3%"):
        _gate_alternate_audit(bad_lag, expected)


def _transition_batch(segment: dict[str, np.ndarray], lag_frames: int = 1,
                      history_count: int = 3):
    return batch_from_segment(segment, lag_frames=lag_frames,
                              history_count=history_count, control_knots=5)


def test_kda_models_have_reproducible_positive_definite_transitions():
    train = _synthetic_segment(12, 700)
    batch = _transition_batch(train)
    test = _transition_batch(_synthetic_segment(13, 240))
    model = SpectralTransitionModel("M1_ou_kda", seed=42, n_features=8, ridge=2.0).fit(batch)
    prediction = model.predict(test)
    assert prediction["mean"].shape == (test.size, 14)
    assert np.all(np.linalg.eigvalsh(prediction["covariance"]) > 0)

    factor = np.linalg.cholesky(prediction["diffusion_rate"][:1])
    kda = __import__("brain_moe_pinn.core.stochastic_kda", fromlist=[
        "SpectralStochasticKDA"]).SpectralStochasticKDA([0.7] * 14)
    transition = kda(
        torch.as_tensor(test.current[:1], dtype=torch.float64),
        torch.as_tensor(test.tau_s[:1], dtype=torch.float64),
        drift=torch.as_tensor(prediction["generator_drift"][:1], dtype=torch.float64),
        factor=torch.as_tensor(factor, dtype=torch.float64),
        sample=False,
    )
    np.testing.assert_allclose(transition["transition_mean"].numpy(),
                               prediction["mean"][:1], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(transition["transition_covariance"].numpy(),
                               prediction["covariance"][:1], rtol=1e-8, atol=1e-10)
    affine = SpectralTransitionModel(
        "M0_affine_gaussian", seed=42, n_features=8, ridge=2.0).fit(batch)
    affine_prediction = affine.predict(test)
    assert np.all(np.linalg.eigvalsh(affine_prediction["covariance"]) > 0)
    assert affine_prediction["mean"].shape == (test.size, 14)

    ou_control = SpectralTransitionModel(
        "OU_nondiagonal_A", seed=42, n_features=8, ridge=2.0).fit(batch)
    ou_prediction = ou_control.predict(test)
    assert np.max(np.linalg.eigvals(ou_control.params["A"]).real) < 0
    assert ou_control.fit_diagnostics["off_diagonal_frobenius_norm"] > 1e-6
    assert np.all(np.linalg.eigvalsh(ou_prediction["covariance"]) > 0)

    nonlinear_a = SpectralTransitionModel(
        "M2_nonlinear_kda", seed=542, n_features=8, ridge=2.0).fit(batch)
    nonlinear_b = SpectralTransitionModel(
        "M2_nonlinear_kda", seed=542, n_features=8, ridge=2.0).fit(batch)
    history_model = SpectralTransitionModel(
        "M3_history_kda", seed=542, n_features=8, ridge=2.0).fit(batch)
    for left, right in zip(nonlinear_a.checkpoint_arrays().values(),
                           nonlinear_b.checkpoint_arrays().values()):
        np.testing.assert_array_equal(left, right)
    nonlinear_prediction = nonlinear_a.predict(test)
    history_prediction = history_model.predict(test)
    assert np.all(np.isfinite(nonlinear_prediction["mean"]))
    assert np.all(np.linalg.eigvalsh(nonlinear_prediction["covariance"]) > 0)
    assert np.all(np.isfinite(history_prediction["mean"]))
    assert np.all(np.linalg.eigvalsh(history_prediction["covariance"]) > 0)
    draws_a = nonlinear_a.draw(test.current[:4], test.history[:4],
                               test.control_path[:4], test.tau_s[:4], 3,
                               np.random.default_rng(99))
    draws_b = nonlinear_a.draw(test.current[:4], test.history[:4],
                               test.control_path[:4], test.tau_s[:4], 3,
                               np.random.default_rng(99))
    np.testing.assert_array_equal(draws_a, draws_b)


@pytest.mark.parametrize(
    "kind", ["M1_ou_kda", "M2_nonlinear_kda", "OU_nondiagonal_A"])
def test_shared_generator_fit_is_horizon_independent_and_reloads(kind: str):
    train = _synthetic_segment(91, 800)
    batches = [
        batch_from_segment(
            train, lag_frames=lag, history_count=1, control_knots=5)
        for lag in (1, 3)
    ]
    model = SpectralTransitionModel(
        kind, seed=542, n_features=8, ridge=2.0,
        fit_mode="shared_generator").fit_shared_generator(batches)
    current = batches[0].current[:4]
    history = batches[0].history[:4]
    controls = batches[0].control_path[:4]
    short = model.predict_arrays(
        current, history, controls, np.full(4, 0.17))
    long = model.predict_arrays(
        current, history, controls, np.full(4, 0.83))

    np.testing.assert_allclose(short["generator_drift"], long["generator_drift"])
    np.testing.assert_allclose(short["diffusion_rate"], long["diffusion_rate"])
    assert not np.allclose(short["mean"], long["mean"])
    assert model.fit_diagnostics["fit_mode"] == "shared_generator"

    restored = SpectralTransitionModel.from_checkpoint(
        kind, seed=542, n_features=8, ridge=2.0,
        arrays=model.checkpoint_arrays(),
        diagnostics=model.fit_diagnostics,
        fit_mode="shared_generator")
    restored_prediction = restored.predict_arrays(
        current, history, controls, np.full(4, 0.17))
    np.testing.assert_allclose(
        restored_prediction["mean"], short["mean"], rtol=1e-12, atol=1e-12)

def test_evaluation_reports_keep_fidelity_scale_and_calibration_separate():
    train = _synthetic_segment(21, 600)
    calibration = _synthetic_segment(22, 300)
    test_segment = _synthetic_segment(23, 300)
    train_batch = _transition_batch(train)
    calibration_batch = _transition_batch(calibration)
    test_batch = _transition_batch(test_segment)
    model = SpectralTransitionModel("M1_ou_kda", seed=42, n_features=8, ridge=2.0).fit(
        train_batch)
    calibration_report = fit_calibration_scale(model, calibration_batch)
    assert calibration_report["calibration_transition_count"] == calibration_batch.size
    result = report_test_metrics(model, test_batch, subject_id="worm",
                                 seed=42, horizon_s=0.1, energy_draws=4,
                                 bootstrap_draws=100)
    assert set(result) >= {"data_fidelity", "interval_coverage", "calibration",
                           "trial_block_scores"}
    assert set(result["data_fidelity"]) == {
        "nll", "energy_score", "conditional_mean_error"}
    assert set(result["interval_coverage"]) == {"0.5", "0.8", "0.95"}
    assert result["no_composite_score"] is True
    assert "per_transition_scores" not in result
    assert result["uncertainty_unit"].startswith("whole animal and trial blocks")

    scale = scale_consistency_report(
        model, test_batch, 0.1, seed=51,
        initial_count=2, path_count=8, reference_steps=8, bootstrap_draws=20)
    assert set(scale["levels"]) == {"1", "2", "4", "8"}
    assert scale["reference"]["grid_steps"] == 8
    assert scale["reference"]["control_path"]
    assert "s_0" in scale["levels"]["1"]["observables"]
    assert "s_0*s_1" in scale["levels"]["1"]["observables"]
    assert "sin(s_0)" in scale["levels"]["1"]["observables"]
    assert "exp(-||s||^2/14)" in scale["levels"]["1"]["observables"]
    assert "empirical_log_error_vs_log_step_slope" in scale["refinement_trends"]["s_i"]


def test_free_run_start_history_and_rollout_stay_inside_each_trial():
    train = _synthetic_segment(26, 500)
    model = SpectralTransitionModel(
        "M0_affine_gaussian", seed=42, n_features=8, ridge=2.0).fit(
            _transition_batch(train, lag_frames=2))
    test_segment = _synthetic_segment(27, 240)
    test_segment["trial_intervals"] = np.asarray(
        [[0, 60], [60, 120], [120, 180], [180, 240]], dtype=np.int64)
    for trial, (start, end) in enumerate(test_segment["trial_intervals"]):
        test_segment["z"][start:end] += 20.0 * trial
    report = free_run_report(
        model, test_segment, lag_frames=2, horizon_s=0.2, history_count=3,
        control_knots=5, seed=271, path_count=4, rollout_steps=4)

    assert report["status"] == "scored"
    assert report["trial_block_count"] == 4
    assert report["history_updates_at_macro_lag"] is False
    for block in report["trial_block_values"]:
        trial = block["trial_id"]
        start = block["test_occurrence_start_index"]
        lo, hi = test_segment["trial_intervals"][trial]
        assert start - 3 * 2 >= lo
        assert start + report["rollout_steps"] * 2 < hi


def test_free_run_covariance_drift_reports_trialwise_u_v_identity():
    train = _synthetic_segment(40, 220)
    test_segment = _synthetic_segment(41, 240)
    test_segment["trial_intervals"] = np.asarray(
        [[0, 120], [120, 240]], dtype=np.int64)
    model = SpectralTransitionModel(
        "M0_affine_gaussian", seed=42, n_features=8, ridge=2.0).fit(
            _transition_batch(train, lag_frames=2, history_count=1))
    lag_frames = 2
    training_covariances = empirical_lag_covariances(
        train["z"], [(0, 220)], [0, 2, 4, 6])
    train_reference = {
        str(step): {
            "status": "scored",
            "pair_count": 220 - step * lag_frames,
            "covariance": training_covariances[step * lag_frames],
        }
        for step in range(4)
    }

    report = free_run_report(
        model, test_segment, lag_frames=lag_frames, horizon_s=0.2,
        history_count=1, control_knots=5, seed=412, path_count=4,
        rollout_steps=3, train_lag_covariances=train_reference)

    drift = report["covariance_drift"]
    assert drift["status"] == "scored"
    assert drift["within_trial_pairs_only"] is True
    assert drift["trial_condition_status"] == (
        "not_identifiable_from_interval_only_annotations")
    assert len(drift["trial_blocks"]) == 2
    for trial in drift["trial_blocks"]:
        trial_id = trial["trial_id"]
        lo, raw_hi = test_segment["trial_intervals"][trial_id]
        width = int(np.asarray(test_segment["embed_width_frames"]).item())
        hi = min(int(raw_hi) - width + 1, len(test_segment["z"]))
        for step, entry in trial["lag_covariances"].items():
            step = int(step)
            native_lag = step * lag_frames
            assert entry["status"] == "scored"
            assert entry["lag_frames"] == native_lag
            assert entry["pair_count_test"] == hi - int(lo) - native_lag
            assert entry["pair_count_train"] == 220 - native_lag
            test_covariance = empirical_lag_covariances(
                test_segment["z"], [(int(lo), hi)], [native_lag])[native_lag]
            np.testing.assert_allclose(
                entry["V"],
                train_reference[str(step)]["covariance"] - test_covariance,
                rtol=1e-12, atol=1e-12)
            assert np.asarray(entry["U"]).shape == (14, 14)
            assert np.asarray(entry["V"]).shape == (14, 14)
            assert entry["reconstruction_error"] < 1e-10


def test_long_tde_free_run_and_c5_use_right_edge_trial_blocks():
    raw_intervals = np.asarray(
        [[0, 121], [121, 243], [243, 364], [364, 485], [485, 600]],
        dtype=np.int64)
    train_segment = _synthetic_segment(62, 301)
    test_segment = _synthetic_segment(63, 301)
    for seed, segment in ((64, train_segment), (65, test_segment)):
        segment["embed_width_frames"] = np.asarray(300, dtype=np.int64)
        segment["stimulus"] = np.random.default_rng(seed).choice(
            [-1.0, 1.0], size=600)
        segment["trial_intervals"] = raw_intervals.copy()
        segment["raw_end_frame"] = np.asarray(600, dtype=np.int64)

    model = SpectralTransitionModel(
        "M0_affine_gaussian", seed=66, n_features=8, ridge=2.0).fit(
            _transition_batch(train_segment, lag_frames=20, history_count=1))
    occurrence_intervals = right_edge_trial_intervals(
        raw_intervals, embed_width=300, occurrence_count=len(train_segment["z"]))
    native_lags = [0, 20, 40, 60]
    train_covariances = empirical_lag_covariances(
        train_segment["z"], occurrence_intervals, native_lags)
    train_reference = {
        str(step): {
            "status": "scored",
            "pair_count": sum(
                max(hi - lo - step * 20, 0)
                for lo, hi in occurrence_intervals),
            "covariance": train_covariances[step * 20],
        }
        for step in range(4)
    }

    report = free_run_report(
        model, test_segment, lag_frames=20, horizon_s=2.0,
        history_count=1, control_knots=5, seed=67, path_count=4,
        rollout_steps=3, train_lag_covariances=train_reference)

    assert report["status"] == "scored"
    assert report["trial_block_count"] == 2
    assert [block["trial_id"] for block in report["trial_block_values"]] == [3, 4]
    assert report["rollout_steps"] == 3
    assert report["trial_interval_count"] == 5
    assert [block["trial_id"] for block in report["excluded_trial_blocks"]] == [0, 1, 2]
    assert report["excluded_trial_blocks"][2] == {
        "trial_id": 2,
        "status": "insufficient_for_common_rollout_length",
        "max_available_rollout_steps": 2,
    }
    assert "right-edge timestamp" in report["occurrence_interval_semantics"]
    drift = report["covariance_drift"]
    assert drift["status"] == "scored"
    assert len(drift["trial_blocks"]) == 2
    assert [trial["trial_id"] for trial in drift["trial_blocks"]] == [3, 4]
    for trial in drift["trial_blocks"]:
        for step, entry in trial["lag_covariances"].items():
            assert entry["status"] == "scored"
            assert entry["trial_condition"] is None
            assert entry["pair_count_test"] > 0
            assert entry["pair_count_train"] > 0
            assert entry["reconstruction_error"] < 1e-10


def test_fit_preflights_existing_checkpoint_before_writing_outputs(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    protocol = {
        "random_features": {"count": 8, "ridge": 2.0},
        "artifact_paths": {"c3_covariance_controls": "c3_controls.json"},
        "cohort": {"sample_ids": ["sample14"]},
        "seeds": [42],
        "horizons_s": [2.0],
        "benchmarks": {
            "finite_h": {"models": ["M0_affine_gaussian"]},
            "shared_generator": {"models": ["M1_ou_kda"]},
        },
    }
    monkeypatch.setattr(
        trainer, "_validate_prepared", lambda output_dir: (protocol, "protocol-hash"))
    checkpoint = (
        tmp_path / "models" / "sample14" / "42" / "2s" /
        "M0_affine_gaussian.npz")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"preserve")

    with pytest.raises(FileExistsError, match="G3 model or C3 artifacts"):
        trainer.fit_models(tmp_path, n_features=8, ridge=2.0)

    assert checkpoint.read_bytes() == b"preserve"
    assert not (tmp_path / "models" / "manifest.json").exists()
    assert not (tmp_path / "c3_controls.json").exists()


def test_prepare_preserves_unproven_existing_basis_output(tmp_path: Path):
    data_root = tmp_path / "raw"
    data_root.mkdir()
    (data_root / "manifest.csv").write_text("fixture", encoding="utf-8")
    profile = tmp_path / "profile.json"
    profile.write_text("{}", encoding="utf-8")
    audit_path = tmp_path / "gate.json"
    audit_path.write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    basis_path = output_dir / "basis_tderica_train_only.npz"
    basis_path.write_bytes(b"preserve")

    with pytest.raises(FileExistsError, match="prepared G3 artifacts"):
        trainer.prepare_only(data_root, profile, audit_path, output_dir)

    assert basis_path.read_bytes() == b"preserve"
    assert not (output_dir / "protocol.json").exists()


def test_evaluator_reads_only_frozen_test_arrays(tmp_path: Path):
    sample = "sample14"
    subject = "worm14"
    test_segment = _synthetic_segment(31, 240, dt_s=0.1)
    test_segment["trial_intervals"] = np.asarray([[0, 240]], dtype=np.int64)
    test_path = tmp_path / "data" / "test" / f"{sample}.npz"
    test_path.parent.mkdir(parents=True)
    np.savez_compressed(test_path, **test_segment)
    test_hash = sha256_file(test_path)

    train_segment = _synthetic_segment(32, 500, dt_s=0.1)
    calibration_segment = _synthetic_segment(33, 300, dt_s=0.1)
    train_batches = [
        _transition_batch(train_segment, lag_frames=lag, history_count=1)
        for lag in (2, 4)
    ]
    calibration_batches = [
        _transition_batch(calibration_segment, lag_frames=lag, history_count=1)
        for lag in (2, 4)
    ]
    finite_model = SpectralTransitionModel(
        "M1_ou_kda", seed=42, n_features=8, ridge=2.0).fit(train_batches[0])
    finite_calibration = fit_calibration_scale(finite_model, calibration_batches[0])
    finite_dir = tmp_path / "models" / sample / "42" / "0.2s"
    finite_dir.mkdir(parents=True)
    finite_checkpoint = finite_dir / "M1_ou_kda.npz"
    finite_metadata_path = finite_dir / "M1_ou_kda.json"
    np.savez_compressed(finite_checkpoint, **finite_model.checkpoint_arrays())

    shared_model = SpectralTransitionModel(
        "M1_ou_kda", seed=42, n_features=8, ridge=2.0,
        fit_mode="shared_generator").fit_shared_generator(train_batches)
    shared_calibration = fit_calibration_scale(shared_model, calibration_batches)
    shared_dir = tmp_path / "models" / "shared_generator" / sample / "42" / "all"
    shared_dir.mkdir(parents=True)
    shared_checkpoint = shared_dir / "M1_ou_kda.npz"
    shared_metadata_path = shared_dir / "M1_ou_kda.json"
    np.savez_compressed(shared_checkpoint, **shared_model.checkpoint_arrays())

    lag_covariances = empirical_lag_covariances(
        train_segment["z"], [(0, len(train_segment["z"]))],
        [2 * step for step in range(11)])
    provenance = {
        "schema": "toyoshima_projected_occurrence_data_provenance_v1",
        "subjects": {
            sample: {
                "c5_train_lag_covariances": {
                    "0.2": {
                        str(step): {
                            "status": "scored",
                            "pair_count": len(train_segment["z"]) - 2 * step,
                            "covariance": lag_covariances[2 * step],
                        }
                        for step in range(11)
                    }
                }
            }
        },
    }
    provenance_path = tmp_path / "data_provenance.json"
    write_json(provenance_path, provenance)
    provenance_hash = sha256_file(provenance_path)

    protocol = {
        "schema": "toyoshima_spectral_kda_protocol_v1",
        "status": "prepared_only_dynamics_not_fitted",
        "gate_status": "passed",
        "cohort": {"sample_ids": [sample], "subject_ids": [subject]},
        "data": {
            "provenance_file": "data_provenance.json",
            "provenance_sha256": provenance_hash,
            "test_files": {sample: "data/test/sample14.npz"},
            "train_files": {sample: "not-read/train.npz"},
            "calibration_files": {sample: "not-read/calibration.npz"},
            "sha256": {"test": {sample: test_hash}},
        },
        "native_lags": {sample: {"0.2": {
            "native_lag_frames": 2, "actual_horizon_s": 0.2,
        }}},
        "seeds": [42],
        "horizons_s": [0.2],
        "models": ["M1_ou_kda"],
        "benchmarks": {
            "finite_h": {"models": ["M1_ou_kda"]},
            "shared_generator": {
                "models": ["M1_ou_kda"],
                "training_horizons_s": [0.2, 0.4],
            },
        },
        "split": {"history_count": 1, "control_knots": 5},
        "evaluation": {
            "eval_must_not_load_train_calibration_or_raw_sources": True,
            "scale_levels": [1, 2, 4, 8, 16, 32],
            "scale_reference_grid_steps": 32,
            "scale_initial_contexts": 2,
            "scale_path_count": 4,
            "scale_bootstrap_draws": 10,
            "scale_test_c": 14,
            "energy_score_draws": 4,
        },
    }
    protocol = freeze_protocol(protocol)
    protocol_sha = protocol["protocol_sha256"]
    write_json(tmp_path / "protocol.json", protocol)

    finite_metadata = {
        "schema": "toyoshima_spectral_kda_checkpoint_v1",
        "benchmark": "finite_h",
        "fit_mode": "finite_h",
        "model": "M1_ou_kda",
        "sample_id": sample,
        "subject_id": subject,
        "seed": 42,
        "requested_horizon_s": 0.2,
        "fit_horizons_s": [0.2],
        "actual_horizon_s": 0.2,
        "native_lag_frames": 2,
        "dimension": 14,
        "random_feature_count": 8,
        "ridge": 2.0,
        "protocol_sha256": protocol_sha,
        "calibration": finite_calibration,
        "fit_diagnostics": finite_model.fit_diagnostics,
        "checkpoint_sha256": sha256_file(finite_checkpoint),
    }
    write_json(finite_metadata_path, finite_metadata)
    shared_metadata = {
        "schema": "toyoshima_spectral_kda_checkpoint_v1",
        "benchmark": "shared_generator",
        "fit_mode": "shared_generator",
        "model": "M1_ou_kda",
        "sample_id": sample,
        "subject_id": subject,
        "seed": 42,
        "requested_horizon_s": None,
        "fit_horizons_s": [0.2, 0.4],
        "dimension": 14,
        "random_feature_count": 8,
        "ridge": 2.0,
        "protocol_sha256": protocol_sha,
        "calibration": shared_calibration,
        "fit_diagnostics": shared_model.fit_diagnostics,
        "checkpoint_sha256": sha256_file(shared_checkpoint),
    }
    write_json(shared_metadata_path, shared_metadata)
    entries = [
        {
            "benchmark": "finite_h",
            "fit_mode": "finite_h",
            "model": "M1_ou_kda",
            "sample_id": sample,
            "subject_id": subject,
            "seed": 42,
            "requested_horizon_s": 0.2,
            "checkpoint": finite_checkpoint.relative_to(tmp_path).as_posix(),
            "checkpoint_sha256": sha256_file(finite_checkpoint),
            "metadata": finite_metadata_path.relative_to(tmp_path).as_posix(),
            "metadata_sha256": sha256_file(finite_metadata_path),
        },
        {
            "benchmark": "shared_generator",
            "fit_mode": "shared_generator",
            "model": "M1_ou_kda",
            "sample_id": sample,
            "subject_id": subject,
            "seed": 42,
            "requested_horizon_s": None,
            "fit_horizons_s": [0.2, 0.4],
            "checkpoint": shared_checkpoint.relative_to(tmp_path).as_posix(),
            "checkpoint_sha256": sha256_file(shared_checkpoint),
            "metadata": shared_metadata_path.relative_to(tmp_path).as_posix(),
            "metadata_sha256": sha256_file(shared_metadata_path),
        },
    ]
    write_json(tmp_path / "models" / "manifest.json", {
        "protocol_sha256": protocol_sha,
        "checkpoint_count": len(entries),
        "models": entries,
        "training_uses_test_data": False,
    })

    result = evaluate(tmp_path / "protocol.json", bootstrap_draws=100)
    assert result["checkpoint_count_evaluated"] == 2
    assert result["loaded_train_or_calibration_arrays"] is False
    metrics_path = tmp_path / "per_subject_metrics.json"
    metrics_hash = sha256_file(metrics_path)
    with pytest.raises(FileExistsError, match="G3 evaluation reports"):
        evaluate(tmp_path / "protocol.json", bootstrap_draws=100)
    assert sha256_file(metrics_path) == metrics_hash
    per_subject = json.loads((tmp_path / "per_subject_metrics.json").read_text())
    record = per_subject["subjects"][sample]["results"]["42"]["0.2"]["M1_ou_kda"]
    shared_record = per_subject["subjects"][sample]["shared_generator_results"][
        "42"]["0.2"]["M1_ou_kda"]
    assert set(record["data_fidelity"]) == {
        "nll", "energy_score", "conditional_mean_error"}
    assert record["scale_consistency"]["status"] == "computed"
    assert record["free_run"]["status"] == "scored"
    assert record["free_run"]["covariance_drift"]["status"] == "scored"
    assert shared_record["free_run"]["covariance_drift"]["status"] == "scored"
    aggregate = json.loads((tmp_path / "aggregate_report.json").read_text())
    assert aggregate["benchmark"] == "both"
    assert aggregate["no_composite_score"] is True
    assert set(aggregate["results"]["0.2"]["M1_ou_kda"]) >= {
        "data_fidelity", "interval_coverage", "scale_consistency", "free_run", "calibration"}
    assert set(aggregate["shared_generator"]["0.2"]["M1_ou_kda"]) >= {
        "data_fidelity", "scale_consistency", "free_run"}
    assert not (tmp_path / "not-read" / "train.npz").exists()
    assert not (tmp_path / "not-read" / "calibration.npz").exists()

def test_l1_controls_simulate_test_controls_without_loading_test_occurrences(
    tmp_path: Path,
):
    sample = "sample14"
    split_frames = {"train": 420, "calibration": 300, "test": 240}
    paths = {}
    hashes = {}
    contexts = {}
    for split_index, (split, frames) in enumerate(split_frames.items()):
        segment = _synthetic_segment(610 + split_index, frames)
        context = {
            "stimulus": segment["stimulus"],
            "trial_intervals": np.asarray([[0, frames]], dtype=np.int64),
            "dt_s": np.asarray(0.1, dtype=np.float64),
            "embed_width_frames": np.asarray(1, dtype=np.int64),
            "raw_start_frame": np.asarray(0, dtype=np.int64),
            "raw_end_frame": np.asarray(frames, dtype=np.int64),
        }
        contexts[split] = context
        path = tmp_path / "data" / split / f"{sample}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = dict(context)
        if split == "test":
            arrays["z"] = np.asarray([{"observed_outcome": True}] * frames, dtype=object)
        np.savez_compressed(path, **arrays)
        paths[split] = path.relative_to(tmp_path).as_posix()
        hashes[split] = sha256_file(path)

    train_z = _synthetic_segment(610, split_frames["train"])["z"]
    spec = fit_gaussian_var1(train_z.T, contexts["train"]["stimulus"])
    basis_path = tmp_path / "basis.npz"
    channel_names = np.asarray([f"neuron_{index}" for index in range(14)], dtype="U")
    np.savez_compressed(
        basis_path, projection=np.eye(14), shared_channel_names=channel_names)
    protocol = {
        "protocol_sha256": "synthetic-l1-protocol",
        "cohort": {"sample_ids": [sample], "subject_ids": ["worm14"]},
        "projection": {
            "basis_file": "basis.npz",
            "embed_width_frames": 1,
        },
        "data": {
            "train_files": {sample: paths["train"]},
            "calibration_files": {sample: paths["calibration"]},
            "test_files": {sample: paths["test"]},
            "sha256": {
                split: {sample: digest} for split, digest in hashes.items()
            },
        },
        "native_lags": {
            sample: {
                "0.1": {"native_lag_frames": 1},
                "0.2": {"native_lag_frames": 2},
            }
        },
        "horizons_s": [0.1, 0.2],
        "seeds": [42, 542],
        "split": {"history_count": 1, "control_knots": 5},
        "benchmarks": {
            "finite_h": {"models": ["M0_affine_gaussian"]},
            "shared_generator": {"models": ["M1_ou_kda"]},
        },
        "evaluation": {
            "C3_covariance_controls": {
                "L1": {"replicates": 2, "independent_seed_base": 9100}
            }
        },
    }
    data_provenance = {
        "c3_gaussian_nulls": {sample: {"spec": spec}}
    }

    report = _run_l1_covariance_controls(
        tmp_path, protocol, data_provenance, n_features=4, ridge=1.0)

    sample_report = report["L1"]["subjects"][sample]
    assert report["L1"]["test_outcome_arrays_loaded"] is False
    assert sample_report["matched"]["observed_test_occurrences_loaded"] is False
    finite = sample_report["model_results"]["finite_h"]["0.1"]["M0_affine_gaussian"]
    shared = sample_report["model_results"]["shared_generator"]["0.2"]["M1_ou_kda"]
    assert finite["replicate_count"] == 2
    assert shared["replicate_count"] == 2
    assert len(finite["covariance_error_frobenius_percentile_interval_95"]) == 2
