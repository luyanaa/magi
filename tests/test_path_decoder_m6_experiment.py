import json

import pytest

from tools.path_decoder_m6_experiment import (
    ARM_MATRIX,
    ARM_ORDER,
    EXPECTED_VALIDATION_CONTRACT,
    SIGREG_PHASE_OVERRIDES,
    _build_arm_inputs,
    _evaluation_reusable,
    _gate_report,
    _resumable_checkpoint,
    _validate_inputs,
    _validate_validation_contract,
)


def test_arm_profiles_encode_the_full_endpoint_path_by_batch_factorial(tmp_path):
    base_config = {
        "features": {"transition_mode": "sde", "stochastic_samples": 8},
    }
    base_profile = {
        "root": str(tmp_path),
        "seq_seconds": 15.0,
        "batch_size": 1,
        "future_steps": 8,
        "rollout_steps": 8,
        "return_next_step_targets": True,
        "control_reduction": "resample",
        "forecast_crps": 0.25,
        "forecast_path_energy": 1.0,
        "forecast_path_autocorr": 0.05,
        "forecast_overdispersion": 0.1,
    }

    observed = {}
    for arm in ARM_ORDER:
        arm_dir = tmp_path / "arms" / arm
        config_path, profile_path, _ = _build_arm_inputs(
            arm=arm,
            base_config=base_config,
            base_profile=base_profile,
            profile_source=tmp_path / "profile.json",
            arm_dir=arm_dir,
            seed=42,
        )
        config = json.loads(config_path.read_text())
        profile = json.loads(profile_path.read_text())
        observed[arm] = (
            config["features"]["observation_decoder_mode"],
            profile["batch_size"],
            profile["latent_substeps_per_window"],
            profile["loader_seed"],
            profile.get("sigreg_phase_overrides", {}),
        )

    assert ARM_MATRIX == {
        "path_b1": {"decoder_mode": "causal_path", "B_eff": 1},
        "endpoint_b1": {"decoder_mode": "endpoint", "B_eff": 1},
        "endpoint_b4": {"decoder_mode": "endpoint", "B_eff": 4},
        "path_b4": {"decoder_mode": "causal_path", "B_eff": 4},
    }
    assert observed == {
        "path_b1": ("causal_path", 1, 6, 42, {}),
        "endpoint_b1": ("endpoint", 1, 6, 42, {}),
        "endpoint_b4": (
            "endpoint", 4, 6, 42, SIGREG_PHASE_OVERRIDES),
        "path_b4": (
            "causal_path", 4, 6, 42, SIGREG_PHASE_OVERRIDES),
    }

    with pytest.raises(ValueError, match="requires seed 0"):
        _validate_inputs(base_config, {**base_profile, "seed": 7})


def test_profile_sigreg_overrides_match_singleton_effective_weight():
    from brain_moe_pinn.training.training_phases import LossWeights
    from train import apply_data_profile_loss_overrides

    p1_name = "Stage 1 P1: Encoder Alignment & MoE Priming"
    p2_name = "Stage 1 P2: Dissipation Constraint"
    phases = [
        {"name": p1_name, "loss_weights": LossWeights(sigreg=0.05)},
        {"name": p2_name, "loss_weights": LossWeights(sigreg=0.05)},
        {
            "name": "Stage 1 P3: Forecast Calibration",
            "loss_weights": LossWeights(
                forecast=1.0, sigreg=0.02, forecast_crps=0.25),
        },
    ]
    profile = {
        "forecast_objective": "path_calibrated",
        "forecast_crps": 0.25,
        "forecast_path_energy": 1.0,
        "forecast_path_autocorr": 0.05,
        "forecast_overdispersion": 0.1,
        "sigreg_phase_overrides": SIGREG_PHASE_OVERRIDES,
    }

    resolved = apply_data_profile_loss_overrides(phases, profile)

    assert [phase["loss_weights"].sigreg for phase in resolved] == [0, 0, 0]
    assert resolved[0]["loss_weights"].forecast == 0
    assert resolved[2]["loss_weights"].forecast_crps == 0.25


def test_profile_sigreg_overrides_reject_unknown_phase_names():
    from brain_moe_pinn.training.training_phases import LossWeights
    from train import apply_data_profile_loss_overrides

    with pytest.raises(ValueError, match="unknown phases"):
        apply_data_profile_loss_overrides(
            [{"name": "P1", "loss_weights": LossWeights()}],
            {"sigreg_phase_overrides": {"P2": 0.0}},
        )


def test_validation_window_contract_rejects_changed_or_skipped_rows():
    _validate_validation_contract(EXPECTED_VALIDATION_CONTRACT)

    changed = dict(EXPECTED_VALIDATION_CONTRACT)
    changed["window_sha256"] = list(changed["window_sha256"])
    changed["window_sha256"][0] = "changed-window"
    with pytest.raises(RuntimeError, match="validation windows"):
        _validate_validation_contract(changed)

    skipped = dict(EXPECTED_VALIDATION_CONTRACT)
    skipped["skipped_sample_ids"] = ["toyoshima_salt__10"]
    with pytest.raises(RuntimeError, match="validation windows"):
        _validate_validation_contract(skipped)


def test_gate_report_reads_p_f_and_p_d_from_latent_stochasticity():
    groups = {
        "state_dynamics": {"D_kernel_tderica": 1.6},
        "path": {"autocorrelation_mse": 0.039, "energy_score": 0.7},
        "distribution": {"pooled_sample_wasserstein1": 0.55},
        "latent_stochasticity": {
            "P_f_drift_power": 1.3,
            "P_D_trace_q": 3.0,
        },
    }

    gates = _gate_report(groups)

    assert gates["D_kernel_lt_1_745"]
    assert gates["D_kernel_at_least_5pct_below_historical"]
    assert gates["path_acf_lt_0_0489"]
    assert gates["path_energy_score_not_above_historical_m6"]
    assert gates["pooled_w1_not_above_historical_m6"]
    assert gates["P_f_and_P_D_reported"]

    boundary_groups = {
        "state_dynamics": {"D_kernel_tderica": 1.745},
        "path": {"autocorrelation_mse": 0.0489, "energy_score": 0.8},
        "distribution": {"pooled_sample_wasserstein1": 0.6},
        "latent_stochasticity": {
            "P_f_drift_power": None,
            "P_D_trace_q": None,
        },
    }
    boundary_gates = _gate_report(boundary_groups)
    assert not boundary_gates["D_kernel_lt_1_745"]
    assert not boundary_gates["path_acf_lt_0_0489"]
    assert not boundary_gates["path_energy_score_not_above_historical_m6"]
    assert not boundary_gates["pooled_w1_not_above_historical_m6"]
    assert not boundary_gates["P_f_and_P_D_reported"]


def test_resume_reuses_evaluation_only_for_complete_training():
    assert _evaluation_reusable("complete", True, True)
    assert not _evaluation_reusable("complete", False, True)
    assert not _evaluation_reusable("training", True, True)
    assert not _evaluation_reusable("complete", True, False)


def test_resume_checkpoint_requires_a_saved_m6_phase_boundary(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint = checkpoint_dir / "checkpoint_Stage 1 P2_step3000.pt"
    checkpoint.write_bytes(b"checkpoint")
    counters = {
        "optimizer_steps": 6000,
        "resume_checkpoint": {
            "file": checkpoint.name,
            "phase": "Stage 1 P2: Decoder Warmup",
            "step": 3000,
        },
    }

    assert _resumable_checkpoint(counters, checkpoint_dir) == checkpoint
    assert _resumable_checkpoint(
        {**counters, "optimizer_steps": 5000}, checkpoint_dir) is None
    assert _resumable_checkpoint({
        **counters,
        "resume_checkpoint": {
            **counters["resume_checkpoint"],
            "file": "../checkpoint_Stage 1 P2_step3000.pt",
        },
    }, checkpoint_dir) is None
    assert _resumable_checkpoint({
        **counters,
        "resume_checkpoint": {
            **counters["resume_checkpoint"],
            "phase": "preemption",
        },
    }, checkpoint_dir) is None


def test_resume_checkpoint_requires_matching_deepspeed_optimizer_state(tmp_path):
    from tools.temporal_refinement_m_sweep import _directory_sha256

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint = checkpoint_dir / "checkpoint_Stage 1 P2_step3000.pt"
    checkpoint.write_bytes(b"model and RNG")
    deepspeed_dir = checkpoint_dir / f"{checkpoint.stem}_ds"
    optimizer_state = deepspeed_dir / "global_step3000" / "optimizer.pt"
    optimizer_state.parent.mkdir(parents=True)
    optimizer_state.write_bytes(b"optimizer")
    deepspeed_hash = _directory_sha256(deepspeed_dir)
    counters = {
        "deepspeed_enabled": True,
        "optimizer_steps": 6000,
        "resume_checkpoint": {
            "file": checkpoint.name,
            "phase": "Stage 1 P2: Decoder Warmup",
            "step": 3000,
            "deepspeed_checkpoint": deepspeed_dir.name,
            "deepspeed_checkpoint_sha256": deepspeed_hash,
        },
    }

    assert _resumable_checkpoint(counters, checkpoint_dir) == checkpoint
    optimizer_state.write_bytes(b"changed optimizer")
    assert _resumable_checkpoint(counters, checkpoint_dir) is None
