import numpy as np
import pytest

torch = pytest.importorskip("torch")

from brain_moe_pinn import BrainMoEPINN, BrainMoEPINNConfig
from brain_moe_pinn.config import ExperimentConfig
from brain_moe_pinn.diagnostics.free_run_metrics import (
    spectral_kda_transition_diagnostics,
)


def _small_model(spectral_transition_mode="stochastic_kda", seed=0):
    torch.manual_seed(seed)
    return BrainMoEPINN(
        latent_dim=8,
        use_neurostorm=False,
        use_kda_decoder=False,
        use_active_inference=False,
        use_species_conditioning=False,
        use_moe=False,
        generic_observation_only=True,
        perturbation_dim=1,
        transition_mode="sde",
        diffusion_rank=2,
        diffusion_floor=1e-3,
        diffusion_scale=2e-2,
        spectral_transition_mode=spectral_transition_mode,
        spectral_dim=4,
        spectral_decay=0.7,
    ).eval()


def _signals(batch_size=2):
    generator = torch.Generator().manual_seed(41)
    signal = torch.randn(1, 4, 12, generator=generator)
    return {"calcium": signal.expand(batch_size, -1, -1).clone()}


def test_feature_config_reaches_canonical_and_adapter_models():
    config = ExperimentConfig.from_species("c_elegans")
    config.latent_dim = 8
    config.features.transition_mode = "sde"
    config.features.spectral_transition_mode = "stochastic_kda"
    config.features.spectral_dim = 4
    config.features.spectral_decay = 0.7
    config.features.poisson_rank = 4
    config.features.use_generic_observation_adapter = True
    config.features.use_kda_decoder = False
    config.features.use_active_inference = False
    config.features.use_moe = False
    config.features.use_species_conditioning = False
    config.validate()

    kwargs = config.model_kwargs()
    assert kwargs["spectral_transition_mode"] == "stochastic_kda"
    assert kwargs["spectral_dim"] == 4
    assert kwargs["spectral_decay"] == pytest.approx(0.7)
    model = BrainMoEPINN(use_neurostorm=False, **kwargs).eval()
    assert model.spectral_transition_mode == "stochastic_kda"
    assert model.spectral_bridge.raw_basis.shape == (8, 4)
    basis = model.spectral_bridge.orthonormal_basis()
    identity = torch.eye(4, dtype=basis.dtype)
    assert torch.allclose(basis @ basis.T, identity, atol=1e-6)

    adapter = BrainMoEPINNConfig.from_experiment(config)
    adapter.use_neurostorm = False
    assert adapter.spectral_transition_mode == "stochastic_kda"
    assert adapter.spectral_dim == 4
    assert adapter.to_model().spectral_transition_mode == "stochastic_kda"


def test_spectral_mode_rejects_invalid_transition_and_dimension():
    config = ExperimentConfig.from_species("c_elegans")
    config.features.spectral_transition_mode = "stochastic_kda"
    with pytest.raises(ValueError, match="transition_mode='sde'"):
        config.validate()

    config.features.transition_mode = "sde"
    config.features.spectral_dim = 65
    with pytest.raises(ValueError, match="spectral_dim"):
        config.validate()

    with pytest.raises(ValueError, match="spectral_transition_mode"):
        _small_model(spectral_transition_mode="unknown")


def test_spectral_transition_changes_generated_and_decoded_paths():
    legacy = _small_model(spectral_transition_mode="off", seed=73)
    spectral = _small_model(spectral_transition_mode="stochastic_kda", seed=73)
    legacy_state = legacy.state_dict()
    spectral_state = spectral.state_dict()
    for key, value in legacy_state.items():
        assert torch.equal(value, spectral_state[key]), key
    assert not any("spectral_" in key for key in legacy_state)

    signals = _signals()
    shared = dict(
        forecast_steps=3,
        latent_substeps_per_window=3,
        dt=torch.tensor([0.3, 0.6]),
        return_sequences=True,
        reconstruct=True,
    )
    legacy_output = legacy.forward_modalities(signals, **shared)
    spectral_output = spectral.forward_modalities(signals, **shared)

    assert legacy_output["transition_factor_sequence"].shape == (2, 9, 8, 2)
    assert "spectral_transition_covariance_sequence" not in legacy_output
    assert spectral_output["spectral_transition_state_sequence"].shape == (
        2, 9, 4)
    assert spectral_output["spectral_transition_covariance_sequence"].shape == (
        2, 9, 4, 4)
    assert "transition_factor_sequence" not in spectral_output
    assert not torch.allclose(
        legacy_output["z_next_substep_sequence"],
        spectral_output["z_next_substep_sequence"],
    )
    assert not torch.allclose(
        legacy_output["calcium_recon_sequence"],
        spectral_output["calcium_recon_sequence"],
    )

    first_step_trace = torch.diagonal(
        spectral_output["spectral_transition_covariance_sequence"][:, 0],
        dim1=-2,
        dim2=-1,
    ).sum(dim=-1)
    assert first_step_trace[1] > first_step_trace[0]


def test_sampled_paths_replay_seed_and_use_independent_ensemble_draws():
    model = _small_model(seed=88)
    signals = _signals()
    kwargs = dict(
        forecast_steps=3,
        latent_substeps_per_window=3,
        dt=torch.tensor([0.3, 0.6]),
        return_sequences=True,
        reconstruct=True,
        sample_transition=True,
        num_samples=4,
    )
    torch.manual_seed(990)
    first = model.forward_modalities(signals, **kwargs)
    torch.manual_seed(990)
    replay = model.forward_modalities(signals, **kwargs)
    torch.manual_seed(991)
    changed_seed = model.forward_modalities(signals, **kwargs)

    assert torch.equal(
        first["z_next_substep_sequence_samples"],
        replay["z_next_substep_sequence_samples"],
    )
    assert not torch.equal(
        first["z_next_substep_sequence_samples"],
        changed_seed["z_next_substep_sequence_samples"],
    )
    assert first["z_next_substep_sequence_samples"].shape == (4, 2, 9, 8)
    assert first["spectral_transition_covariance_sequence_samples"].shape == (
        4, 2, 9, 4, 4)
    assert first["calcium_recon_samples"].shape == (4, 2, 3, 4, 12)
    assert first["z_next_substep_sequence_samples"].std(dim=0).mean() > 0
    assert not torch.equal(
        first["z_next_substep_sequence_samples"][0],
        first["z_next_substep_sequence_samples"][1],
    )

    diagnostics = spectral_kda_transition_diagnostics(
        first["z_global"].detach().cpu().numpy(),
        first["z_next_substep_sequence_samples"].detach().cpu().numpy(),
        first["transition_mean_sequence_samples"].detach().cpu().numpy(),
        first["spectral_transition_state_sequence_samples"]
        .detach().cpu().numpy(),
        first["spectral_transition_mean_sequence_samples"]
        .detach().cpu().numpy(),
        first["spectral_transition_covariance_sequence_samples"]
        .detach().cpu().numpy(),
        dt=np.array([0.1, 0.2]),
    )
    assert np.isfinite(
        diagnostics["spectral_kda_whitened_innovation_rms"])


def test_kda_diagnostic_whitens_with_integrated_covariance_not_dt():
    initial = np.zeros((2, 1))
    latent = np.zeros((1, 2, 1, 1))
    spectral_state = np.array([[[[0.4]], [[0.8]]]])
    spectral_mean = np.zeros_like(spectral_state)
    covariance = np.zeros((1, 2, 1, 1, 1))
    covariance[0, 0, 0, 0, 0] = 0.04
    covariance[0, 1, 0, 0, 0] = 0.16

    diagnostics = spectral_kda_transition_diagnostics(
        initial, latent, latent, spectral_state, spectral_mean, covariance,
        dt=np.array([0.1, 0.4]),
    )

    assert diagnostics["spectral_kda_whitened_innovation_rms"] == pytest.approx(
        2.0)


def test_kda_draw_covariance_is_integrated_once():
    model = _small_model(seed=109)
    sample_count = 4096
    state = torch.full((sample_count, 8), 0.25)
    drift = torch.zeros_like(state)
    torch.manual_seed(2026)
    advance = model._advance_latent(
        state, drift, 0.6, sample_transition=True)

    innovations = advance["spectral_state"] - advance["spectral_mean"]
    centered = innovations - innovations.mean(dim=0, keepdim=True)
    empirical_covariance = centered.transpose(0, 1) @ centered
    empirical_covariance = empirical_covariance / (sample_count - 1)
    expected_covariance = advance["spectral_covariance"][0]
    relative_error = (
        torch.linalg.norm(empirical_covariance - expected_covariance)
        / torch.linalg.norm(expected_covariance))
    assert relative_error < 0.08


def test_ill_conditioned_projected_covariance_uses_psd_safe_factor_path():
    model = _small_model(seed=111)
    head = model.transition_diffusion
    head.scale = 1.0
    head.floor = 1e-4
    with torch.no_grad():
        head.rank_scale[-1].weight.zero_()
        head.rank_scale[-1].bias.fill_(10_000.0)
        head.diag_std_raw.fill_(-100.0)

    state = torch.randn(4, 8)
    result = model._advance_latent(
        state, torch.zeros_like(state), 0.5, sample_transition=True)

    assert torch.isfinite(result["z_next"]).all()
    assert torch.isfinite(result["spectral_covariance"]).all()
    assert result["spectral_covariance"].shape == (4, 4, 4)


def test_spectral_transition_is_safe_inside_autocast():
    model = _small_model(seed=110)
    state = torch.randn(4, 8)
    drift = torch.randn_like(state) * 0.1
    dt = torch.tensor([0.1, 0.2, 0.3, 0.4])
    reference = model._advance_latent(state, drift, dt)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        autocast = model._advance_latent(state, drift, dt)

    assert torch.allclose(
        autocast["transition_mean"], reference["transition_mean"])
    assert autocast["spectral_covariance"].dtype == torch.float32
    assert torch.isfinite(autocast["spectral_covariance"]).all()


def test_kda_bridge_receives_finite_task_gradient_and_off_checkpoint_loads():
    model = _small_model(seed=123)
    output = model.forward_modalities(
        _signals(), forecast_steps=2, latent_substeps_per_window=2,
        return_sequences=True, reconstruct=True)
    output["calcium_recon_sequence"].square().mean().backward()
    gradient = model.spectral_bridge.raw_basis.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.norm() > 0

    legacy = _small_model(spectral_transition_mode="off", seed=124)
    reloaded = _small_model(spectral_transition_mode="off", seed=125)
    reloaded.load_state_dict(legacy.state_dict(), strict=True)
    assert not any("spectral_" in key for key in reloaded.state_dict())


def test_window_controls_align_with_spectral_kda_substeps():
    model = _small_model(seed=141)
    control_map = model.velocity_brain.perturbation_map
    with torch.no_grad():
        control_map[0].weight.zero_()
        control_map[0].weight[0, 0] = 1.0
        control_map[-1].weight.zero_()
        control_map[-1].bias.zero_()
        control_map[-1].weight[0, 0] = 1.0

    signals = _signals(batch_size=1)
    controls = torch.zeros(1, 3, 1)
    changed_controls = controls.clone()
    changed_controls[:, 1, 0] = 1.0
    shared = dict(
        forecast_steps=3,
        latent_substeps_per_window=3,
        dt=0.9,
        return_sequences=True,
        reconstruct=False,
    )
    baseline = model.forward_modalities(
        signals, perturbation=controls, **shared)
    changed = model.forward_modalities(
        signals, perturbation=changed_controls, **shared)

    assert torch.equal(
        baseline["z_next_substep_sequence"][:, :3],
        changed["z_next_substep_sequence"][:, :3],
    )
    assert not torch.allclose(
        baseline["z_next_substep_sequence"][:, 3:6],
        changed["z_next_substep_sequence"][:, 3:6],
    )
