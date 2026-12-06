import pytest

torch = pytest.importorskip("torch")

from brain_moe_pinn import BrainMoEPINN
from brain_moe_pinn.core.stochastic_transition import LowRankDiffusionHead
from brain_moe_pinn.physics.stochastic_process import sample_low_rank_transition
from brain_moe_pinn.training.losses import (
    EmpiricalCRPSLoss,
    ProjectedPathEnergyScore,
    SampledHorizonOverdispersionLoss,
    SampledPathAutocorrelationLoss,
    TotalLoss,
)
from brain_moe_pinn.training.training_loop import BrainMoETrainer
from brain_moe_pinn.training.training_phases import LossWeights


def _small_model(**kwargs):
    torch.manual_seed(0)
    options = dict(
        eeg_channels=2,
        fmri_regions=3,
        latent_dim=8,
        use_neurostorm=False,
        use_kda_decoder=False,
        use_active_inference=False,
        use_species_conditioning=True,
        species="c_elegans",
        species_vocab=["c_elegans", "human"],
        perturbation_dim=2,
        moe_num_shared=1,
        moe_num_routed=1,
        moe_top_k=1,
        generic_observation_only=True,
    )
    options.update(kwargs)
    return BrainMoEPINN(**options).eval()


def test_low_rank_transition_uses_sqrt_dt_and_per_sample_clock():
    mean = torch.zeros(2, 3)
    factor = torch.zeros(2, 3, 1)
    diagonal_std = torch.ones(2, 3)
    diagonal_noise = torch.ones_like(mean)
    factor_noise = torch.zeros(2, 1)

    unit = sample_low_rank_transition(
        mean, factor, diagonal_std, 1.0,
        factor_noise=factor_noise, diagonal_noise=diagonal_noise)
    four = sample_low_rank_transition(
        mean, factor, diagonal_std, 4.0,
        factor_noise=factor_noise, diagonal_noise=diagonal_noise)
    mixed = sample_low_rank_transition(
        mean, factor, diagonal_std, torch.tensor([1.0, 4.0]),
        factor_noise=factor_noise, diagonal_noise=diagonal_noise)

    assert torch.equal(four, 2.0 * unit)
    assert torch.equal(mixed[0], unit[0])
    assert torch.equal(mixed[1], four[1])


def test_low_rank_diffusion_head_is_control_conditioned_and_differentiable():
    head = LowRankDiffusionHead(
        latent_dim=8, rank=3, control_dim=2, floor=1e-4, scale=1e-2)
    state = torch.randn(4, 8)
    zero_control = torch.zeros(4, 2)

    factor, diagonal_std = head(state, zero_control)
    no_control_factor, no_control_diag = head(state, None)
    assert factor.shape == (4, 8, 3)
    assert diagonal_std.shape == (4, 8)
    assert torch.equal(factor, no_control_factor)
    assert torch.equal(diagonal_std, no_control_diag)
    assert torch.all(diagonal_std > head.floor)

    sample = sample_low_rank_transition(
        state, factor, diagonal_std, 0.5)
    sample.square().mean().backward()
    assert head.factor_basis.grad is not None
    assert torch.isfinite(head.factor_basis.grad).all()
    assert head.rank_scale[-1].weight.grad is not None
    assert torch.isfinite(head.rank_scale[-1].weight.grad).all()
    assert head.diag_std_raw.grad is not None
    assert torch.isfinite(head.diag_std_raw.grad).all()


def test_default_ode_is_seed_independent_and_emits_legacy_shapes():
    model = _small_model()
    signals = {"calcium": torch.randn(2, 12, 64)}

    torch.manual_seed(1)
    first = model.forward_modalities(
        signals, forecast_steps=3, return_sequences=True, reconstruct=True)
    torch.manual_seed(99)
    second = model.forward_modalities(
        signals, forecast_steps=3, return_sequences=True, reconstruct=True)

    assert model.transition_mode == "ode"
    assert model.transition_diffusion is None
    assert not any(
        key.startswith("transition_diffusion.")
        for key in model.state_dict())
    assert torch.equal(first["z_next_sequence"], second["z_next_sequence"])
    assert torch.equal(first["delta_z_sequence"], second["delta_z_sequence"])
    assert first["calcium_recon_sequence"].shape == (2, 3, 12, 64)
    assert "transition_factor_sequence" not in first


def test_scale_anchor_is_explicit_and_transition_independent():
    signals = {"calcium": 4.0 * torch.randn(2, 12, 64)}
    reference_std = signals["calcium"].std(dim=-1, unbiased=False)
    for transition_mode in ("ode", "sde"):
        off = _small_model(
            transition_mode=transition_mode, scale_anchor="off")
        context = _small_model(
            transition_mode=transition_mode, scale_anchor="context")
        off_output = off.forward_modalities(
            signals, reconstruct=True)["calcium_recon"]
        context_output = context.forward_modalities(
            signals, reconstruct=True)["calcium_recon"]

        assert off.scale_anchor == "off"
        assert context.scale_anchor == "context"
        assert torch.allclose(
            context_output.std(dim=-1, unbiased=False),
            reference_std,
            atol=1e-5,
        )
        assert not torch.allclose(
            off_output.std(dim=-1, unbiased=False), reference_std)
        if transition_mode == "sde":
            sampled = context.forward_modalities(
                signals,
                forecast_steps=2,
                return_sequences=True,
                reconstruct=True,
                sample_transition=True,
                num_samples=3,
            )
            sampled_std = sampled["calcium_recon_samples"].std(
                dim=-1, unbiased=False)
            assert sampled_std.shape == (3, 2, 2, 12)
            assert torch.allclose(
                sampled_std,
                reference_std.unsqueeze(0).unsqueeze(2).expand_as(
                    sampled_std),
                atol=1e-5,
            )


def test_sde_returns_transition_distribution_and_explicit_samples():
    model = _small_model(transition_mode="sde", diffusion_rank=3)
    signals = {"calcium": torch.randn(2, 12, 64)}

    mean_path = model.forward_modalities(
        signals, forecast_steps=3, return_sequences=True, reconstruct=True)
    assert torch.equal(mean_path["z_next_sequence"],
                       mean_path["transition_mean_sequence"])
    assert mean_path["transition_factor_sequence"].shape == (2, 3, 8, 3)
    assert mean_path["transition_diag_std_sequence"].shape == (2, 3, 8)
    assert torch.all(mean_path["transition_diag_std_sequence"] > 0)

    torch.manual_seed(4)
    first = model.forward_modalities(
        signals, forecast_steps=3, return_sequences=True,
        sample_transition=True)
    torch.manual_seed(5)
    second = model.forward_modalities(
        signals, forecast_steps=3, return_sequences=True,
        sample_transition=True)
    assert not torch.equal(first["z_next_sequence"],
                           second["z_next_sequence"])
    assert torch.isfinite(first["z_next_sequence"]).all()


def test_ode_rejects_sampling_and_sde_rejects_legacy_ou_noise():
    ode = _small_model()
    signals = {"calcium": torch.randn(2, 12, 64)}
    with pytest.raises(ValueError, match="transition_mode='sde'"):
        ode.forward_modalities(signals, sample_transition=True)

    with pytest.raises(ValueError, match="SDE transitions require noise_mode"):
        _small_model(transition_mode="sde", noise_mode="always")


def test_sample_ensemble_returns_mean_and_crps_ready_paths():
    model = _small_model(transition_mode="sde", diffusion_rank=3)
    signals = {"calcium": torch.randn(2, 12, 64)}
    result = model.forward_modalities(
        signals,
        forecast_steps=3,
        return_sequences=True,
        reconstruct=True,
        dt=torch.tensor([0.5, 1.0]),
        sample_transition=True,
        num_samples=4,
    )

    samples = result["calcium_recon_samples"]
    assert samples.shape == (4, 2, 3, 12, 64)
    assert result["calcium_recon_sequence"].shape == (2, 3, 12, 64)
    assert torch.allclose(
        result["calcium_recon_sequence"], samples.mean(dim=0))
    assert result["z_next_sequence_samples"].shape == (4, 2, 3, 8)
    assert result["z_next_sequence"].shape == (2, 3, 8)
    assert samples.std(dim=0).mean() > 0

    with pytest.raises(ValueError, match="sample_transition=True"):
        model.forward_modalities(
            signals, num_samples=2, return_sequences=True)


def test_default_one_window_one_substep_is_unchanged():
    model = _small_model()
    signals = {"calcium": torch.randn(2, 12, 16)}
    dt = torch.tensor([0.25, 0.75])
    default = model.forward_modalities(
        signals, dt=dt, reconstruct=True)
    explicit = model.forward_modalities(
        signals, forecast_steps=1, latent_substeps_per_window=1,
        dt=dt, reconstruct=True)

    assert torch.equal(default["z_next"], explicit["z_next"])
    assert torch.equal(
        default["calcium_recon"], explicit["calcium_recon"])


def test_forecast_windows_decode_substeps_and_align_controls():
    class IdentityEmission(torch.nn.Module):
        def forward(self, signal, dt=None):
            return signal
        def parameter_summary(self, num_channels):
            return {}

    model = _small_model()
    signals = {"calcium": torch.zeros(1, 4, 8)}
    original_step = model._latent_step
    delivered_controls = []

    def constant_drift_step(z, **kwargs):
        output = original_step(z, **kwargs)
        if output["control"] is not None:
            delivered_controls.append(output["control"].detach().clone())
        output["delta_z"] = torch.ones_like(z)
        return output

    model._latent_step = constant_drift_step
    model.signal_recon_head.forward = (
        lambda latent, num_channels, target_time_len:
        latent[:, :1].view(-1, 1, 1).expand(
            -1, num_channels, target_time_len))
    model.sensor_emissions["calcium"] = IdentityEmission()
    controls = torch.arange(12, dtype=torch.float32).reshape(1, 6, 2)
    output = model.forward_modalities(
        signals,
        perturbation=controls,
        forecast_steps=2,
        latent_substeps_per_window=3,
        dt=0.9,
        return_all=True,
        return_sequences=True,
        reconstruct=True,
    )

    substeps = output["z_next_substep_sequence"]
    assert substeps.shape == (1, 6, 8)
    assert output["z_next_sequence"].shape == (1, 2, 8)
    assert output["states"].shape == (1, 7, 8)
    previous = torch.cat(
        (output["z_global"].unsqueeze(1), substeps[:, :-1]), dim=1)
    assert torch.allclose(substeps - previous, torch.full_like(substeps, 0.3))
    assert torch.equal(output["z_next_sequence"], substeps[:, [2, 5]])
    assert torch.equal(torch.stack(delivered_controls, dim=1), controls)

    expected_windows = []
    for horizon in range(2):
        window_states = substeps[0, horizon * 3:(horizon + 1) * 3]
        segments = [
            state[0].expand(4, frames)
            for state, frames in zip(window_states, (2, 3, 3))
        ]
        expected_windows.append(torch.cat(segments, dim=-1))
    expected = torch.stack(expected_windows).unsqueeze(0)
    assert output["calcium_recon_sequence"].shape == (1, 2, 4, 8)
    assert torch.equal(output["calcium_recon_sequence"], expected)
    assert torch.equal(output["calcium_recon"], expected[:, -1])


def test_horizon_control_values_repeat_across_internal_substeps():
    model = _small_model()
    signals = {"calcium": torch.randn(1, 4, 8)}
    original_step = model._latent_step
    delivered_controls = []

    def capture_step(z, **kwargs):
        output = original_step(z, **kwargs)
        delivered_controls.append(output["control"].detach().clone())
        return output

    model._latent_step = capture_step
    window_controls = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    model.forward_modalities(
        signals,
        perturbation=window_controls,
        forecast_steps=2,
        latent_substeps_per_window=3,
    )
    expected = window_controls.repeat_interleave(3, dim=1)
    assert torch.equal(torch.stack(delivered_controls, dim=1), expected)


def test_empirical_crps_scores_spread_and_masks_invalid_values():
    crps = EmpiricalCRPSLoss()
    target = torch.zeros(1, 1, 1, 1)
    collapsed = torch.tensor([1.0, 1.0]).reshape(2, 1, 1, 1, 1)
    spread = torch.tensor([0.0, 2.0]).reshape(2, 1, 1, 1, 1)

    assert crps(spread, target).item() == pytest.approx(0.5)
    assert crps(spread, target).item() < crps(collapsed, target).item()

    masked_target = torch.tensor([[[[0.0, 100.0]]]])
    masked_samples = torch.tensor([
        [[[[0.0, -1000.0]]]],
        [[[[0.0, 1000.0]]]],
    ])
    mask = torch.tensor([[[[True, False]]]])
    assert crps(masked_samples, masked_target, mask).item() == pytest.approx(0.0)

    trainable_samples = spread.clone().requires_grad_()
    crps(trainable_samples, target).backward()
    assert torch.isfinite(trainable_samples.grad).all()


def test_projected_energy_score_distinguishes_equal_marginals_by_path_order():
    score = ProjectedPathEnergyScore(
        projection_dim=1, lags_seconds=(0.25,))
    target = torch.ones(1, 1, 1, 2)
    coupled = torch.tensor(
        [[-1.0, -1.0], [1.0, 1.0]]).reshape(2, 1, 1, 1, 2)
    anticoupled = torch.tensor(
        [[-1.0, 1.0], [1.0, -1.0]]).reshape(2, 1, 1, 1, 2)

    assert torch.equal(
        coupled.sort(dim=0).values, anticoupled.sort(dim=0).values)
    assert score(coupled, target, frame_dt=0.25) < score(
        anticoupled, target, frame_dt=0.25)

    with pytest.raises(ValueError, match="frame_dt in seconds"):
        score(coupled, target)


def test_projected_energy_score_ignores_masked_path_values():
    score = ProjectedPathEnergyScore(
        projection_dim=1, lags_seconds=(0.25, 0.5))
    target = torch.tensor([0.0, 100.0, 1.0]).reshape(1, 1, 1, 3)
    samples = torch.tensor([
        [0.0, -1000.0, 1.0],
        [0.0, 1000.0, 1.0],
    ]).reshape(2, 1, 1, 1, 3)
    mask = torch.tensor([True, False, True]).reshape(1, 1, 1, 3)
    changed_target = target.clone()
    changed_target[..., 1] = -12345.0
    changed_samples = samples.clone()
    changed_samples[..., 1] = 54321.0

    original = score(samples, target, mask, frame_dt=0.25)
    changed = score(changed_samples, changed_target, mask, frame_dt=0.25)

    assert torch.allclose(original, changed)


def test_sampled_path_autocorrelation_calibrates_all_configured_lags():
    generator = torch.Generator().manual_seed(21)
    target = torch.randn((1, 1, 1, 64), generator=generator)
    alternating = torch.where(
        torch.arange(64) % 2 == 0, -1.0, 1.0).reshape(1, 1, 1, 64)
    samples = torch.stack((alternating, -alternating), dim=0)
    lag_losses = [
        SampledPathAutocorrelationLoss(
            lags_seconds=(float(lag),))(
                samples, target, frame_dt=1.0)
        for lag in (1, 2, 4, 8)
    ]

    assert all(loss.item() > 0.5 for loss in lag_losses)
    assert SampledPathAutocorrelationLoss(
        lags_seconds=(1.0, 2.0, 4.0, 8.0))(
            samples, target, frame_dt=1.0).item() == pytest.approx(
                torch.stack(lag_losses).mean().item())


def test_sampled_path_scores_map_seconds_per_recording_clock():
    generator = torch.Generator().manual_seed(73)
    target = torch.randn((2, 1, 1, 32), generator=generator)
    samples = torch.randn((3, 2, 1, 1, 32), generator=generator)
    frame_dts = torch.tensor([0.5, 1.0])

    autocorr = SampledPathAutocorrelationLoss(lags_seconds=(1.0,))
    batched_autocorr = autocorr(samples, target, frame_dt=frame_dts)
    separate_autocorr = torch.stack([
        autocorr(
            samples[:, index:index + 1],
            target[index:index + 1],
            frame_dt=float(frame_dts[index]),
        )
        for index in range(target.shape[0])
    ]).mean()
    assert torch.allclose(batched_autocorr, separate_autocorr)

    energy = ProjectedPathEnergyScore(
        projection_dim=1, lags_seconds=(1.0,))
    batched_energy = energy(samples, target, frame_dt=frame_dts)
    separate_energy = torch.stack([
        energy(
            samples[:, index:index + 1],
            target[index:index + 1],
            frame_dt=float(frame_dts[index]),
        )
        for index in range(target.shape[0])
    ]).mean()
    assert torch.allclose(batched_energy, separate_energy)



def test_late_overdispersion_only_penalizes_horizons_five_through_eight():
    scale_target = torch.arange(4, dtype=torch.float32).reshape(
        1, 1, 1, 4).expand(1, 8, 1, 4).clone()
    late_factors = torch.tensor(
        [100.0, 100.0, 100.0, 100.0, 2.0, 2.0, 2.0, 2.0]
    ).reshape(1, 8, 1, 1)
    early_factors = torch.tensor(
        [2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0]
    ).reshape(1, 8, 1, 1)
    late_overdispersed = (
        scale_target * late_factors).unsqueeze(0).expand(2, -1, -1, -1, -1)
    early_only_overdispersed = (
        scale_target * early_factors).unsqueeze(0).expand_as(
            late_overdispersed)
    underdispersed = (scale_target * 0.5).unsqueeze(0).expand_as(
        late_overdispersed)
    scale_loss = SampledHorizonOverdispersionLoss(start_horizon=5)

    target_std = torch.std(scale_target[0, 0, 0], unbiased=False)
    expected_late_penalty = target_std * torch.tanh(
        torch.tensor(1.0)).square()
    assert scale_loss(
        late_overdispersed, scale_target).item() == pytest.approx(
            expected_late_penalty.item())
    assert scale_loss(
        early_only_overdispersed, scale_target).item() == pytest.approx(0.0)
    assert scale_loss(underdispersed, scale_target).item() == pytest.approx(0.0)


def test_overdispersion_ignores_quiet_channels_with_bounded_gradients():
    time = torch.arange(32, dtype=torch.float32)
    active_wave = torch.sin(2.0 * torch.pi * time / 32.0)
    target = torch.zeros(1, 5, 3, 32)
    target[:, :, 0] = active_wave
    target[:, :, 1] = active_wave * 1e-8
    samples = torch.zeros(2, 1, 5, 3, 32)
    samples[0, :, :, 0] = 2.0 * active_wave
    samples[1, :, :, 0] = -2.0 * active_wave
    samples[0, :, :, 1:] = 1000.0 * active_wave
    samples[1, :, :, 1:] = -1000.0 * active_wave
    samples.requires_grad_()

    value = SampledHorizonOverdispersionLoss(
        start_horizon=5, relative_std_floor=0.01)(samples, target)

    assert torch.isfinite(value)
    assert 0.0 < value.item() < 1.0
    value.backward()
    assert torch.isfinite(samples.grad).all()
    assert samples.grad[:, :, :, 0].abs().sum() > 0
    assert torch.count_nonzero(samples.grad[:, :, :, 1:]) == 0
    assert samples.grad.abs().max() < 1.0


def test_overdispersion_is_finite_for_all_quiet_targets():
    target = torch.zeros(1, 5, 2, 16)
    samples = torch.randn(2, 1, 5, 2, 16, requires_grad=True)

    value = SampledHorizonOverdispersionLoss(
        start_horizon=5)(samples, target)

    assert value.item() == pytest.approx(0.0)
    value.backward()
    assert torch.isfinite(samples.grad).all()
    assert torch.count_nonzero(samples.grad) == 0


def test_total_loss_trains_with_sampled_path_objective_terms():
    target = torch.arange(16, dtype=torch.float32).reshape(
        1, 1, 1, 16).expand(1, 5, 1, 16).clone()
    noise = torch.linspace(-0.2, 0.2, 16).reshape(1, 1, 1, 16)
    samples = torch.stack(
        (target + noise, target - noise), dim=0).requires_grad_()
    loss = TotalLoss(LossWeights(
        forecast=0.0,
        forecast_crps=0.25,
        forecast_path_energy=1.0,
        forecast_path_autocorr=0.05,
        forecast_overdispersion=0.1,
        forecast_corr_diff=0.0,
        forecast_variance=0.0,
        forecast_autocorr=0.0,
        forecast_component=0.0,
        recon_extra={"calcium": 0.0},
    ))
    total, metrics = loss(
        {
            "calcium_recon": samples.mean(dim=0)[:, -1],
            "calcium_recon_sequence": samples.mean(dim=0),
            "calcium_recon_samples": samples,
        },
        {"calcium": target},
        frame_dt=1.0,
    )

    term_weights = {
        "forecast_crps_calcium": 0.25,
        "forecast_path_energy_calcium": 1.0,
        "forecast_path_autocorr_calcium": 0.05,
        "forecast_overdispersion_calcium": 0.1,
    }

    def assert_loss_telemetry_reconstructs_total(total_value, loss_metrics):
        for term, weight in term_weights.items():
            prefix = f"loss_component_{term}"
            raw = loss_metrics[f"{prefix}_raw_loss"]
            scale = loss_metrics[f"{prefix}_normalizer_scale"]
            normalized = loss_metrics[f"{prefix}_normalized_loss"]
            weighted = loss_metrics[
                f"{prefix}_weighted_normalized_loss"]
            assert raw == pytest.approx(loss_metrics[term])
            assert scale > 0
            assert normalized == pytest.approx(raw / scale)
            assert weighted == pytest.approx(weight * normalized)
        reconstructed = sum(
            loss_metrics[
                f"loss_component_{term}_weighted_normalized_loss"]
            for term in term_weights)
        assert reconstructed == pytest.approx(total_value.item())

    assert_loss_telemetry_reconstructs_total(total, metrics)
    total, metrics = loss(
        {
            "calcium_recon": samples.mean(dim=0)[:, -1],
            "calcium_recon_sequence": samples.mean(dim=0),
            "calcium_recon_samples": samples,
        },
        {"calcium": target},
        frame_dt=1.0,
    )
    assert_loss_telemetry_reconstructs_total(total, metrics)
    assert metrics[
        "loss_component_forecast_crps_calcium_normalizer_scale"
    ] != pytest.approx(1.0)
    total.backward()
    assert samples.grad is not None
    assert torch.isfinite(samples.grad).all()


def test_total_loss_uses_path_energy_as_a_proper_score_without_crps():
    target = torch.arange(16, dtype=torch.float32).reshape(
        1, 1, 1, 16).expand(1, 3, 1, 16).clone()
    noise = torch.linspace(-0.2, 0.2, 16).reshape(1, 1, 1, 16)
    samples = torch.stack(
        (target + noise, target - noise), dim=0).requires_grad_()
    loss = TotalLoss(LossWeights(
        forecast=0.0,
        forecast_crps=0.0,
        forecast_path_energy=1.0,
        forecast_path_autocorr=0.0,
        forecast_overdispersion=0.0,
        forecast_corr_diff=0.0,
        forecast_variance=0.0,
        forecast_autocorr=0.0,
        forecast_component=0.0,
        recon_extra={"calcium": 0.0},
    ))
    total, metrics = loss(
        {
            "calcium_recon": samples.mean(dim=0)[:, -1],
            "calcium_recon_sequence": samples.mean(dim=0),
            "calcium_recon_samples": samples,
        },
        {"calcium": target},
        frame_dt=1.0,
    )

    assert "forecast_path_energy_calcium" in metrics
    assert "forecast_crps_calcium" not in metrics
    total.backward()
    assert samples.grad is not None
    assert torch.isfinite(samples.grad).all()


def test_sampled_path_auxiliary_loss_cannot_replace_proper_score():
    target = torch.zeros(1, 1, 1, 8)
    samples = torch.randn(2, 1, 1, 1, 8)
    loss = TotalLoss(LossWeights(
        forecast=0.0,
        forecast_crps=0.0,
        forecast_path_energy=0.0,
        forecast_path_autocorr=1.0,
        forecast_overdispersion=0.0,
        recon_extra={"calcium": 0.0},
    ))
    predictions = {
        "calcium_recon": samples.mean(dim=0)[:, -1],
        "calcium_recon_samples": samples,
    }

    with pytest.raises(ValueError, match="positive forecast_crps or"):
        loss(predictions, {"calcium": target})

def test_total_loss_applies_empirical_crps_and_requires_samples():
    sampled_weights = dict(
        forecast=0.0,
        forecast_component=0.0,
        forecast_variance=0.0,
        forecast_autocorr=0.0,
        forecast_corr_diff=0.0,
        recon_extra={"calcium": 0.0},
        forecast_crps=1.0,
    )
    loss = TotalLoss(LossWeights(**sampled_weights))
    target = torch.zeros(1, 1, 1, 1)
    samples = torch.tensor([0.0, 2.0]).reshape(2, 1, 1, 1, 1).requires_grad_()
    predictions = {
        "calcium_recon": torch.zeros(1, 1, 1),
        "calcium_recon_samples": samples,
    }
    predictions["behavior_recon"] = torch.zeros(1, 1, 1)
    predictions["behavior_recon_samples"] = torch.zeros(
        2, 1, 1, 1, 1)
    total, metrics = loss(predictions, {"calcium": target})

    assert metrics["forecast_crps_calcium"] == pytest.approx(0.5)
    total.backward()
    assert torch.isfinite(samples.grad).all()

    supervised_loss = TotalLoss(LossWeights(**sampled_weights))
    with pytest.raises(
            ValueError, match="sampled modality with a target"):
        supervised_loss(predictions, {})

    with pytest.raises(ValueError, match="forecast CRPS requires"):
        loss(
            {"calcium_recon": torch.zeros(1, 1, 1)},
            {"calcium": target})


def test_total_loss_supports_crps_only_with_forecast_enabled():
    weights = LossWeights(
        forecast=1.0,
        forecast_huber=0.0,
        forecast_corr_diff=0.0,
        forecast_variance=0.0,
        forecast_crps=1.0,
        forecast_autocorr=0.0,
        forecast_component=0.0,
        recon_extra={"calcium": 0.0},
    )
    loss = TotalLoss(weights)
    target = torch.zeros(1, 1, 1, 1)
    samples = torch.tensor([0.0, 2.0]).reshape(2, 1, 1, 1, 1)
    predictions = {
        "calcium_recon": torch.zeros(1, 1, 1),
        "calcium_recon_sequence": torch.zeros(1, 1, 1, 1),
        "calcium_recon_samples": samples,
    }

    total, metrics = loss(predictions, {"calcium": target})

    assert total.item() == pytest.approx(0.5)
    assert metrics["forecast_crps_calcium"] == pytest.approx(0.5)
    assert "forecast_calcium" not in metrics



@pytest.mark.parametrize(
    "legacy_weights",
    [
        {"forecast_component": 1.0},
        {"forecast_variance": 1.0},
        {"forecast_autocorr": 1.0},
        {"forecast_corr_diff": 1.0},
        {"recon_extra": {"calcium": 1.0}},
    ],
)
def test_sampled_forecast_rejects_ensemble_mean_losses(legacy_weights):
    weights = {
        "forecast": 0.1,
        "forecast_crps": 1.0,
        "forecast_corr_diff": 0.0,
        "forecast_variance": 0.0,
        "forecast_autocorr": 0.0,
        "recon_extra": {"calcium": 0.0},
    }
    weights.update(legacy_weights)
    loss = TotalLoss(LossWeights(**weights))
    target = torch.zeros(1, 2, 1, 4)
    samples = torch.stack((target, target + 1.0), dim=0)
    predictions = {
        "calcium_recon": samples.mean(dim=0)[:, -1],
        "calcium_recon_sequence": samples.mean(dim=0),
        "calcium_recon_samples": samples,
    }

    with pytest.raises(ValueError, match="ensemble-mean"):
        loss(predictions, {"calcium": target})


def test_sde_forecast_allows_only_center_and_sampled_crps():
    weights = LossWeights(
        forecast=0.1,
        forecast_crps=1.0,
        forecast_corr_diff=0.0,
        forecast_variance=0.0,
        forecast_autocorr=0.0,
        forecast_component=0.0,
        recon_extra={"calcium": 0.0},
    )
    loss = TotalLoss(weights)
    target = torch.zeros(1, 2, 1, 4)
    samples = torch.stack((target, target + 1.0), dim=0)
    center = samples.mean(dim=0)
    total, metrics = loss(
        {
            "calcium_recon": center[:, -1],
            "calcium_recon_sequence": center,
            "calcium_recon_samples": samples,
        },
        {"calcium": target},
    )

    assert torch.isfinite(total)
    assert "forecast_calcium" in metrics
    assert "forecast_crps_calcium" in metrics


class _CheckpointModel(torch.nn.Module):
    def __init__(self, with_transition: bool, with_spectral: bool = False):
        super().__init__()
        self.backbone = torch.nn.Linear(2, 2)
        if with_transition:
            self.transition_diffusion = torch.nn.Linear(2, 2)
        if with_spectral:
            self.spectral_bridge = torch.nn.Module()
            self.spectral_bridge.register_parameter(
                "raw_basis", torch.nn.Parameter(torch.ones(2, 1)))
            self.spectral_transition = torch.nn.Module()
            self.spectral_transition.register_buffer(
                "decay", torch.tensor([0.7]))

def _checkpoint_trainer(model, optimizer):
    trainer = BrainMoETrainer.__new__(BrainMoETrainer)
    trainer.device = torch.device("cpu")
    trainer.world_size = 1
    trainer.is_main_process = False
    trainer.model = model
    trainer.optimizer = optimizer
    trainer.ds_engine = None
    return trainer


def test_optimizer_preserves_parameter_lr_scales_through_schedule_updates():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.velocity_brain = torch.nn.Linear(2, 2)
            self.transition_diffusion = torch.nn.Linear(2, 2)
            self.frozen = torch.nn.Linear(2, 2)

    model = Model()
    trainer = _checkpoint_trainer(model, None)
    trainer.scaler_init_scale = 1.0
    trainer._apply_freeze_policy({
        "trainable_parameter_prefixes": (
            "velocity_brain.", "transition_diffusion."),
        "trainable_parameter_lr_scales": {
            "velocity_brain.": 1.0,
            "transition_diffusion.": 0.1,
        },
    })
    trainer.create_optimizer({
        "learning_rate": 1e-3,
        "optimizer": "adamw",
        "weight_decay": 0.0,
        "grad_clip": 1.0,
    })

    def parameter_learning_rates():
        return {
            id(parameter): group["lr"]
            for group in trainer.optimizer.param_groups
            for parameter in group["params"]
        }

    rates = parameter_learning_rates()
    assert all(rates[id(parameter)] == pytest.approx(1e-3)
               for parameter in model.velocity_brain.parameters())
    assert all(rates[id(parameter)] == pytest.approx(1e-4)
               for parameter in model.transition_diffusion.parameters())
    assert all(id(parameter) not in rates
               for parameter in model.frozen.parameters())

    trainer._set_optimizer_learning_rate(trainer.optimizer, 5e-4)
    rates = parameter_learning_rates()
    assert all(rates[id(parameter)] == pytest.approx(5e-4)
               for parameter in model.velocity_brain.parameters())
    assert all(rates[id(parameter)] == pytest.approx(5e-5)
               for parameter in model.transition_diffusion.parameters())



def test_deepspeed_lr_groups_preserve_phase_specific_prefix_scales():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.velocity_brain = torch.nn.Linear(2, 2)
            self.transition_diffusion = torch.nn.Linear(2, 2)
            self.other = torch.nn.Linear(2, 2)

    model = Model()
    phase_scales = {
        "p6": {
            "velocity_brain.": 0.2,
            "transition_diffusion.": 0.02,
        },
        "p7": {
            "velocity_brain.": 0.4,
            "transition_diffusion.": 0.05,
        },
    }
    groups = BrainMoETrainer._deepspeed_parameter_groups(
        model, phase_scales)
    trainer = _checkpoint_trainer(model, torch.optim.AdamW(groups, lr=1e-3))
    trainer._phase_trainable_parameter_lr_scales = phase_scales

    def parameter_learning_rates():
        return {
            id(parameter): group["lr"]
            for group in trainer.optimizer.param_groups
            for parameter in group["params"]
        }

    trainer._apply_deepspeed_phase_lr_multipliers(
        "p6", {"trainable_parameter_lr_scales": phase_scales["p6"]})
    trainer._set_optimizer_learning_rate(trainer.optimizer, 1e-3)
    rates = parameter_learning_rates()
    assert all(rates[id(parameter)] == pytest.approx(2e-4)
               for parameter in model.velocity_brain.parameters())
    assert all(rates[id(parameter)] == pytest.approx(2e-5)
               for parameter in model.transition_diffusion.parameters())
    assert all(rates[id(parameter)] == pytest.approx(1e-3)
               for parameter in model.other.parameters())

    trainer._apply_deepspeed_phase_lr_multipliers(
        "p7", {"trainable_parameter_lr_scales": phase_scales["p7"]})
    trainer._set_optimizer_learning_rate(trainer.optimizer, 5e-4)
    rates = parameter_learning_rates()
    assert all(rates[id(parameter)] == pytest.approx(2e-4)
               for parameter in model.velocity_brain.parameters())
    assert all(rates[id(parameter)] == pytest.approx(2.5e-5)
               for parameter in model.transition_diffusion.parameters())
    assert all(rates[id(parameter)] == pytest.approx(5e-4)
               for parameter in model.other.parameters())


def test_old_checkpoint_loads_with_new_sde_parameters_and_optimizer_slots(
        tmp_path):
    old_model = _CheckpointModel(with_transition=False)
    old_optimizer = torch.optim.AdamW(old_model.parameters(), lr=1e-2)
    old_model.backbone(torch.ones(1, 2)).square().mean().backward()
    old_optimizer.step()
    legacy_runtime_state = {
        f"velocity_brain.mt_kda.state_{name}": torch.zeros(8, 192)
        for name in ("a", "b", "c")
    }
    path = tmp_path / "old_ode_checkpoint.pt"
    torch.save({
        "model_state": {
            **old_model.state_dict(),
            **legacy_runtime_state,
        },
        "optimizer_state": old_optimizer.state_dict(),
        "step": 7,
        "phase": "forecast",
    }, path)

    new_model = _CheckpointModel(with_transition=True)
    initial_transition = {
        key: value.detach().clone()
        for key, value in new_model.state_dict().items()
        if key.startswith("transition_diffusion.")
    }
    new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=1e-2)
    trainer = _checkpoint_trainer(new_model, new_optimizer)

    assert trainer.load_checkpoint(str(path)) == (7, "forecast")
    assert torch.equal(
        new_model.backbone.weight, old_model.backbone.weight)
    assert all(torch.equal(
        new_model.state_dict()[key], value)
        for key, value in initial_transition.items())
    assert len(new_optimizer.param_groups[0]["params"]) == 4
    assert new_model.backbone.weight in new_optimizer.state
    assert new_model.transition_diffusion.weight not in new_optimizer.state



def test_kda_checkpoint_warm_start_and_downgrade_migrate_spectral_state(
        tmp_path):
    signal = torch.ones(1, 2)
    old_model = _CheckpointModel(with_transition=False)
    old_optimizer = torch.optim.AdamW(old_model.parameters(), lr=1e-2)
    old_model.backbone(signal).square().mean().backward()
    old_optimizer.step()
    old_path = tmp_path / "old_ode_for_kda.pt"
    torch.save({
        "model_state": old_model.state_dict(),
        "optimizer_state": old_optimizer.state_dict(),
        "step": 10,
        "phase": "forecast",
    }, old_path)

    kda_model = _CheckpointModel(
        with_transition=True, with_spectral=True)
    fresh_basis = kda_model.spectral_bridge.raw_basis.detach().clone()
    fresh_decay = kda_model.spectral_transition.decay.detach().clone()
    kda_optimizer = torch.optim.AdamW(kda_model.parameters(), lr=1e-2)
    kda_trainer = _checkpoint_trainer(kda_model, kda_optimizer)

    assert kda_trainer.load_checkpoint(str(old_path)) == (10, "forecast")
    assert torch.equal(kda_model.backbone.weight, old_model.backbone.weight)
    assert torch.equal(kda_model.spectral_bridge.raw_basis, fresh_basis)
    assert torch.equal(kda_model.spectral_transition.decay, fresh_decay)
    assert len(kda_optimizer.param_groups[0]["params"]) == 5
    assert kda_model.backbone.weight in kda_optimizer.state
    assert kda_model.transition_diffusion.weight not in kda_optimizer.state
    assert kda_model.spectral_bridge.raw_basis not in kda_optimizer.state

    kda_optimizer.zero_grad(set_to_none=True)
    loss = (
        kda_model.backbone(signal).square().mean()
        + kda_model.transition_diffusion(signal).square().mean()
        + kda_model.spectral_bridge.raw_basis.square().mean()
    )
    loss.backward()
    kda_optimizer.step()
    kda_path = tmp_path / "kda_checkpoint.pt"
    torch.save({
        "model_state": kda_model.state_dict(),
        "optimizer_state": kda_optimizer.state_dict(),
        "step": 11,
        "phase": "forecast",
    }, kda_path)

    sde_model = _CheckpointModel(with_transition=True)
    sde_optimizer = torch.optim.AdamW(sde_model.parameters(), lr=1e-2)
    sde_trainer = _checkpoint_trainer(sde_model, sde_optimizer)
    assert sde_trainer.load_checkpoint(str(kda_path)) == (11, "forecast")
    assert torch.equal(sde_model.backbone.weight, kda_model.backbone.weight)
    assert torch.equal(
        sde_model.transition_diffusion.weight,
        kda_model.transition_diffusion.weight)
    assert len(sde_optimizer.param_groups[0]["params"]) == 4
    assert set(sde_optimizer.state) == set(sde_model.parameters())

def test_trainable_prefix_freezes_other_parameters_and_modes():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Sequential(
                torch.nn.Linear(2, 2), torch.nn.Dropout(0.5))
            self.transition_diffusion = torch.nn.Sequential(
                torch.nn.Linear(2, 2), torch.nn.Dropout(0.5))

    model = Model()
    trainer = _checkpoint_trainer(model, None)
    trainer._apply_freeze_policy({
        "trainable_parameter_prefixes": ["transition_diffusion."]})
    model.train()
    trainer._apply_frozen_module_eval_modes(model)

    assert all(not parameter.requires_grad
               for parameter in model.backbone.parameters())
    assert all(parameter.requires_grad
               for parameter in model.transition_diffusion.parameters())
    assert not model.backbone.training
    assert not model.backbone[1].training
    assert model.transition_diffusion.training
    assert model.transition_diffusion[1].training


def test_trainable_prefix_rejects_unmatched_names_and_component_policy():
    model = _CheckpointModel(with_transition=True)
    trainer = _checkpoint_trainer(model, None)
    with pytest.raises(ValueError, match="match no model parameters"):
        trainer._apply_freeze_policy(
            {"trainable_parameter_prefixes": ["missing."]})
    with pytest.raises(ValueError, match="cannot be combined"):
        trainer._apply_freeze_policy({
            "trainable_parameter_prefixes": ["transition_diffusion."],
            "velocity_brain": True,
        })


def test_model_only_checkpoint_load_does_not_restore_optimizer(tmp_path):
    old_model = _CheckpointModel(with_transition=False)
    old_optimizer = torch.optim.AdamW(old_model.parameters(), lr=1e-2)
    old_model.backbone(torch.ones(1, 2)).square().mean().backward()
    old_optimizer.step()
    path = tmp_path / "p6_ode_model.pt"
    torch.save({
        "model_state": old_model.state_dict(),
        "optimizer_state": old_optimizer.state_dict(),
        "step": 3000,
        "phase": "p6",
    }, path)

    new_model = _CheckpointModel(with_transition=True)
    initial_transition = {
        key: value.detach().clone()
        for key, value in new_model.state_dict().items()
        if key.startswith("transition_diffusion.")
    }
    trainer = _checkpoint_trainer(new_model, None)
    missing, unexpected = trainer.load_model_checkpoint(str(path))

    assert torch.equal(new_model.backbone.weight, old_model.backbone.weight)
    assert torch.equal(new_model.backbone.bias, old_model.backbone.bias)
    assert missing == {
        "transition_diffusion.weight", "transition_diffusion.bias"}
    assert unexpected == set()
    assert all(torch.equal(new_model.state_dict()[key], value)
               for key, value in initial_transition.items())
    assert trainer.optimizer is None



def test_sde_checkpoint_downgrades_and_drops_transition_optimizer_slots(
        tmp_path):
    sde_model = _CheckpointModel(with_transition=True)
    sde_optimizer = torch.optim.AdamW(sde_model.parameters(), lr=1e-2)
    signal = torch.ones(1, 2)
    (sde_model.backbone(signal).square().mean()
     + sde_model.transition_diffusion(signal).square().mean()).backward()
    sde_optimizer.step()
    path = tmp_path / "sde_checkpoint.pt"
    torch.save({
        "model_state": sde_model.state_dict(),
        "optimizer_state": sde_optimizer.state_dict(),
        "step": 9,
        "phase": "forecast",
    }, path)

    ode_model = _CheckpointModel(with_transition=False)
    ode_optimizer = torch.optim.AdamW(ode_model.parameters(), lr=1e-2)
    trainer = _checkpoint_trainer(ode_model, ode_optimizer)

    assert trainer.load_checkpoint(str(path)) == (9, "forecast")
    assert torch.equal(ode_model.backbone.weight, sde_model.backbone.weight)
    assert len(ode_optimizer.param_groups[0]["params"]) == 2
    assert set(ode_optimizer.state) == set(ode_model.parameters())

def test_checkpoint_migration_rejects_unrelated_missing_model_keys(tmp_path):
    model = _CheckpointModel(with_transition=True)
    path = tmp_path / "incomplete_checkpoint.pt"
    state = model.state_dict()
    torch.save({
        "model_state": {"backbone.weight": state["backbone.weight"]},
        "step": 1,
        "phase": "forecast",
    }, path)
    trainer = _checkpoint_trainer(model, optimizer=None)

    with pytest.raises(RuntimeError, match="missing keys"):
        trainer.load_checkpoint(str(path))
