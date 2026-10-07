"""Regression checks: modality-generic reconstruction (Tier A + B).

Covers the generic ``ReconstructionLoss`` API (per-call loss type, channel
weights, masked reduction), the ``TotalLoss`` reconstruction registry driven
by ``LossWeights.recon_extra``, mixed distribution-aware criteria, and
full-signal reconstruction of arbitrary neural signals.
"""

import pytest

torch = pytest.importorskip("torch")

from brain_moe_pinn import BrainMoEPINN
from brain_moe_pinn.training.losses import ReconstructionLoss, TotalLoss
from brain_moe_pinn.training.training_phases import LossWeights
from brain_moe_pinn.core.observation_adapters import (
    CausalTemporalSignalConv,
    SignalReconstructionHead,
    _linear_resample,
    _portable_resample_required,
    _resample_time,
    preserve_signal_scale,
)

def _make_generic_model(
        scale_anchor="off", observation_decoder_mode="segments"):
    torch.manual_seed(0)
    return BrainMoEPINN(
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
        scale_anchor=scale_anchor,
        observation_decoder_mode=observation_decoder_mode,
    )


def test_reconstruction_loss_modality_generic_api():
    loss = ReconstructionLoss()
    pred = torch.randn(2, 4, 16)
    target = torch.randn(2, 4, 16)

    mse = loss(pred, target, loss_type="mse")
    l1 = loss(pred, target, loss_type="l1")
    huber = loss(pred, target, loss_type="huber")
    assert torch.allclose(mse, ((pred - target) ** 2).mean())
    assert torch.allclose(l1, (pred - target).abs().mean())
    assert mse.item() > 0 and huber.item() > 0

    # Per-channel weighting scales the mean by the weighted average.
    weights = torch.tensor([0.5, 1.0, 1.5, 2.0])
    weighted = loss(pred, target, channel_weights=weights)
    manual = ((pred - target) ** 2 * weights.view(1, -1, 1)).mean()
    assert torch.allclose(weighted, manual)

    # Masked reduction is the mean over valid entries only.
    mask = torch.zeros_like(pred, dtype=torch.bool)
    mask[..., :8] = True
    masked = loss(pred, target, mask=mask)
    manual_masked = ((pred - target) ** 2)[mask].mean()
    assert torch.allclose(masked, manual_masked)

    with pytest.raises(ValueError, match="must match"):
        loss(pred, target[:, :3, :])
    with pytest.raises(ValueError, match="loss_type"):
        loss(pred, target, loss_type="nonsense")


def test_total_loss_recon_extra_registry():
    preds = {
        "eeg_recon": torch.randn(2, 4, 16),
        "voltage_recon": torch.randn(2, 8, 16),
    }
    targets = {"eeg": torch.randn(2, 4, 16), "voltage": torch.randn(2, 8, 16)}
    tl = TotalLoss(LossWeights(recon_extra={"voltage": 0.5}))
    loss, metrics = tl(preds, targets)
    # Fixed registry entry still fires; extra modality fires under its own weight.
    assert "recon_eeg" in metrics and "recon_voltage" in metrics
    assert "recon_meg" not in metrics  # no meg prediction/target -> skipped
    # Missing target for a registered modality is skipped, not an error.
    del targets["voltage"]
    tl2 = TotalLoss(LossWeights(recon_extra={"voltage": 0.5}))
    loss2, metrics2 = tl2(preds, targets)
    assert "recon_voltage" not in metrics2 and torch.isfinite(loss2)


def test_forward_modalities_reconstructs_arbitrary_signal():
    model = _make_generic_model(scale_anchor="context").train()
    signals = {"calcium": torch.randn(2, 12, 32), "behavior": torch.randn(2, 3, 32)}

    out = model.forward_modalities(
        signals, reconstruct=True, forecast_steps=2)
    recon = out["calcium_recon"]
    assert recon.shape == signals["calcium"].shape
    # Reconstruction gain is anchored to the raw context per channel.
    assert torch.allclose(
        recon.std(dim=-1, unbiased=False),
        signals["calcium"].std(dim=-1, unbiased=False),
        atol=1e-5,
        rtol=1e-5,
    )
    # Any modality under the channel cap gets reconstructed, behavior included.
    assert "behavior_recon" in out
    assert out["behavior_recon"].shape == signals["behavior"].shape

    # Without the flag the reconstruction surface stays off.
    out2 = model.forward_modalities(signals, forecast_steps=1)
    assert "calcium_recon" not in out2

    # Supervise the calcium channel: gradient must reach the dynamics, the
    # shared head, and the channel adapter.
    tl = TotalLoss(LossWeights(recon_extra={"calcium": 1.0}, sigreg=0.0))
    loss, metrics = tl(out, {"calcium": signals["calcium"]})
    assert metrics["recon_calcium"] > 0
    loss.backward()
    dynamics_grad = sum(
        p.grad.abs().sum().item()
        for p in model.velocity_brain.parameters()
        if p.grad is not None
    )
    head_grad = sum(
        p.grad.abs().sum().item()
        for p in model.signal_recon_head.parameters()
        if p.grad is not None
    )
    adapter_grad = sum(
        p.grad.abs().sum().item()
        for p in model.generic_channel_adapters["calcium"].parameters()
        if p.grad is not None
    )
    assert dynamics_grad > 0 and head_grad > 0 and adapter_grad > 0


def test_preserve_signal_scale_handles_masks_and_constant_channels():
    reference = torch.tensor(
        [[[1.0, 2.0, 3.0, 4.0, 99.0, 99.0],
          [7.0, 7.0, 7.0, 7.0, 7.0, 7.0]]])
    mask = torch.tensor(
        [[[True, True, True, True, False, False],
          [True, True, True, True, True, True]]])
    prediction = torch.randn(1, 2, 6)
    output = preserve_signal_scale(prediction, reference, mask)
    reference_std = reference[:, 0, :4].std(dim=-1, unbiased=False)
    output_std = output[:, 0].std(dim=-1, unbiased=False)
    assert torch.allclose(output_std, reference_std, atol=1e-6)
    assert torch.allclose(
        output[:, 1].std(dim=-1, unbiased=False),
        torch.zeros(1),
        atol=1e-6,
    )


def test_preserve_signal_scale_uses_float32_stats_for_low_precision_inputs():
    reference = torch.tensor(
        [[[1000.0, 1001.0, 1002.0, 1003.0]]], dtype=torch.float16)
    prediction = torch.tensor(
        [[[-1.0, 0.0, 1.0, 0.0]]], dtype=torch.float16)

    output = preserve_signal_scale(prediction, reference)

    assert output.dtype == prediction.dtype
    assert torch.allclose(
        output.float().std(dim=-1, unbiased=False),
        reference.float().std(dim=-1, unbiased=False),
        atol=1e-3,
        rtol=1e-3,
    )


def test_forward_modalities_recon_channel_cap_falls_back():
    model = _make_generic_model().train()
    signals = {"calcium": torch.randn(2, 12, 32)}
    out = model.forward_modalities(signals, reconstruct=True, recon_max_channels=8)
    # Too many channels -> summary encoding, no reconstruction, no crash.
    assert "calcium_recon" not in out
    assert out["z_next"].shape == (2, 8)


def test_reconstruction_statistical_criteria():
    """Correlation, corr-diff, Poisson, and Wasserstein criteria + gradients."""
    loss = ReconstructionLoss()
    target = torch.randn(2, 4, 64)

    # A scaled, shifted prediction is a perfect correlation match but a
    # terrible MSE match - the C. elegans / TDE-RICA gain-invariance lesson.
    pred_perfect = 2.0 * target + 5.0
    corr = loss(pred_perfect, target, loss_type="correlation")
    assert corr.item() < 1e-4
    assert loss(pred_perfect, target, loss_type="mse").item() > 1.0

    # Manual Pearson check on one channel.
    pred = target + 0.3 * torch.randn_like(target)
    rho = loss(pred, target, loss_type="correlation")
    manual = []
    for b in range(pred.shape[0]):
        for c in range(pred.shape[1]):
            p = pred[b, c] - pred[b, c].mean()
            t = target[b, c] - target[b, c].mean()
            manual.append(1.0 - (p * t).sum() / (
                (p * p).sum() * (t * t).sum()).sqrt())
    assert torch.allclose(rho, torch.tensor(manual).mean(), atol=1e-5)

    # First-difference correlation ignores the (autocorrelated) baseline.
    assert torch.isfinite(loss(pred, target, loss_type="corr_diff"))

    # Poisson NLL with non-negative targets; rate = softplus(pred).
    counts = torch.poisson(torch.full((2, 4, 64), 3.0))
    poisson_loss = loss(torch.randn_like(counts) * 0.1, counts,
                        loss_type="poisson")
    assert torch.isfinite(poisson_loss) and poisson_loss > 0

    # 1-D Wasserstein equals mean |sorted(pred) - sorted(target)|.
    w1 = loss(pred, target, loss_type="wasserstein1")
    manual_w1 = torch.stack([
        (torch.sort(pred[b, c]).values - torch.sort(target[b, c]).values)
        .abs().mean() for b in range(pred.shape[0]) for c in range(pred.shape[1])
    ]).mean()
    assert torch.allclose(w1, manual_w1, atol=1e-5)

    # All criteria propagate gradients to the prediction.
    for criterion in ("correlation", "corr_diff", "poisson", "wasserstein1"):
        probe = torch.randn(2, 4, 64, requires_grad=True)
        value = loss(probe, counts.float() if criterion == "poisson" else target,
                     loss_type=criterion)
        value.backward()
        assert probe.grad is not None and torch.isfinite(probe.grad).all()

def test_log_variance_reconstruction_criterion_matches_scale_metric():
    loss = ReconstructionLoss()
    target = torch.randn(2, 3, 64)
    prediction = 1.7 * target + 0.4
    value = loss(prediction, target, loss_type="log_variance")
    ratio = prediction.var(dim=-1, unbiased=False) / target.var(
        dim=-1, unbiased=False)
    expected = torch.sqrt(torch.log(ratio).square().mean()
                          + torch.finfo(target.dtype).eps)
    assert torch.allclose(value, expected, atol=1e-5)

    collapsed = torch.zeros_like(target)
    collapsed_value = loss(collapsed, target, loss_type="log_variance")
    assert collapsed_value > value
    probe = prediction.clone().requires_grad_()
    loss(probe, target, loss_type="log_variance").backward()
    assert probe.grad is not None and torch.isfinite(probe.grad).all()


def test_mixed_reconstruction_loss_preserves_scale_and_gradients():
    loss = ReconstructionLoss()
    target = torch.randn(2, 3, 32)
    prediction = 1.7 * target + 0.4
    mixed = loss.mixed_loss(
        prediction, target,
        {"correlation": 0.6, "wasserstein1": 0.4})
    assert torch.isfinite(mixed)
    assert mixed > 0
    probe = prediction.clone().requires_grad_()
    value = loss.mixed_loss(
        probe, target, {"correlation": 0.6, "wasserstein1": 0.4})
    value.backward()
    assert probe.grad is not None and torch.isfinite(probe.grad).all()

def test_total_loss_uses_mixed_reconstruction_criteria():
    pred = torch.randn(2, 3, 16)
    target = torch.randn(2, 3, 16)
    tl = TotalLoss(LossWeights(
        recon_extra={"calcium": 1.0},
        recon_loss_mix={"calcium": {"correlation": 0.5,
                                    "wasserstein1": 0.5}},
    ))
    value, metrics = tl({"calcium_recon": pred}, {"calcium": target})
    assert "recon_calcium" in metrics
    assert torch.isfinite(value)


def test_total_loss_per_modality_criteria():
    """Reconstruction criteria and generic phase augmentation contract."""
    pred = torch.randn(2, 4, 16)
    target = torch.randn(2, 4, 16)
    tl = TotalLoss(LossWeights(
        recon_extra={"calcium": 1.0, "voltage": 1.0},
        recon_loss_types={"calcium": "correlation", "voltage": "huber"},
    ))
    loss_value, metrics = tl(
        {"calcium_recon": pred, "voltage_recon": pred},
        {"calcium": target, "voltage": target},
    )
    assert "recon_calcium" in metrics and "recon_voltage" in metrics
    assert torch.isfinite(loss_value)

def test_species_batch_helpers():
    """Dummy species batches and phase-weight augmentation contract."""
    from brain_moe_pinn.training.training_loop import (
        augment_phase_loss_weights, make_dummy_generic_signals,
    )

    signals = make_dummy_generic_signals(
        ("calcium", "behavior"), batch_size=2, channels=12, time_len=32)
    assert signals["calcium"].shape == (2, 12, 32)
    assert signals["behavior"].shape == (2, 12, 32)
    with pytest.raises(ValueError, match="at least one modality"):
        make_dummy_generic_signals([], 2)

    phase_weights = LossWeights(recon_extra={"calcium": 0.5})
    augmented = augment_phase_loss_weights(
        phase_weights, ("calcium", "voltage"),
        recon_loss_types={"calcium": "correlation", "voltage": "huber"},
        recon_loss_mix={"calcium": {"correlation": 0.5,
                                     "wasserstein1": 0.5}})
    assert augmented.recon_extra == {"calcium": 0.5, "voltage": 1.0}
    assert augmented.recon_loss_types == {
        "calcium": "correlation", "voltage": "huber"}
    assert augmented.recon_loss_mix == {
        "calcium": {"correlation": 0.5, "wasserstein1": 0.5}}
    phase_weights2 = LossWeights(
        recon_extra={"calcium": 1.0},
        recon_loss_types={"calcium": "huber"})
    augmented2 = augment_phase_loss_weights(
        phase_weights2, ("calcium",),
        recon_loss_types={"calcium": "correlation"})
    assert augmented2.recon_loss_types == {"calcium": "huber"}
    assert augment_phase_loss_weights(LossWeights(), (), {}) is not None


class TestPortableResample:
    """`_linear_resample` replaces F.interpolate in the reconstruction head.

    F.interpolate lowers to upsample_linear1d, whose backward kernel is
    missing on some accelerators (torch_musa 1.3.0 has forward only), which
    killed training on MUSA. The replacement must stay numerically identical.
    """

    @pytest.mark.parametrize("time_in,time_out", [
        (64, 256), (256, 64), (64, 128), (7, 129), (129, 7),
        (64, 1), (1, 64), (64, 2), (2, 64), (64, 64),
    ])
    def test_matches_interpolate_forward(self, time_in, time_out):
        import torch.nn.functional as F
        torch.manual_seed(0)
        x = torch.randn(3, 8, time_in)
        ref = F.interpolate(x, size=time_out, mode="linear", align_corners=True)
        assert torch.allclose(_linear_resample(x, time_out), ref, atol=1e-6)

    def test_matches_interpolate_backward(self):
        """Gradients must match exactly - this is the path MUSA lacked."""
        import torch.nn.functional as F
        torch.manual_seed(0)
        a = torch.randn(2, 4, 64, requires_grad=True)
        b = a.detach().clone().requires_grad_(True)
        F.interpolate(a, size=200, mode="linear", align_corners=True).sum().backward()
        _linear_resample(b, 200).sum().backward()
        assert torch.equal(a.grad, b.grad)

    def test_identity_and_singleton(self):
        x = torch.randn(2, 3, 16)
        assert _linear_resample(x, 16) is x
        assert _linear_resample(x, 1).shape == (2, 3, 1)
        assert torch.allclose(_linear_resample(x, 1), x[..., :1])

class TestResampleDispatch:
    """The portable path must stay a narrow MUSA-only workaround.

    Every other backend keeps the vendor-tuned F.interpolate kernel; only the
    device whose backward kernel is missing gets the hand-rolled version.
    """

    def test_only_musa_takes_portable_path(self):
        assert _portable_resample_required("musa")
        for other in ("cpu", "cuda", "xpu", "xla", "npu", "mlu", "mps"):
            assert not _portable_resample_required(other), other

    def test_non_musa_uses_native_interpolate(self, monkeypatch):
        """A CUDA/CPU tensor must go through F.interpolate, not the fallback."""
        import torch.nn.functional as F
        import brain_moe_pinn.core.observation_adapters as oa

        calls = []
        real = F.interpolate

        def spy(*args, **kwargs):
            calls.append(kwargs.get("mode"))
            return real(*args, **kwargs)

        monkeypatch.setattr(oa.F, "interpolate", spy)
        x = torch.randn(2, 3, 64)
        out = _resample_time(x, 128)
        assert calls == ["linear"], "native interpolate was not used on CPU"
        assert out.shape == (2, 3, 128)

    def test_identity_short_circuits(self):
        x = torch.randn(2, 3, 16)
        assert _resample_time(x, 16) is x


def test_causal_temporal_signal_conv_is_causal_and_grid_preserving():
    conv = CausalTemporalSignalConv()
    with torch.no_grad():
        conv.conv.weight.fill_(1.0)
        conv.conv.bias.zero_()
    signal = torch.zeros(2, 3, 7)
    signal[..., 1] = 1.0

    output = conv(signal)
    assert output.shape == signal.shape
    assert torch.equal(output[..., 1:4], torch.ones_like(output[..., 1:4]))

    future_changed = signal.clone()
    future_changed[..., 4] = 100.0
    changed_output = conv(future_changed)
    assert torch.equal(output[..., :4], changed_output[..., :4])


def test_default_segment_decoder_preserves_contiguous_substep_frame_mapping():
    model = _make_generic_model().eval()
    signals = {"calcium": torch.randn(1, 5, 17)}
    outputs = model.forward_modalities(
        signals,
        reconstruct=True,
        forecast_steps=2,
        latent_substeps_per_window=3,
    )
    segment_lengths = (5, 6, 6)
    expected_windows = []
    states = outputs["z_next_substep_sequence"]
    for window_index in range(2):
        window_states = states[:, window_index * 3:(window_index + 1) * 3]
        expected_windows.append(torch.cat([
            model.signal_recon_head(
                window_states[:, step],
                num_channels=signals["calcium"].shape[1],
                target_time_len=segment_lengths[step],
            )
            for step in range(3)
        ], dim=-1))
    expected = torch.stack(expected_windows, dim=1)

    assert model.observation_decoder_mode == "segments"
    assert outputs["calcium_recon_sequence"].shape == (1, 2, 5, 17)
    assert torch.allclose(outputs["calcium_recon_sequence"], expected)


def test_endpoint_decoder_uses_only_the_final_substep_state():
    model = _make_generic_model(
        observation_decoder_mode="endpoint").eval()
    signals = {"calcium": torch.randn(1, 5, 17)}
    outputs = model.forward_modalities(
        signals,
        reconstruct=True,
        latent_substeps_per_window=3,
    )
    expected = model.signal_recon_head(
        outputs["z_next_substep_sequence"][:, -1],
        num_channels=signals["calcium"].shape[1],
        target_time_len=signals["calcium"].shape[-1],
    )

    assert torch.allclose(outputs["calcium_recon"], expected)


def test_causal_path_decoder_trains_its_temporal_filter():
    model = _make_generic_model(
        observation_decoder_mode="causal_path").train()
    outputs = model.forward_modalities(
        {"calcium": torch.randn(1, 5, 17)},
        reconstruct=True,
        forecast_steps=2,
        latent_substeps_per_window=3,
    )
    assert outputs["calcium_recon"].shape == (1, 5, 17)
    assert outputs["calcium_recon_sequence"].shape == (1, 2, 5, 17)
    outputs["calcium_recon"].square().mean().backward()

    gradient = model.signal_path_temporal_conv.conv.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


def test_reconstruction_head_resamples_each_row_to_its_valid_length():
    torch.manual_seed(13)
    head = SignalReconstructionHead(
        latent_dim=6,
        max_channels=3,
        num_time_basis=7,
        hidden_dim=8,
        num_modes=3,
    )
    latent = torch.randn(3, 6, requires_grad=True)
    valid_lengths = torch.tensor([7, 4, 1])

    actual = head(
        latent,
        num_channels=2,
        target_time_len=7,
        target_time_lengths=valid_lengths,
    )
    expected = []
    for sample_index, valid_length in enumerate((7, 4, 1)):
        decoded = head(
            latent[sample_index:sample_index + 1],
            num_channels=2,
            target_time_len=valid_length,
        )[0]
        expected.append(torch.cat((
            decoded,
            decoded.new_zeros((2, 7 - valid_length)),
        ), dim=-1))
    torch.testing.assert_close(actual, torch.stack(expected))

    actual.square().sum().backward()
    assert latent.grad is not None
    assert torch.isfinite(latent.grad).all()


def test_causal_path_segments_use_each_sample_valid_length():
    model = _make_generic_model(
        observation_decoder_mode="causal_path").eval()
    torch.manual_seed(19)
    states = [torch.randn(2, 8, requires_grad=True) for _ in range(3)]
    valid_lengths = torch.tensor([7, 4])

    actual = model._decode_causal_path_window(
        states,
        num_channels=2,
        valid_frame_lengths=valid_lengths,
        frame_count=7,
    )
    expected_samples = []
    for sample_index, valid_length in enumerate((7, 4)):
        base, remainder = divmod(valid_length, len(states))
        segment_lengths = (
            [base] * (len(states) - remainder)
            + [base + 1] * remainder)
        pieces = [
            model.signal_recon_head(
                state[sample_index:sample_index + 1],
                num_channels=2,
                target_time_len=segment_length,
            )[0]
            for state, segment_length in zip(states, segment_lengths)
            if segment_length > 0
        ]
        joined = torch.cat(pieces, dim=-1)
        expected_samples.append(torch.cat((
            joined,
            joined.new_zeros((2, 7 - valid_length)),
        ), dim=-1))
    torch.testing.assert_close(actual, torch.stack(expected_samples))

    actual[1, :, :4].square().sum().backward()
    for state in states:
        assert state.grad is not None
        assert state.grad[1].abs().sum() > 0


def test_causal_path_uses_padded_batch_masks_for_segment_lengths():
    model = _make_generic_model(
        observation_decoder_mode="causal_path").eval()
    signals = {"calcium": torch.randn(2, 2, 8)}
    mask = torch.ones_like(signals["calcium"], dtype=torch.bool)
    mask[1, :, 4:] = False
    outputs = model.forward_modalities(
        signals,
        masks={"calcium": mask},
        reconstruct=True,
        forecast_steps=1,
        latent_substeps_per_window=3,
        return_sequences=True,
    )
    states = outputs["z_next_substep_sequence"]
    expected = model._decode_causal_path_window(
        [states[:, step] for step in range(3)],
        num_channels=2,
        valid_frame_lengths=torch.tensor([8, 4]),
        frame_count=8,
    )
    expected = model.signal_path_temporal_conv(expected)

    torch.testing.assert_close(
        outputs["calcium_recon_sequence"][:, 0], expected)
