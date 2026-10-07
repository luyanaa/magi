"""Observation adapters and signal-reconstruction companions.

The cross-species latent-dynamics path deliberately keeps shared dynamics
independent of channel count and sampling grid. ``ChannelSignalAdapter`` +
``SignalReconstructionHead`` extend that contract to full-signal
reconstruction of ANY neural signal (calcium, voltage, widefield, ...).
"""

import torch
import torch.nn.functional as F
from torch import nn
from typing import Optional, Tuple


class GenericSignalAdapter(nn.Module):
    """Encode variable-channel temporal signals without modality-specific shape assumptions.

    The adapter summarizes channel-wise mean, standard deviation, and RMS before
    a compact temporal convolution. Spatial/anatomical metadata can be added by
    a modality-specific adapter later; this baseline deliberately keeps the
    shared dynamics independent of channel count and sampling grid.
    """

    def __init__(self, latent_dim: int, kernel_size: int = 8, stride: int = 8):
        super().__init__()
        if latent_dim <= 0 or kernel_size <= 0 or stride <= 0:
            raise ValueError("latent_dim, kernel_size, and stride must be positive")
        self.kernel_size = kernel_size
        self.stride = stride
        self.temporal = nn.Sequential(
            nn.Conv1d(3, latent_dim, kernel_size=kernel_size, stride=stride),
            nn.GELU(),
            nn.GroupNorm(1, latent_dim),
        )

    def forward(self, signal: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if signal.dim() != 3:
            raise ValueError("signal must have shape (B, channels, time)")
        if signal.shape[1] < 1 or signal.shape[2] < self.kernel_size:
            raise ValueError(
                f"signal requires at least one channel and {self.kernel_size} samples")
        # Accumulate the statistics in float32 for stability, then return to
        # the input dtype before the convolution.  Forcing float32 output here
        # breaks any mode where the module weights are half: DeepSpeed fp16
        # casts parameters once at engine init, so a float32 activation
        # reaching a half-precision conv raises "Input type (float) and bias
        # type (c10::Half) should be the same".
        compute = signal.float() if signal.dtype != torch.float32 else signal
        mean, std, rms = _masked_channel_statistics(compute, mask)
        summary = torch.cat((mean, std, rms), dim=1).to(signal.dtype)
        return self.temporal(summary).transpose(1, 2)


def _masked_channel_statistics(
    compute: torch.Tensor, mask: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-channel mean/std/rms over *valid* frames only.

    Padded or invalid frames are zero-filled upstream, so an unmasked mean
    would dilute every summary statistic by the invalid fraction (a batch of
    union-aligned worm samples is ~30-60% valid). ``mask`` is a ``(B, C, T)``
    boolean validity tensor; ``None`` keeps the unmasked behaviour.
    """
    if mask is None:
        mean = compute.mean(dim=1, keepdim=True)
        std = compute.std(dim=1, keepdim=True, unbiased=False)
        rms = compute.square().mean(dim=1, keepdim=True).sqrt()
        return mean, std, rms
    if mask.shape != compute.shape:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} must match signal shape "
            f"{tuple(compute.shape)}")
    valid = mask.to(device=compute.device, dtype=compute.dtype)
    count = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (compute * valid).sum(dim=1, keepdim=True) / count
    centred = (compute - mean) * valid
    var = centred.square().sum(dim=1, keepdim=True) / count
    std = var.clamp_min(0.0).sqrt()
    rms = ((compute.square() * valid).sum(dim=1, keepdim=True) / count).sqrt()
    return mean, std, rms
def preserve_signal_scale(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    reference_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Match each predicted channel's raw standard deviation to its reference.

    Generic reconstruction is trained on scale-invariant criteria as well as
    distributional terms, so a decoder can otherwise settle on a
    low-amplitude waveform without losing much objective value.  The observed
    signal is the scale authority: this anchor changes gain only, leaving the
    predicted temporal shape and mean intact.  Invalid/padded reference frames
    are excluded; channels with a constant reference are emitted as constant,
    while channels whose prediction has no measurable variation are left
    unchanged because no gain can recover a missing waveform.
    """
    if prediction.dim() != 3 or reference.dim() != 3:
        raise ValueError(
            "prediction and reference must have shape (B, channels, time)")
    if prediction.shape[:2] != reference.shape[:2]:
        raise ValueError(
            "prediction and reference must share batch and channel dimensions")
    if reference_mask is not None and reference_mask.shape != reference.shape:
        raise ValueError("reference_mask must match reference shape")

    # Statistics stay at least float32 even when mixed-precision inference
    # supplies fp16/bfloat16 activations.  Otherwise a large raw baseline or
    # a small channel variance can be quantized before the gain is computed.
    stats_dtype = (
        torch.float64
        if prediction.dtype == torch.float64 or reference.dtype == torch.float64
        else torch.float32
    )
    prediction_stats = prediction.to(
        device=prediction.device, dtype=stats_dtype)
    reference_stats = reference.to(
        device=prediction.device, dtype=stats_dtype)
    valid_reference = torch.isfinite(reference_stats)
    if reference_mask is not None:
        valid_reference = valid_reference & reference_mask.to(
            device=prediction.device, dtype=torch.bool)
    reference_count = valid_reference.sum(dim=-1, keepdim=True)
    reference_denom = reference_count.clamp_min(1).to(stats_dtype)
    safe_reference = torch.where(
        valid_reference, reference_stats, torch.zeros_like(reference_stats))
    reference_mean = safe_reference.sum(dim=-1, keepdim=True) / reference_denom
    reference_centered = torch.where(
        valid_reference, reference_stats - reference_mean,
        torch.zeros_like(reference_stats))
    reference_var = (
        reference_centered.square().sum(dim=-1, keepdim=True)
        / reference_denom)
    reference_std = reference_var.clamp_min(0.0).sqrt()

    valid_prediction = torch.isfinite(prediction_stats)
    prediction_count = valid_prediction.sum(dim=-1, keepdim=True)
    prediction_denom = prediction_count.clamp_min(1).to(stats_dtype)
    safe_prediction = torch.where(
        valid_prediction, prediction_stats,
        torch.zeros_like(prediction_stats))
    prediction_mean = (
        safe_prediction.sum(dim=-1, keepdim=True) / prediction_denom)
    prediction_centered = torch.where(
        valid_prediction, prediction_stats - prediction_mean,
        torch.zeros_like(prediction_stats))
    prediction_var = (
        prediction_centered.square().sum(dim=-1, keepdim=True)
        / prediction_denom)
    prediction_std = prediction_var.clamp_min(0.0).sqrt()

    eps = torch.finfo(stats_dtype).eps
    measurable = (
        (reference_count >= 2)
        & (prediction_count >= 2)
        & (reference_std > eps)
        & (prediction_std > eps))
    constant_reference = (
        (reference_count >= 1)
        & (prediction_count >= 1)
        & (reference_std <= eps))

    gain = reference_std / prediction_std.clamp_min(eps)
    scaled = prediction_centered * gain + prediction_mean
    candidate = torch.where(constant_reference, prediction_mean, scaled)
    result = torch.where(
        measurable | constant_reference, candidate, prediction_stats)
    return result.to(dtype=prediction.dtype)




class ChannelSignalAdapter(nn.Module):
    """Per-channel temporal encoder that keeps the channel axis.

    Each channel is projected by a SHARED temporal convolution (channel-
    count independent weights), producing channel tokens ``(B, C, T', d)``.
    Pooling over channels reproduces the token layout of
    ``GenericSignalAdapter``, so the two adapters are drop-in compatible for
    the latent-dynamics path; the un-pooled tokens additionally enable
    full-signal reconstruction via ``SignalReconstructionHead``.
    """

    def __init__(self, latent_dim: int, kernel_size: int = 8, stride: int = 8):
        super().__init__()
        if latent_dim <= 0 or kernel_size <= 0 or stride <= 0:
            raise ValueError("latent_dim, kernel_size, and stride must be positive")
        self.latent_dim = latent_dim
        self.kernel_size = kernel_size
        self.stride = stride
        self.temporal = nn.Sequential(
            nn.Conv1d(1, latent_dim, kernel_size=kernel_size, stride=stride),
            nn.GELU(),
            nn.GroupNorm(1, latent_dim),
        )

    def _num_frames(self, time_len: int) -> int:
        return (time_len - self.kernel_size) // self.stride + 1

    def forward_channels(self, signal: torch.Tensor) -> torch.Tensor:
        """Tokenize every channel: (B, C, T) -> (B, C, T', d)."""
        if signal.dim() != 3:
            raise ValueError("signal must have shape (B, channels, time)")
        if signal.shape[1] < 1 or signal.shape[2] < self.kernel_size:
            raise ValueError(
                f"signal requires at least one channel and {self.kernel_size} samples")
        B, C, T = signal.shape
        # See GenericSignalAdapter.forward: statistics in fp32, but the conv
        # input must match the weight dtype under DeepSpeed fp16.
        compute = signal.float() if signal.dtype != torch.float32 else signal
        flat = compute.reshape(B * C, 1, T).to(signal.dtype)
        tokens = self.temporal(flat)  # (B*C, d, T')
        T_prime = tokens.shape[-1]
        return tokens.reshape(B, C, T_prime, self.latent_dim)

    def forward(self, signal: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Summary tokens (B, T', d), pooled over channels — same layout as
        ``GenericSignalAdapter`` for the latent path.

        With a validity mask the pool is weighted by each channel's valid
        fraction, so union-aligned padding channels (all-zero) do not dilute
        the token that drives the shared dynamics.
        """
        channel_tokens = self.forward_channels(signal)  # (B, C, T', d)
        if mask is None:
            return channel_tokens.mean(dim=1)
        if mask.dim() != 3 or mask.shape[:2] != signal.shape[:2]:
            raise ValueError(
                "mask must be (B, C, T) matching the signal's channel axis")
        weight = mask.to(dtype=channel_tokens.dtype).mean(dim=-1, keepdim=True)
        denominator = weight.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return (channel_tokens * weight.unsqueeze(-1)).sum(dim=1) / denominator


def _linear_resample(x: torch.Tensor, target_len: int) -> torch.Tensor:
    """Linear resample along the last axis (``align_corners=True``).

    Drop-in equivalent to ``F.interpolate(x, size=target_len, mode="linear",
    align_corners=True)`` -- verified to 2.4e-07 forward and *bit-identical*
    backward -- expressed with indexing and multiplication.

    This exists only as a fallback for accelerators whose ``upsample_linear1d``
    has no backward kernel.  torch_musa 1.3.0 is the known case: forward is
    implemented, backward is not, so training dies with "Could not run
    'aten::upsample_linear1d_backward.grad_input' with arguments from the
    'musa' backend".  Everywhere else the vendor-tuned ``F.interpolate``
    kernel is preferred, which is what :func:`_resample_time` selects.
    """
    time_in = x.shape[-1]
    if target_len == time_in:
        return x
    if target_len == 1:
        return x[..., :1]
    src = torch.arange(target_len, device=x.device, dtype=x.dtype) * (
        (time_in - 1) / (target_len - 1))
    lower = src.floor().long().clamp(0, time_in - 1)
    upper = (lower + 1).clamp(0, time_in - 1)
    frac = (src - lower.to(src.dtype)).to(x.dtype)
    return (x[..., lower] * (1.0 - frac).view(1, 1, -1)
            + x[..., upper] * frac.view(1, 1, -1))


def _portable_resample_required(device_type: str) -> bool:
    """Whether this device needs the hand-rolled resample.

    Only MUSA is known to ship ``upsample_linear1d`` without its backward
    kernel.  Keeping the workaround narrow means every other backend keeps
    the tuned native kernel.
    """
    return device_type == "musa"


def _resample_time(x: torch.Tensor, target_len: int) -> torch.Tensor:
    """Resample the time axis to ``target_len`` on the backend's best path."""
    if x.shape[-1] == target_len:
        return x
    if _portable_resample_required(x.device.type):
        return _linear_resample(x, target_len)
    return F.interpolate(x, size=target_len, mode="linear", align_corners=True)


def _resample_time_variable(
    x: torch.Tensor,
    target_len: int,
    target_lengths: torch.Tensor,
) -> torch.Tensor:
    """Resample each batch row to its own valid length, then right-pad."""
    if x.dim() != 3:
        raise ValueError("x must have shape (B, C, time)")
    if target_len < 1:
        raise ValueError("target_len must be positive")
    if target_lengths.dim() != 1 or target_lengths.shape[0] != x.shape[0]:
        raise ValueError("target_lengths must have shape (B,)")
    if (target_lengths.dtype == torch.bool
            or target_lengths.is_floating_point()
            or target_lengths.is_complex()):
        raise ValueError("target_lengths must contain integer frame counts")

    lengths = target_lengths.to(device=x.device, dtype=torch.long).clamp(
        min=0, max=target_len)
    output_positions = torch.arange(target_len, device=x.device)
    coordinate_dtype = (
        torch.float64 if x.dtype == torch.float64 else torch.float32)
    source_denominator = (lengths - 1).clamp_min(1).to(
        dtype=coordinate_dtype)
    source_positions = (
        output_positions.to(dtype=coordinate_dtype).unsqueeze(0)
        * (x.shape[-1] - 1)
        / source_denominator.unsqueeze(1))
    lower = source_positions.floor().to(dtype=torch.long).clamp(
        max=x.shape[-1] - 1)
    upper = (lower + 1).clamp(max=x.shape[-1] - 1)
    weight = (source_positions - lower.to(dtype=coordinate_dtype)).to(
        dtype=x.dtype).unsqueeze(1)
    lower_values = x.gather(
        2, lower.unsqueeze(1).expand(-1, x.shape[1], -1))
    upper_values = x.gather(
        2, upper.unsqueeze(1).expand(-1, x.shape[1], -1))
    output = lower_values + (upper_values - lower_values) * weight
    valid = output_positions.unsqueeze(0) < lengths.unsqueeze(1)
    return output.masked_fill(~valid.unsqueeze(1), 0)


class SignalReconstructionHead(nn.Module):
    """Generative decoder: evolved latent (+ channel identity) -> signal.

    The head deliberately does **not** receive the encoder's channel tokens.
    Readout over ``channel_tokens + z_t`` passes the current window through a
    linear map into the prediction of the next window, which admits a lag-copy
    solution: the model scores well by emitting a gain-matched copy of its own
    input while the latent dynamics contribute nothing.  With the tokens
    removed the waveform must be synthesised from the latent, so reconstruction
    gradients carry real information about the dynamics.

    Layout: channel-count independent, channel-preserving, and **mode
    factored**::

        signal[b, c, t] = sum_k gain[b, k] * channel_embedding[c, k] * time_basis[t, k]
                          + channel_bias[c] + time_bias[t] + output_bias

    ``gain`` is produced by a FiLM head from the evolved latent, so the
    waveform is synthesised from the latent alone, while the ``(channel, mode)``
    embedding gives every channel its own temporal shape ("channel identity
    x latent coefficients x shared temporal modes").  This is what makes
    per-channel reconstruction supervision meaningful: an additive-only
    channel term would force every channel onto one shared waveform up to a
    constant, which no per-channel correlation objective can resolve.

    Frames are interpolated to the raw sampling grid.  Cost is
    O(B * K * (C + T')) for the factorised evaluation, with K modes
    (``num_modes``, default ``num_time_basis``), and no (B, C, T', d) tensor is
    materialised.
    """

    def __init__(
        self,
        latent_dim: int,
        max_channels: int = 2048,
        num_time_basis: int = 64,
        hidden_dim: int = 128,
        num_modes: Optional[int] = None,
    ):
        super().__init__()
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive")
        if max_channels <= 0:
            raise ValueError("max_channels must be positive")
        if num_time_basis <= 0:
            raise ValueError("num_time_basis must be positive")
        if num_modes is not None and num_modes <= 0:
            raise ValueError("num_modes must be positive")
        self.latent_dim = latent_dim
        self.max_channels = max_channels
        self.num_time_basis = num_time_basis
        self.num_modes = int(num_modes or num_time_basis)
        # Mode-factorised init: with K modes, var(channel * basis * gain) is
        # K * s_E^2 * s_B^2 * var(gain); K^-1/4 on each factor keeps the
        # initial waveform O(1) for a unit-variance latent (a vanishing start
        # would leave the head scaling up for most of training).
        mode_scale = float(self.num_modes) ** -0.25
        self.channel_embedding = nn.Parameter(
            torch.randn(max_channels, self.num_modes) * mode_scale)
        self.temporal_basis = nn.Parameter(
            torch.randn(num_time_basis, self.num_modes) * mode_scale)
        self.modulation = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.num_modes),
        )
        self.channel_bias = nn.Parameter(torch.zeros(max_channels))
        self.time_bias = nn.Parameter(torch.zeros(num_time_basis))
        self.output_bias = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        latent: torch.Tensor,
        num_channels: int,
        target_time_len: int,
        target_time_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode signals, optionally resampling each batch row independently."""
        if latent.dim() != 2:
            raise ValueError("latent must have shape (B, d)")
        if latent.shape[-1] != self.latent_dim:
            raise ValueError(
                f"latent dim {latent.shape[-1]} does not match head "
                f"latent_dim {self.latent_dim}")
        if not 0 < num_channels <= self.max_channels:
            raise ValueError(
                f"num_channels {num_channels} outside head capacity "
                f"1..{self.max_channels}")
        if target_time_len < 1:
            raise ValueError("target_time_len must be positive")

        gain = self.modulation(latent)                          # (B, K)
        channels = self.channel_embedding[:num_channels]         # (C, K)
        basis = self.temporal_basis                              # (T', K)
        frames = torch.einsum("bk,ck,tk->bct", gain, channels, basis)
        frames = frames + self.channel_bias[:num_channels].view(1, -1, 1)
        frames = frames + self.time_bias.view(1, 1, -1) + self.output_bias
        if target_time_lengths is not None:
            return _resample_time_variable(
                frames, target_time_len, target_time_lengths)
        if target_time_len == self.num_time_basis:
            return frames
        return _resample_time(frames, target_time_len)


class CausalTemporalSignalConv(nn.Module):
    """Apply one shared, channel-wise causal three-tap temporal filter."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=3, bias=True)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[0, 0, -1] = 1.0
            self.conv.bias.zero_()

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        if signal.dim() != 3 or any(size < 1 for size in signal.shape):
            raise ValueError("signal must have shape (B, C, T) with positive dimensions")
        batch, channels, time = signal.shape
        flattened = signal.reshape(batch * channels, 1, time)
        padded = F.pad(flattened, (2, 0))
        return self.conv(padded).reshape(batch, channels, time)
