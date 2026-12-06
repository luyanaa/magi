"""
Brain MoE-PINN: Multi-Attractor Neural Dynamics Model

A ~1.2B parameter Mixture-of-Experts Physics-Informed Neural Network
for modeling brain neural dynamics with GENERIC (General Equation for
Non-Equilibrium Reversible-Irreversible Coupling) dynamics constraints.

Architecture (Revised 2026-05-18):
- Tri-modality encoders: Magi EEG (8L×512d BERT-medium) + NeuroSTORM fMRI (frozen SWM) + MEG (BERT-medium, shared backbone)
- Hub Token fusion for cross-modal representation
- Slow Manifold Projector (256×1024) + Learned Latent HRF Bridge
- VelocityBrain GENERIC-inspired dynamics core (irreversible Δz prediction, d=1024)
- MoE: 8 Shared experts (always-on, ~420M baseline dynamics) + 6 Routed experts (Top-3, τ curriculum)
- Routing temperature curriculum (τ: 2.0→0.7) via PoissonSSMRouter
- Multi-Time-Scale KDA for memory hierarchies
- KDA-based decoders (Kimi Delta Attention from fla library)
- Counterfactual Tree Search for imagination/action planning
- Active Inference with Value Function, Efference Copy, Smith Predictor, Precision Gate

Reference: Brain MoE-PINN Training Plan (kilo plan: 1778463235296-neon-cabin.md)
"""

from .encoders.eeg_encoder import EEGEncoderWrapper, EEGProjection
from .encoders.fmri_encoder import NeuroSTORMEncoder, BrainLMEncoder, create_fmri_encoder
from .encoders.meg_encoder import MEGEncoderWrapper, MEGProjection
from .encoders.hub_fusion import HubTokenFusion, CrossModalAdapter
from .core.velocity_brain import VelocityBrain, MultiTimeScaleKDA, as_step_dt
from .core.stochastic_transition import LowRankDiffusionHead
from .core.stochastic_kda import SpectralStochasticKDA
from .core.spectral_bridge import OrthonormalLatentBridge
from .physics.stochastic_process import sample_low_rank_transition
from .runtime.device_utils import autocast_context, safe_epsilon
from .core.moe import (
    MoEVelocityField,
    MoEGenericVelocityField,
    PoissonRouter,
    WorkingMemoryRouter,
    ExpertNetwork,
)
from .core.emission import SensorEmission
from .core.observation_adapters import (
    GenericSignalAdapter,
    ChannelSignalAdapter,
    SignalReconstructionHead,
    CausalTemporalSignalConv,
    preserve_signal_scale,
)
from .encoders.hub_fusion import HubTokenFusion, CrossModalAdapter, SlowManifoldProjector, LatentHRFBridge
from .core.hebbian_memory import (
    HebbianAssociativeMemory,
    HippocampalIndex,
)
from .core.counterfactual_search import (
    CounterfactualTreeSearch,
    ImaginationSampler,
    LatentPerturbation,
)
from .core.active_inference import (
    ValueFunction,
    EfferenceCopy,
    SmithPredictor,
    PrecisionGate,
    ClosedLoopFeedback,
    ActiveInferenceController,
)
from .decoder import (
    AssimilationConfig,
    CausalAssimilationAdapter,
    CausalHuberDecomposer,
    CausalPCAChart,
    EquivariantTargetOptoKernel,
    IndependentGaussianDecoder,
    LowRankColoredDecoder,
    ObservationDistribution,
    PCAInverseDecoder,
    RealizationState,
    RidgeLinearDecoder,
    SlowFastLinearMacro,
    StatefulCalciumDecoder,
)
from .training.losses import TotalLoss
from .training.training_phases import LossWeights
from .data.data_loader import (
    EEGDataset,
    fMRIDataset,
    PairedBrainDataset,
    create_brain_dataloaders,
)
import torch
import torch.nn.functional as F
import torch.nn as nn
from typing import Any, Optional, Dict, List
import math
from .config import (
    ExperimentConfig,
    SUPPORTED_MODALITIES,
    SUPPORTED_SPECIES,
    load_experiment_config,
)

__version__ = "0.3.1"

__all__ = [
    "BrainMoEPINN",
    "BrainMoEPINNConfig",
    # Encoders
    "EEGEncoderWrapper",
    "EEGProjection",
    "NeuroSTORMEncoder",
    "BrainLMEncoder",
    "create_fmri_encoder",
    "MEGEncoderWrapper",
    "MEGProjection",
    # Fusion
    "HubTokenFusion",
    "CrossModalAdapter",
    "GenericSignalAdapter",
    "ChannelSignalAdapter",
    "SignalReconstructionHead",
    "ExperimentConfig",
    "load_experiment_config",
    "SUPPORTED_SPECIES",
    "SUPPORTED_MODALITIES",
    # Core
    "VelocityBrain",
    "MultiTimeScaleKDA",
    "PoissonRouter",
    "MoEVelocityField",
    "MoEGenericVelocityField",
    "WorkingMemoryRouter",
    "ExpertNetwork",
    # Memory
    "HebbianAssociativeMemory",
    "HippocampalIndex",
    # Counterfactual Search
    "CounterfactualTreeSearch",
    "ImaginationSampler",
    "LatentPerturbation",
    # Active Inference
    "ValueFunction",
    "EfferenceCopy",
    "SmithPredictor",
    "PrecisionGate",
    "ClosedLoopFeedback",
    "ActiveInferenceController",
    # Decoders (MAGI-D)
    "RealizationState",
    "ObservationDistribution",
    "CausalPCAChart",
    "CausalHuberDecomposer",
    "SlowFastLinearMacro",
    "EquivariantTargetOptoKernel",
    "PCAInverseDecoder",
    "RidgeLinearDecoder",
    "IndependentGaussianDecoder",
    "LowRankColoredDecoder",
    "StatefulCalciumDecoder",
    "AssimilationConfig",
    "CausalAssimilationAdapter",
    # Utils
    "TotalLoss",
    "EEGDataset",
    "fMRIDataset",
    "PairedBrainDataset",
    "create_brain_dataloaders",
]


class BrainMoEPINN(nn.Module):
    """..."""

    def __init__(
        self,
        eeg_channels: int = 19,
        fmri_regions: int = 400,
        meg_channels: int = 306,
        latent_dim: int = 1024,
        latent_dt: Optional[float] = None,
        noise_mode: str = "off",
        control_gating: bool = True,
        use_neurostorm: bool = True,
        use_kda_decoder: bool = True,
        use_active_inference: bool = True,
        active_inference_step: float = 0.1,
        use_mamba2: bool = False,
        mamba2_kwargs: Optional[Dict] = None,
        tau_delay: float = 0.5,
        use_torch_compile: bool = False,
        freeze_encoders_epochs: int = 1,
        use_deep_experts: bool = False,
        shared_depth: int = 50,
        routed_depth: int = 14,
        use_meg: bool = False,
        use_imagination: bool = False,
        use_generic_moe: bool = False,
        use_moe: bool = True,
        perturbation_dim: Optional[int] = None,
        eeg_backend: str = "v1",
        use_magi_v2: bool = False,
        eeg_hidden_dim: int = 1024,
        eeg_num_layers: int = 24,
        use_channel_type_embed: bool = True,
        max_channels: int = 256,
        ecog_amplitude_scale: float = 20.0,
        moe_num_shared: int = 8,
        moe_num_routed: int = 6,
        moe_top_k: int = 3,
        poisson_rank: int = 64,
        latent_velocity_scale: float = 0.1,
        species: str = "human",
        species_vocab: Optional[List[str]] = None,
        use_species_conditioning: bool = False,
        use_sensor_emission: bool = False,
        sensor_specs: Optional[Dict[str, object]] = None,
        generic_observation_only: bool = False,
        scale_anchor: str = "off",
        initial_context_length: int = 256,
        max_context_length: int = 1024,
        context_expansion_steps: int = 10000,
        transition_mode: str = "ode",
        spectral_transition_mode: str = "off",
        spectral_dim: int = 14,
        spectral_decay: float = 0.7,
        diffusion_rank: Optional[int] = None,
        diffusion_floor: float = 1e-4,
        diffusion_scale: float = 1e-2,
        stochastic_samples: int = 4,
        observation_decoder_mode: str = "segments",
    ):
        super().__init__()
        self.latent_dim = latent_dim
        if latent_dt is not None and latent_dt <= 0:
            raise ValueError("latent_dt must be positive")
        self.latent_dt = latent_dt
        self._nominal_rate_hz = (1.0 / float(latent_dt)) if latent_dt else 1.0
        self.integration_dt = (
            float(latent_dt) if latent_dt is not None else 1.0)
        if noise_mode not in ("off", "rollout", "train", "always"):
            raise ValueError("noise_mode must be off|rollout|train|always")
        self.noise_mode = noise_mode
        if transition_mode not in ("ode", "sde"):
            raise ValueError("transition_mode must be 'ode' or 'sde'")
        if transition_mode == "sde" and noise_mode != "off":
            raise ValueError("SDE transitions require noise_mode='off'")
        if spectral_transition_mode not in ("off", "stochastic_kda"):
            raise ValueError(
                "spectral_transition_mode must be off|stochastic_kda")
        if (spectral_transition_mode == "stochastic_kda"
                and transition_mode != "sde"):
            raise ValueError("stochastic_kda requires transition_mode='sde'")
        if (spectral_transition_mode == "stochastic_kda"
                and (not isinstance(spectral_dim, int)
                     or isinstance(spectral_dim, bool)
                     or not 1 <= spectral_dim <= min(latent_dim, 64))):
            raise ValueError(
                "spectral_dim must be in 1..min(latent_dim, 64)")
        if not math.isfinite(spectral_decay) or spectral_decay < 0:
            raise ValueError(
                "spectral_decay must be finite and non-negative")
        if scale_anchor not in ("off", "context"):
            raise ValueError("scale_anchor must be 'off' or 'context'")
        self.scale_anchor = scale_anchor
        if observation_decoder_mode not in {
                "endpoint", "segments", "causal_path"}:
            raise ValueError(
                "observation_decoder_mode must be endpoint|segments|causal_path")
        diffusion_rank = (
            min(16, latent_dim) if diffusion_rank is None
            else int(diffusion_rank))
        if not 0 < diffusion_rank <= latent_dim:
            raise ValueError("diffusion_rank must be in 1..latent_dim")
        if not math.isfinite(diffusion_floor) or diffusion_floor <= 0:
            raise ValueError("diffusion_floor must be finite and positive")
        if not math.isfinite(diffusion_scale) or diffusion_scale < 0:
            raise ValueError(
                "diffusion_scale must be finite and non-negative")
        if stochastic_samples < 2:
            raise ValueError("stochastic_samples must be at least 2")
        self.transition_mode = transition_mode
        self.spectral_transition_mode = spectral_transition_mode
        self.spectral_dim = int(spectral_dim)
        self.spectral_decay = float(spectral_decay)
        self.diffusion_rank = int(diffusion_rank)
        self.diffusion_floor = float(diffusion_floor)
        self.diffusion_scale = float(diffusion_scale)
        self.stochastic_samples = int(stochastic_samples)
        self.control_gating = bool(control_gating)
        self.use_kda_decoder = use_kda_decoder
        self.use_active_inference = use_active_inference
        self.active_inference_step = float(active_inference_step)
        self.use_meg = use_meg
        self.use_imagination = use_imagination
        self.use_generic_moe = use_generic_moe
        self.use_moe = bool(use_moe)
        self.perturbation_dim = perturbation_dim
        self.eeg_backend = "v2" if use_magi_v2 else eeg_backend
        self.use_channel_type_embed = use_channel_type_embed
        self.moe_num_shared = moe_num_shared
        self.moe_num_routed = moe_num_routed
        self.moe_top_k = moe_top_k
        self.poisson_rank = int(poisson_rank)
        self.species = species
        self.species_vocab = tuple(species_vocab or SUPPORTED_SPECIES)
        self.use_species_conditioning = use_species_conditioning
        if self.eeg_backend not in {"v1", "v2"}:
            raise ValueError("eeg_backend must be 'v1' or 'v2'")
        if self.moe_num_shared <= 0 or self.moe_num_routed < 0:
            raise ValueError("MoE expert counts are invalid")
        if self.moe_top_k <= 0:
            raise ValueError("moe_top_k must be positive")
        if self.poisson_rank <= 0 or self.poisson_rank % 2:
            raise ValueError("poisson_rank must be a positive even integer")
        if self.species not in self.species_vocab:
            raise ValueError("species must be present in species_vocab")
        if initial_context_length <= 0 or max_context_length < initial_context_length:
            raise ValueError("invalid context length bounds")
        if context_expansion_steps <= 0:
            raise ValueError("context_expansion_steps must be positive")
        self.initial_context_length = initial_context_length
        self.max_context_length = max_context_length
        self.context_expansion_steps = context_expansion_steps
        self._current_context_length = initial_context_length
        self.use_sensor_emission = bool(use_sensor_emission)
        self.sensor_specs = dict(sensor_specs or {})
        self.generic_observation_only = generic_observation_only
        self.observation_decoder_mode = observation_decoder_mode
        if generic_observation_only:
            self.eeg_encoder = None
            self.fmri_encoder = None
            self.fmri_projection = None
            self.meg_encoder = None
            self.meg_projection = None
            num_modalities = 2
        else:
            raise RuntimeError(
                "Legacy human EEG/fMRI modality decoders were removed in MAGI-D; "
                "use decoder.* modules or generic_observation_only=True."
            )
            if use_mamba2:
                eeg_kwargs["use_mamba2"] = True
                if mamba2_kwargs:
                    eeg_kwargs.update({
                        "mamba2_layers": mamba2_kwargs.get("eeg_layers", 4),
                        "mamba2_chunk_size": mamba2_kwargs.get("chunk_size", 256),
                        "mamba2_backend": mamba2_kwargs.get("backend", "triton"),
                    })

            if self.eeg_backend == "v2":
                from .encoders.eeg_encoder_v2 import EEGEncoderWrapperV2
                self.eeg_encoder = EEGEncoderWrapperV2(
                    hidden_dim=eeg_hidden_dim,
                    output_dim=latent_dim,
                    num_layers=eeg_num_layers,
                    freeze_encoder=True,
                    freeze_epochs=freeze_encoders_epochs,
                    max_channels=max(max_channels, eeg_channels),
                    ecog_amplitude_scale=ecog_amplitude_scale,
                    use_channel_type_embed=use_channel_type_embed,
                    mamba2_layers=eeg_kwargs.get("mamba2_layers", 4),
                    mamba2_chunk_size=eeg_kwargs.get("mamba2_chunk_size", 256),
                    mamba2_backend=eeg_kwargs.get("mamba2_backend", "triton"),
                )
            else:
                self.eeg_encoder = EEGEncoderWrapper(
                    hidden_dim=512,
                    num_layers=8,
                    num_heads=8,
                    output_dim=latent_dim,
                    freeze_encoder=True,
                    **eeg_kwargs,
                )

            fmri_kwargs = {
                "input_mode": "roi",
                "roi_dim": fmri_regions,
            }
            if use_mamba2:
                fmri_kwargs["use_mamba2"] = True
                if mamba2_kwargs:
                    fmri_kwargs["mamba2_kwargs"] = {
                        "expand": mamba2_kwargs.get("fmri_expand", 2),
                        "chunk_size": mamba2_kwargs.get("chunk_size", 256),
                        "backend": mamba2_kwargs.get("backend", "triton"),
                    }

            if use_neurostorm:
                self.fmri_encoder = create_fmri_encoder(
                    encoder_type="neurostorm",
                    **fmri_kwargs,
                )
            else:
                self.fmri_encoder = create_fmri_encoder(
                    encoder_type="brainlm",
                    num_regions=fmri_regions,
                )

            self.fmri_projection = nn.Sequential(
                nn.Linear(self.fmri_encoder.output_dim, latent_dim),
                nn.GELU(),
                nn.LayerNorm(latent_dim),
            )

            # Optional MEG branch (shares BERT-medium backbone with EEG)
            if use_meg:
                self.meg_encoder = MEGEncoderWrapper(
                    num_channels=meg_channels,
                    hidden_dim=512,
                    output_dim=latent_dim,
                    num_layers=8,
                    num_heads=8,
                )
                self.meg_projection = MEGProjection(
                    input_dim=512,
                    output_dim=latent_dim,
                )
                num_modalities = 3
            else:
                self.meg_encoder = None
                self.meg_projection = None
                num_modalities = 2

        self.hub_fusion = HubTokenFusion(
            hidden_dim=latent_dim,
            num_heads=8,
            dropout=0.1,
            num_modalities=num_modalities,
        )
        if self.use_species_conditioning:
            self.species_embedding = nn.Embedding(len(self.species_vocab), latent_dim)
            self.species_film = nn.Sequential(
                nn.LayerNorm(latent_dim),
                nn.Linear(latent_dim, 2 * latent_dim),
            )
        else:
            self.species_embedding = None
            self.species_film = None
        self.generic_signal_adapters = nn.ModuleDict({
            modality: GenericSignalAdapter(latent_dim)
            for modality in SUPPORTED_MODALITIES
        })
        # Channel-preserving encoders + shared reconstruction head power
        # full-signal reconstruction for arbitrary modalities (calcium,
        # voltage, widefield, ...) via forward_modalities(reconstruct=True).
        self.generic_channel_adapters = nn.ModuleDict({
            modality: ChannelSignalAdapter(latent_dim)
            for modality in SUPPORTED_MODALITIES
        })
        self.signal_recon_head = SignalReconstructionHead(latent_dim)
        # Opt-in observation-channel model for calcium (Hill saturation +
        # indicator low-pass). It models the *measurement*, not the dynamics,
        # and exposes its fitted per-channel time constants for reporting.
        # One observation-channel model per modality, built from the species
        # profile's sensor spec. A ladder stage runs one species per model, so
        # a worm FRET channel and a zebrafish GCaMP channel never share these
        # kinetics -- the isolation is structural, not a runtime check.
        self.sensor_emissions = nn.ModuleDict()
        if self.use_sensor_emission:
            for _modality, _spec in self.sensor_specs.items():
                if not getattr(_spec, "dynamics_valid", True):
                    continue
                # Electrical modalities have no fluorescent/vascular reporter
                # to emulate (their own encoder/decoder carries the physics);
                # only optical and haemodynamic channels get an emission.
                _family = getattr(getattr(_spec, "reporter", None), "family", "")
                if _family == "electrical":
                    continue
                self.sensor_emissions[_modality] = SensorEmission(
                    max_channels=self.signal_recon_head.max_channels,
                    spec=_spec,
                    dt_default_s=1.0 / float(self._nominal_rate_hz or 1.0))
        self.generic_modality_embedding = nn.Embedding(
            len(SUPPORTED_MODALITIES), latent_dim)

        self.slow_projector = SlowManifoldProjector(
            latent_dim=latent_dim,
            slow_dim=256,
        )

        self.latent_hrf = LatentHRFBridge(
            slow_dim=256,
            hr_length=32,
            use_subject_conditioning=True,
        )

        self.moe_velocity = None
        if self.use_moe:
            if use_generic_moe:
                self.moe_velocity = MoEGenericVelocityField(
                    hidden_dim=latent_dim,
                    num_shared=moe_num_shared,
                    num_routed=moe_num_routed,
                    top_k=moe_top_k,
                    use_deep_bias=use_deep_experts,
                    shared_depth=shared_depth,
                    routed_depth=routed_depth,
                )
            else:
                self.moe_velocity = MoEVelocityField(
                    hidden_dim=latent_dim,
                    num_shared=moe_num_shared,
                    num_routed=moe_num_routed,
                    top_k=moe_top_k,
                    use_deep_experts=use_deep_experts,
                    shared_depth=shared_depth,
                    routed_depth=routed_depth,
                )

        self.velocity_brain = VelocityBrain(
            hidden_dim=latent_dim,
            apply_degeneracy_projection=True,
            use_lowrank_poisson=True,
            poisson_rank=self.poisson_rank,
            perturbation_dim=perturbation_dim,
            control_gating=self.control_gating,
            latent_dt=self.latent_dt,
            velocity_scale=latent_velocity_scale,
        )


        if generic_observation_only:
            self.decoder_router = None
        else:
            raise RuntimeError(
                "Legacy human EEG/fMRI modality decoders were removed in MAGI-D; "
                "use decoder.* modules or generic_observation_only=True."
            )

        if use_imagination:
            self.counterfactual_search = CounterfactualTreeSearch(
                latent_dim=latent_dim,
                num_goals=2,
                num_exploration=1,
                rollout_steps=3,
                branch_factor=4,
            )
            self.imagination_sampler = ImaginationSampler(latent_dim=latent_dim)
        else:
            self.counterfactual_search = None
            self.imagination_sampler = None
        if self.counterfactual_search is not None:
            self.counterfactual_search.rollout.set_velocity_net(
                self.velocity_brain)

        if use_active_inference:
            # One tree search shared with the controller, and the controller's
            # value function reuses the velocity field's potentials so EFE and
            # the dynamics score the same landscape.
            self.active_inference = ActiveInferenceController(
                latent_dim=latent_dim,
                use_counterfactual=use_imagination,
                use_feedback=True,
                tau_delay=tau_delay,
                energy_entropy_net=self.velocity_brain.energy_entropy,
                counterfactual_search=self.counterfactual_search,
            )
            if self.active_inference.cfts is not None:
                self.active_inference.cfts.rollout.set_velocity_net(
                    self.velocity_brain)


        self.hebbian_memory = HebbianAssociativeMemory(
            hidden_dim=latent_dim,
            memory_dim=512,
        )

        self.kda_state_history = None
        self.max_history = 100
        self._replay_buffer = []
        self.total_loss = TotalLoss(loss_weights=LossWeights())
        # Keep the default ODE module graph and parameter set unchanged. This
        # also avoids unused trainable diffusion parameters under DDP.
        self.transition_diffusion = (
            LowRankDiffusionHead(
                latent_dim=latent_dim,
                rank=self.diffusion_rank,
                control_dim=perturbation_dim,
                floor=self.diffusion_floor,
                scale=self.diffusion_scale,
            )
            if transition_mode == "sde" else None
        )
        self.spectral_bridge = None
        self.spectral_transition = None
        if spectral_transition_mode == "stochastic_kda":
            self.spectral_bridge = OrthonormalLatentBridge(
                latent_dim=latent_dim, spectral_dim=spectral_dim)
            self.spectral_transition = SpectralStochasticKDA(
                decay=[self.spectral_decay] * self.spectral_dim)

        if use_torch_compile and hasattr(torch, "compile"):
            if self.moe_velocity is not None:
                self.moe_velocity = torch.compile(
                    self.moe_velocity,
                    mode="reduce-overhead",
                    fullgraph=False,
                )
            if self.eeg_encoder is not None:
                self.eeg_encoder = torch.compile(
                    self.eeg_encoder,
                    mode="reduce-overhead",
                    fullgraph=False,
                )
            if use_meg and self.meg_encoder is not None:
                self.meg_encoder = torch.compile(
                    self.meg_encoder,
                    mode="reduce-overhead",
                    fullgraph=False,
                )
        self.signal_path_temporal_conv = (
            CausalTemporalSignalConv()
            if observation_decoder_mode == "causal_path" else nn.Identity()
        )
    def _resolve_species_ids(
        self,
        batch_size: int,
        device: torch.device,
        species_ids: Optional[torch.Tensor] = None,
        species_names=None,
    ) -> torch.Tensor:
        if species_ids is not None:
            ids = torch.as_tensor(species_ids, device=device, dtype=torch.long)
            if ids.dim() == 0:
                ids = ids.expand(batch_size)
            if ids.shape != (batch_size,):
                raise ValueError("species_ids must have shape (B,)")
            if (ids < 0).any() or (ids >= len(self.species_vocab)).any():
                raise ValueError("species_ids contains an unknown species index")
            return ids

        if species_names is None:
            names = [self.species] * batch_size
        elif isinstance(species_names, str):
            names = [species_names] * batch_size
        else:
            names = list(species_names)
            if len(names) != batch_size:
                raise ValueError("species_names must contain one name per batch row")
        try:
            return torch.tensor(
                [self.species_vocab.index(name) for name in names],
                dtype=torch.long,
                device=device,
            )
        except ValueError as exc:
            raise ValueError(f"unknown species in {names}") from exc

    def _apply_species_conditioning(
        self,
        z: torch.Tensor,
        species_ids: Optional[torch.Tensor],
        species_names=None,
    ) -> torch.Tensor:
        if self.species_embedding is None:
            return z
        ids = self._resolve_species_ids(
            z.shape[0], z.device, species_ids=species_ids, species_names=species_names)
        scale, shift = self.species_film(self.species_embedding(ids)).chunk(2, dim=-1)
        return z * (1.0 + 0.1 * torch.tanh(scale)) + 0.1 * shift

    def latent_step_dt(self, dt, reference: torch.Tensor) -> torch.Tensor:
        """Broadcastable physical step duration for ``z <- z + dt * delta_z``.

        ``dt=None`` keeps the module default (``integration_dt``); a scalar or
        per-sample tensor makes the step's *physical* duration explicit, which
        is what the MT-KDA/OU time constants and the reported physical
        durations must agree with.
        """
        if dt is None:
            return self.integration_dt
        return as_step_dt(dt, reference.shape[0], reference.device,
                          reference.dtype)

    def _latent_step(
        self,
        z: torch.Tensor,
        perturbation: Optional[torch.Tensor] = None,
        apply_noise: bool = False,
        step_index: int = 0,
        noise_state: Optional[torch.Tensor] = None,
        dt=None,
    ) -> Dict[str, torch.Tensor]:
        if perturbation is not None and perturbation.dim() == 3:
            k = min(step_index, perturbation.shape[1] - 1)
            perturbation = perturbation[:, k]
        vb_out = self.velocity_brain(
            z, perturbation=perturbation, apply_noise=apply_noise,
            noise_state=noise_state, dt=dt)
        generic_delta_z = vb_out["delta_z"]

        routing_metrics = {}
        if self.moe_velocity is None:
            delta_z = generic_delta_z
            constraint_residual = (
                vb_out["L_grad_S"].square().sum(dim=-1).mean()
                + vb_out["M_grad_E"].square().sum(dim=-1).mean())
            grassmannian_loss = torch.zeros(
                (), dtype=z.dtype, device=z.device)
        elif self.use_generic_moe:
            moe_out = self.moe_velocity(
                z,
                grad_E=vb_out["grad_E"],
                grad_S=vb_out["grad_S"],
                L_base=vb_out["L_z"],
                M_base=vb_out["M_diag"],
            )
            expert_poisson = torch.bmm(
                moe_out["delta_L"], vb_out["grad_E"].unsqueeze(-1)
            ).squeeze(-1)
            expert_mobility_diag = moe_out["delta_M_diag_action"]
            expert_mobility_lr = torch.bmm(
                moe_out["delta_M_lowrank"],
                vb_out["grad_S"].unsqueeze(-1),
            ).squeeze(-1)
            delta_z = (
                generic_delta_z
                + expert_poisson
                + expert_mobility_diag
                + expert_mobility_lr
                + moe_out["velocity_bias"])
            constraint_residual = moe_out.get(
                "generic_constraint_residual",
                torch.zeros((), dtype=z.dtype, device=z.device))
            routing_metrics = moe_out["routing_metrics"]
            grassmannian_loss = moe_out.get(
                "grassmannian_loss",
                torch.zeros((), dtype=z.dtype, device=z.device))
        else:
            moe_out = self.moe_velocity(z)
            delta_z = generic_delta_z + moe_out["velocity"]
            constraint_residual = (
                vb_out["L_grad_S"].square().sum(dim=-1).mean()
                + vb_out["M_grad_E"].square().sum(dim=-1).mean())
            routing_metrics = moe_out["routing_metrics"]
            grassmannian_loss = moe_out.get(
                "grassmannian_loss",
                torch.zeros((), dtype=z.dtype, device=z.device))

            # Scope diagnostic.  The cheap MoE adds an unconstrained velocity
            # *after* the degeneracy projections, so with this path the total
            # field is not GENERIC even though the backbone is.  Quantify that
            # instead of leaving it implicit: how much of the applied velocity
            # comes from the unstructured experts, and how strongly that part
            # is aligned with grad_E (i.e. how much it changes the learned
            # energy potential, which is exactly what the structure is
            # supposed to control).
            grad_E = vb_out["grad_E"]
            with torch.no_grad():
                expert_velocity = moe_out["velocity"]
                expert_norm = expert_velocity.norm(dim=-1)
                backbone_norm = generic_delta_z.norm(dim=-1)
                total_norm = (expert_norm + backbone_norm).clamp_min(
                    safe_epsilon(expert_norm, 1e-12))
                routing_metrics["moe_velocity_share"] = float(
                    (expert_norm / total_norm).mean())
                alignment = (expert_velocity * grad_E).sum(dim=-1).abs() / (
                    expert_norm * grad_E.norm(dim=-1)).clamp_min(
                        safe_epsilon(expert_norm, 1e-12))
                routing_metrics["moe_energy_alignment"] = float(
                    alignment.mean())

        return {
            "vb_out": vb_out,
            "generic_delta_z": generic_delta_z,
            "delta_z": delta_z,
            "control": perturbation,
            "noise_state": vb_out.get("new_noise_state"),
            "moe_routing": routing_metrics,
            "grad_E": vb_out["grad_E"],
            "grad_S": vb_out["grad_S"],
            "E": vb_out.get("E"),
            "S": vb_out.get("S"),
            "L_z": vb_out["L_z"],
            "M_diag": vb_out["M_diag"],
            "generic_constraint_residual": constraint_residual,
            "grassmannian_loss": grassmannian_loss,
        }

    def _advance_latent(
        self,
        z: torch.Tensor,
        drift: torch.Tensor,
        dt,
        *,
        control: Optional[torch.Tensor] = None,
        sample_transition: bool = False,
        extra_increment: Optional[torch.Tensor] = None,
        spectral_basis: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Advance one latent window with the configured transition law."""
        step_dt = self.latent_step_dt(dt, z)
        transition_mean = z + step_dt * drift
        if extra_increment is not None:
            transition_mean = transition_mean + extra_increment

        if self.transition_mode == "ode":
            if sample_transition:
                raise ValueError(
                    "sample_transition requires transition_mode='sde'")
            return {
                "z_next": transition_mean,
                "transition_mean": transition_mean,
                "factor": None,
                "diagonal_std": None,
            }

        if self.transition_diffusion is None:
            raise RuntimeError("SDE transition head was not initialized")
        factor, diagonal_std = self.transition_diffusion(z, control)
        if self.spectral_transition_mode == "stochastic_kda":
            if self.spectral_bridge is None or self.spectral_transition is None:
                raise RuntimeError("spectral KDA transition was not initialized")
            work_dtype = (
                torch.float32
                if z.dtype in (torch.float16, torch.bfloat16) else z.dtype)
            with autocast_context(z.device, enabled=False):
                z_work = z.to(dtype=work_dtype)
                drift_work = drift.to(dtype=work_dtype)
                step_dt_work = torch.as_tensor(
                    step_dt, device=z.device, dtype=work_dtype)
                base_mean = z_work + step_dt_work * drift_work
                effective_drift = drift_work
                if extra_increment is not None:
                    increment_work = extra_increment.to(dtype=work_dtype)
                    base_mean = base_mean + increment_work
                    effective_drift = (
                        effective_drift + increment_work / step_dt_work)

                basis = (
                    self.spectral_bridge.orthonormal_basis()
                    if spectral_basis is None else spectral_basis)
                basis = basis.to(device=z.device, dtype=work_dtype)
                spectral_state = self.spectral_bridge.project(z_work, basis)
                spectral_drift = self.spectral_bridge.project(effective_drift, basis)

                projected_factor = torch.einsum(
                    "kd,bdr->bkr", basis, factor.to(dtype=work_dtype))
                projected_diagonal_factor = (
                    basis.unsqueeze(0)
                    * diagonal_std.to(dtype=work_dtype).unsqueeze(1))
                # Keep a PSD factor instead of requiring a strict-PD
                # Cholesky; projection can be rank-deficient or ill-conditioned.
                covariance_factor = torch.cat(
                    (projected_factor, projected_diagonal_factor), dim=2)
                spectral_result = self.spectral_transition(
                    spectral_state,
                    step_dt_work,
                    drift=spectral_drift,
                    factor=covariance_factor,
                    diag_std=torch.zeros_like(spectral_state),
                    sample=sample_transition,
                )
                # Only the bridge receives the KDA correction; the orthogonal
                # complement remains at the deterministic Euler base mean.
                base_spectral_mean = self.spectral_bridge.project(base_mean, basis)
                z_next = base_mean + self.spectral_bridge.lift(
                    spectral_result["z_next"] - base_spectral_mean, basis)
                transition_mean = base_mean + self.spectral_bridge.lift(
                    spectral_result["transition_mean"] - base_spectral_mean, basis)
                return {
                    "z_next": z_next.to(dtype=z.dtype),
                    "transition_mean": transition_mean.to(dtype=z.dtype),
                    "factor": None,
                    "diagonal_std": None,
                    "spectral_state": spectral_result["z_next"],
                    "spectral_mean": spectral_result["transition_mean"],
                    "spectral_covariance": spectral_result[
                        "transition_covariance"],
                }

        z_next = (
            sample_low_rank_transition(
                transition_mean, factor, diagonal_std, step_dt)
            if sample_transition else transition_mean)
        return {
            "z_next": z_next,
            "transition_mean": transition_mean,
            "factor": factor,
            "diagonal_std": diagonal_std,
        }

    @staticmethod
    def _repeat_batch_value(value, batch_size: int, repeats: int):
        if (isinstance(value, torch.Tensor) and value.dim() > 0
                and value.shape[0] == batch_size):
            return value.repeat(
                (repeats,) + (1,) * (value.dim() - 1))
        return value

    def _decode_causal_path_window(
        self,
        window_states: List[torch.Tensor],
        num_channels: int,
        valid_frame_lengths: torch.Tensor,
        frame_count: int,
    ) -> torch.Tensor:
        """Decode substeps into each sample's unpadded contiguous frame grid."""
        if not window_states:
            raise ValueError("window_states must not be empty")
        if (valid_frame_lengths.dim() != 1
                or valid_frame_lengths.shape[0] != window_states[0].shape[0]):
            raise ValueError("valid_frame_lengths must have shape (batch,)")
        step_count = len(window_states)
        max_segment_frames = (frame_count + step_count - 1) // step_count
        lengths = valid_frame_lengths.to(
            device=window_states[0].device, dtype=torch.long).clamp(
                min=0, max=frame_count)
        step_indices = torch.arange(step_count, device=lengths.device)
        remainders = lengths.remainder(step_count)
        segment_lengths = (
            lengths.div(step_count, rounding_mode="floor").unsqueeze(1)
            + (step_indices.unsqueeze(0)
               >= (step_count - remainders).unsqueeze(1)).to(torch.long))

        decoded_segments = [
            self.signal_recon_head(
                state,
                num_channels=num_channels,
                target_time_len=max_segment_frames,
                target_time_lengths=segment_lengths[:, step],
            )
            for step, state in enumerate(window_states)
        ]
        padded_segments = torch.stack(decoded_segments, dim=1)
        cumulative_lengths = segment_lengths.cumsum(dim=1)
        frame_positions = torch.arange(
            frame_count, device=lengths.device).expand(lengths.shape[0], -1)
        segment_indices = (
            frame_positions.unsqueeze(-1) >= cumulative_lengths.unsqueeze(1)
        ).sum(dim=-1).clamp(max=step_count - 1)
        segment_starts = torch.cat(
            (torch.zeros_like(cumulative_lengths[:, :1]),
             cumulative_lengths[:, :-1]),
            dim=1,
        ).gather(1, segment_indices)
        local_positions = (
            frame_positions - segment_starts).clamp(
                min=0, max=max_segment_frames - 1)
        expanded_segments = padded_segments.unsqueeze(3).expand(
            -1, -1, -1, frame_count, -1)
        segment_selector = segment_indices[:, None, None, :, None].expand(
            -1, 1, num_channels, -1, max_segment_frames)
        selected_segments = expanded_segments.gather(
            1, segment_selector).squeeze(1)
        local_selector = local_positions[:, None, :, None].expand(
            -1, num_channels, -1, 1)
        decoded = selected_segments.gather(
            -1, local_selector).squeeze(-1)
        return decoded.masked_fill(
            frame_positions[:, None, :] >= lengths[:, None, None], 0)

    @staticmethod
    def _reduce_sampled_batch_value(value, sample_count: int, batch_size: int):
        if isinstance(value, torch.Tensor):
            if (value.dim() > 0
                    and value.shape[0] == sample_count * batch_size):
                grouped = value.reshape(
                    sample_count, batch_size, *value.shape[1:])
                if value.is_floating_point() or value.is_complex():
                    return grouped.mean(dim=0)
                return grouped[0]
            return value
        if isinstance(value, dict):
            return {
                key: BrainMoEPINN._reduce_sampled_batch_value(
                    nested, sample_count, batch_size)
                for key, nested in value.items()
            }
        if isinstance(value, list):
            return [
                BrainMoEPINN._reduce_sampled_batch_value(
                    nested, sample_count, batch_size)
                for nested in value
            ]
        if isinstance(value, tuple):
            return tuple(
                BrainMoEPINN._reduce_sampled_batch_value(
                    nested, sample_count, batch_size)
                for nested in value
            )
        return value

    @staticmethod
    def _aggregate_sampled_batch_outputs(
        outputs: Dict[str, Any],
        sample_count: int,
        batch_size: int,
    ) -> Dict[str, Any]:
        reconstruction_sequences = {
            key for key in outputs if key.endswith("_recon_sequence")
        }
        for key, value in tuple(outputs.items()):
            if (not isinstance(value, torch.Tensor) or value.dim() == 0
                    or value.shape[0] != sample_count * batch_size):
                continue
            samples = value.reshape(
                sample_count, batch_size, *value.shape[1:])
            if key.endswith("_recon_sequence"):
                sample_key = f"{key[:-len('_sequence')]}_samples"
            elif key.endswith("_recon") and f"{key}_sequence" in (
                    reconstruction_sequences):
                sample_key = f"{key}_last_samples"
            else:
                sample_key = f"{key}_samples"
            outputs[sample_key] = samples
            outputs[key] = samples.mean(dim=0)

        for key, value in tuple(outputs.items()):
            if not key.endswith("_samples"):
                outputs[key] = BrainMoEPINN._reduce_sampled_batch_value(
                    value, sample_count, batch_size)
        return outputs


    def forward_modalities(
        self,
        signals: Dict[str, torch.Tensor],
        *,
        perturbation: Optional[torch.Tensor] = None,
        species_ids: Optional[torch.Tensor] = None,
        masks: Optional[Dict[str, torch.Tensor]] = None,
        forecast_steps: int = 1,
        latent_substeps_per_window: int = 1,
        return_all: bool = False,
        return_sequences: bool = False,
        reconstruct: bool = False,
        recon_max_channels: int = 2048,
        species_names=None,
        dt=None,
        frame_dt=None,
        sample_transition: bool = False,
        num_samples: int = 1,
    ) -> Dict[str, torch.Tensor]:
        """Run the shared latent dynamics on arbitrary neural modalities.

        ``forecast_steps`` counts future observation windows. ``dt`` is the
        physical duration of each window and is divided across
        ``latent_substeps_per_window`` Euler--Maruyama steps. With ``dt=None``,
        each window keeps the nominal ``integration_dt`` duration; the default
        one-step call therefore preserves its previous behavior.
        ``frame_dt`` is the recording's sampling interval, used by the
        observation-channel emission on the frame grid.

        A rank-3 ``perturbation`` may provide one control per integration
        substep (``forecast_steps * latent_substeps_per_window``); a
        forecast-window sequence is repeated across that window's substeps.
        When ``reconstruct=True``, ``endpoint`` decodes the final substep state
        across the full window. ``segments`` decodes each post-substep state
        onto its contiguous frame segment; ``causal_path`` adds a causal
        temporal convolution after those segments are resampled and joined.

        When emitted, ``z_next_sequence`` and ``*_recon_sequence`` index the
        ``forecast_steps`` windows; ``z_next_substep_sequence``, transition
        distribution sequences, and multi-step ``delta_z_sequence`` index the
        ``forecast_steps * latent_substeps_per_window`` internal steps.

        ``signals`` maps modality names such as ``calcium``, ``voltage``,
        ``widefield``, ``eeg``, or ``fmri`` to tensors shaped ``(B,C,T)``.
        The latent path is modality-agnostic; when a modality fits under
        ``recon_max_channels``, per-channel tokens are encoded to build the
        latent, and the raw signal is generated from the evolved latent by
        ``SignalReconstructionHead`` (channel identity + learned temporal
        basis, no current-window tokens). ``sample_transition`` draws
        transition noise; ``stochastic_kda`` uses one integrated low-dimensional
        covariance draw rather than applying another ``sqrt(dt)``.
        ``num_samples`` requests independent trajectories from the same
        encoded context; original output keys hold their ensemble means and
        sampled outputs are available under ``*_samples`` keys.
        """
        if (not isinstance(forecast_steps, int)
                or isinstance(forecast_steps, bool) or forecast_steps < 1):
            raise ValueError("forecast_steps must be a positive integer")
        if (not isinstance(latent_substeps_per_window, int)
                or isinstance(latent_substeps_per_window, bool)
                or latent_substeps_per_window < 1):
            raise ValueError(
                "latent_substeps_per_window must be a positive integer")
        if not signals:
            raise ValueError("signals must contain at least one modality")
        if (not isinstance(num_samples, int) or isinstance(num_samples, bool)
                or num_samples < 1):
            raise ValueError("num_samples must be a positive integer")
        if num_samples > 1:
            if self.transition_mode != "sde":
                raise ValueError("num_samples > 1 requires transition_mode='sde'")
            if not sample_transition:
                raise ValueError(
                    "num_samples > 1 requires sample_transition=True")

        masks = masks or {}
        batch_size = None
        self.reset_runtime_state()
        pooled = []
        modality_tokens = {}
        recon_channels = {}
        for modality, signal in signals.items():
            if modality not in self.generic_signal_adapters:
                raise ValueError(f"unsupported modality {modality!r}")
            if batch_size is None:
                batch_size = signal.shape[0]
            elif signal.shape[0] != batch_size:
                raise ValueError("all modality tensors must share batch size")
            mask = masks.get(modality)
            input_signal = signal
            if mask is not None:
                if mask.shape != signal.shape:
                    raise ValueError(
                        f"mask for {modality!r} must match signal shape")
                input_signal = signal.masked_fill(
                    ~mask.to(device=signal.device, dtype=torch.bool), 0.0)
            modality_index = SUPPORTED_MODALITIES.index(modality)
            modality_embed = self.generic_modality_embedding.weight[
                modality_index].view(1, 1, -1)
            want_recon = (
                reconstruct
                and input_signal.shape[1] <= min(
                    recon_max_channels, self.signal_recon_head.max_channels))
            if want_recon:
                recon_channels[modality] = input_signal.shape[1]
                # Mask-weighted channel pooling: union-aligned padding
                # channels must not dilute the token that drives the dynamics.
                tokens = self.generic_channel_adapters[modality](
                    input_signal, mask=mask) + modality_embed
            else:
                tokens = self.generic_signal_adapters[
                    modality](input_signal, mask=mask)
                tokens = tokens + modality_embed
            modality_tokens[modality] = tokens
            pooled.append(tokens.mean(dim=1))

        z_global = torch.stack(pooled, dim=0).mean(dim=0)
        z_global = self._apply_species_conditioning(
            z_global, species_ids=species_ids, species_names=species_names)
        integration_steps = (
            forecast_steps * latent_substeps_per_window)
        trajectory_perturbation = perturbation
        if (trajectory_perturbation is not None
                and trajectory_perturbation.dim() == 3):
            control_steps = trajectory_perturbation.shape[1]
            if control_steps == forecast_steps:
                trajectory_perturbation = (
                    trajectory_perturbation.repeat_interleave(
                        latent_substeps_per_window, dim=1))
            elif control_steps not in (1, integration_steps):
                raise ValueError(
                    "rank-3 perturbation must provide one control per "
                    "forecast window or integration substep")
        z_t = z_global
        if num_samples > 1:
            z_t = z_global.repeat((num_samples, 1))
            trajectory_perturbation = self._repeat_batch_value(
                trajectory_perturbation, batch_size, num_samples)
        states = [z_t] if return_all else []
        control_terms = []
        delta_z_seq = []
        transition_means = []
        transition_factors = []
        transition_diag_stds = []
        spectral_transition_means = []
        spectral_transition_states = []
        spectral_transition_covariances = []
        emit_sequences = bool(return_sequences or forecast_steps > 1)
        emit_substep_sequences = bool(
            return_sequences or integration_steps > 1)
        rollout_states = []
        substep_states = []
        forecast_window_substeps = []
        current_window_substeps = []
        use_noise = (
            self.noise_mode == "always"
            or (self.noise_mode == "train" and self.training)
            or (self.noise_mode == "rollout" and self.training
                and integration_steps > 1))
        if self.transition_mode == "sde" and use_noise:
            raise ValueError(
                "SDE transitions cannot be combined with legacy OU noise; "
                "set noise_mode='off'")
        noise_state = None
        window_dt = self.integration_dt if dt is None else dt
        substep_dt = window_dt / float(latent_substeps_per_window)
        if num_samples > 1:
            substep_dt = self._repeat_batch_value(
                substep_dt, batch_size, num_samples)
            frame_dt = self._repeat_batch_value(
                frame_dt, batch_size, num_samples)
        spectral_basis = (
            self.spectral_bridge.orthonormal_basis()
            if self.spectral_bridge is not None else None)
        for step_index in range(integration_steps):
            step_out = self._latent_step(
                z_t, perturbation=trajectory_perturbation,
                apply_noise=use_noise,
                step_index=step_index, noise_state=noise_state, dt=substep_dt)
            noise_state = step_out.get("noise_state")
            delta_z_seq.append(step_out["delta_z"])
            advance = self._advance_latent(
                z_t,
                step_out["delta_z"],
                substep_dt,
                control=step_out["control"],
                sample_transition=sample_transition,
                spectral_basis=spectral_basis,
            )
            z_t = advance["z_next"]
            if self.transition_mode == "sde":
                transition_means.append(advance["transition_mean"])
                if self.spectral_transition_mode == "off":
                    transition_factors.append(advance["factor"])
                    transition_diag_stds.append(advance["diagonal_std"])
                else:
                    spectral_transition_means.append(
                        advance["spectral_mean"])
                    spectral_transition_states.append(
                        advance["spectral_state"])
                    spectral_transition_covariances.append(
                        advance["spectral_covariance"])
            control_terms.append(step_out["vb_out"]["control_term"])
            current_window_substeps.append(z_t)
            if emit_substep_sequences:
                substep_states.append(z_t)
            if return_all:
                states.append(z_t)
            if (step_index + 1) % latent_substeps_per_window == 0:
                forecast_window_substeps.append(current_window_substeps)
                if emit_sequences:
                    rollout_states.append(z_t)
                current_window_substeps = []

        result = {
            "z_global": z_global,
            "z_next": z_t,
            "delta_z": step_out["delta_z"],
            "generic_delta_z": step_out["generic_delta_z"],
            "control_term": control_terms[-1],
            "moe_routing": step_out["moe_routing"],
            "modality_tokens": modality_tokens,
            "grad_E": step_out["grad_E"],
            "grad_S": step_out["grad_S"],
            "E": step_out.get("E"),
            "S": step_out.get("S"),
            "L_z": step_out["L_z"],
            "M_diag": step_out["M_diag"],
            "generic_constraint_residual": step_out[
                "generic_constraint_residual"],
            "grassmannian_loss": step_out["grassmannian_loss"],
        }
        if self.transition_mode == "sde":
            result["transition_mean_sequence"] = torch.stack(
                transition_means, dim=1)
            result["transition_mean"] = transition_means[-1]
            if self.spectral_transition_mode == "off":
                result["transition_factor_sequence"] = torch.stack(
                    transition_factors, dim=1)
                result["transition_diag_std_sequence"] = torch.stack(
                    transition_diag_stds, dim=1)
                result["transition_factor"] = transition_factors[-1]
                result["transition_diag_std"] = transition_diag_stds[-1]
            else:
                result["spectral_transition_mean_sequence"] = torch.stack(
                    spectral_transition_means, dim=1)
                result["spectral_transition_state_sequence"] = torch.stack(
                    spectral_transition_states, dim=1)
                result["spectral_transition_covariance_sequence"] = (
                    torch.stack(spectral_transition_covariances, dim=1))
        if len(delta_z_seq) > 1:
            result["delta_z_sequence"] = torch.stack(delta_z_seq, dim=1)
        if emit_sequences:
            result["z_next_sequence"] = torch.stack(rollout_states, dim=1)
        if emit_substep_sequences:
            result["z_next_substep_sequence"] = torch.stack(
                substep_states, dim=1)
        # Forecast outputs are observation windows. Endpoint mode reads the
        # last substep; segment modes retain each substep on the frame grid.
        for modality, num_channels in recon_channels.items():
            emission = (self.sensor_emissions[modality]
                        if modality in self.sensor_emissions else None)
            windows_to_decode = (
                forecast_window_substeps if emit_sequences
                else [forecast_window_substeps[-1]])
            frame_count = signals[modality].shape[-1]
            valid_frame_lengths = None
            if self.observation_decoder_mode == "causal_path":
                modality_mask = masks.get(modality)
                if modality_mask is None:
                    valid_frame_lengths = torch.full(
                        (batch_size,), frame_count,
                        device=signals[modality].device, dtype=torch.long)
                else:
                    valid_times = modality_mask.to(
                        device=signals[modality].device,
                        dtype=torch.bool).any(dim=1)
                    frame_positions = torch.arange(
                        1, frame_count + 1,
                        device=signals[modality].device)
                    valid_frame_lengths = torch.where(
                        valid_times, frame_positions.unsqueeze(0), 0
                    ).amax(dim=1)
                if num_samples > 1:
                    valid_frame_lengths = self._repeat_batch_value(
                        valid_frame_lengths, batch_size, num_samples)
            decoded_windows = []
            for window_states in windows_to_decode:
                if self.observation_decoder_mode == "endpoint":
                    decoded = self.signal_recon_head(
                        window_states[-1],
                        num_channels=num_channels,
                        target_time_len=frame_count)
                elif self.observation_decoder_mode == "causal_path":
                    decoded = self._decode_causal_path_window(
                        window_states,
                        num_channels=num_channels,
                        valid_frame_lengths=valid_frame_lengths,
                        frame_count=frame_count)
                else:
                    base_frames, extra_frames = divmod(
                        frame_count, latent_substeps_per_window)
                    segment_lengths = (
                        [base_frames] * (
                            latent_substeps_per_window - extra_frames)
                        + [base_frames + 1] * extra_frames)
                    decoded_segments = [
                        self.signal_recon_head(
                            state,
                            num_channels=num_channels,
                            target_time_len=segment_frames)
                        for state, segment_frames in zip(
                            window_states, segment_lengths)
                        if segment_frames > 0
                    ]
                    decoded = torch.cat(decoded_segments, dim=-1)
                if self.observation_decoder_mode == "causal_path":
                    decoded = self.signal_path_temporal_conv(decoded)
                if emission is not None:
                    decoded = emission(
                        decoded,
                        dt=(frame_dt if frame_dt is not None
                            else self.latent_dt))
                if self.scale_anchor == "context":
                    anchor_reference = self._repeat_batch_value(
                        signals[modality], batch_size, num_samples)
                    anchor_mask = self._repeat_batch_value(
                        masks.get(modality), batch_size, num_samples)
                    decoded = preserve_signal_scale(
                        decoded, anchor_reference, anchor_mask)
                decoded_windows.append(decoded)
            if emission is not None:
                result[f"{modality}_emission"] = emission.parameter_summary(
                    num_channels)
            if emit_sequences:
                result[f"{modality}_recon_sequence"] = torch.stack(
                    decoded_windows, dim=1)
            result[f"{modality}_recon"] = decoded_windows[-1]
        if return_all:
            result["states"] = torch.stack(states, dim=1)
            result["control_terms"] = torch.stack(control_terms, dim=1)
        if sample_transition:
            result = self._aggregate_sampled_batch_outputs(
                result, num_samples, batch_size)
        return result

    def forward(
        self,
        eeg: torch.Tensor,
        fmri: Optional[torch.Tensor] = None,
        meg: Optional[torch.Tensor] = None,
        channel_names: Optional[List[str]] = None,
        channel_types: Optional[torch.Tensor] = None,
        mode: str = "perception",
        goal_attractors: Optional[torch.Tensor] = None,
        task_cue: Optional[torch.Tensor] = None,
        actual_eeg: Optional[torch.Tensor] = None,
        actual_fmri: Optional[torch.Tensor] = None,
        actual_meg: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        perturbation: Optional[torch.Tensor] = None,
        subject_features: Optional[torch.Tensor] = None,
        num_steps: int = 1,
        return_all: bool = False,
        return_sequences: bool = False,
        species_ids: Optional[torch.Tensor] = None,
        species_names=None,
        masks: Optional[Dict[str, torch.Tensor]] = None,
        magi_pretraining: bool = False,
        magi_eeg_view2: Optional[torch.Tensor] = None,
        magi_channel_names2: Optional[List[List[str]]] = None,
        magi_channel_types2: Optional[torch.Tensor] = None,
        magi_objective_weights: Optional[Dict[str, float]] = None,
        dt=None,
        frame_dt=None,
        step_dt=None,
        cross_modal_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass through Brain MoE-PINN.

        Args:
            eeg: (B, C_eeg, T) raw EEG signals (encoder input)
            fmri: (B, R, T_fmri) ROI time series (encoder input)
            meg: (B, C_meg, T) optional raw MEG signals
            channel_names: Optional channel names for BIOT embedding
            mode: 'perception' (forced ODE with feedback) or 'imagination' (free)
            goal_attractors: (B, num_goals, d) goal attractor centers
            task_cue: (B, d) task cue for imagination
            action: (B, d) executed action (for Smith predictor)
            perturbation: (B, u) exogenous intervention/control input
            subject_features: (B, 3) optional age/sex/region for HRF conditioning
            cross_modal_labels: optional binary sync/async pair labels.  The
                HRF alignment term uses only synchronized rows.
            num_steps: number of latent rollout steps after encoding
            return_all: return latent states and control terms for every step
            species_ids/species_names: per-row species metadata for shared
                cross-species dynamics; ignored when conditioning is disabled
        Returns:
            dict with all outputs including reconstructions and latent states
        """
        if magi_pretraining:
            objective = getattr(self, "magi_pretraining_objective", None)
            if objective is None:
                raise RuntimeError(
                    "Magi pretraining requested without an initialized "
                    "objective")
            weights = dict(magi_objective_weights or {})
            return objective(
                eeg,
                eeg_view2=magi_eeg_view2,
                channel_names=channel_names,
                channel_types=channel_types,
                channel_names2=magi_channel_names2,
                channel_types2=magi_channel_types2,
                masked_weight=float(weights.get("masked", 1.0)),
                ntp_weight=float(weights.get("causal_ntp", 1.0)),
                contrastive_weight=float(weights.get("contrastive", 0.1)),
            )
        if fmri is None:
            raise ValueError("fmri is required for the standard forward path")

        if self.generic_observation_only:
            raise RuntimeError(
                "generic_observation_only models require forward_modalities()")
        masks = masks or {}
        if self.transition_mode == "sde":
            raise RuntimeError(
                "transition_mode='sde' is currently supported only by "
                "forward_modalities()")
        self.reset_runtime_state(batch_size=eeg.shape[0])

        def _masked_input(
            signal: Optional[torch.Tensor], modality: str
        ) -> Optional[torch.Tensor]:
            if signal is None:
                return None
            mask = masks.get(modality)
            if mask is None:
                return signal
            if mask.shape != signal.shape:
                raise ValueError(
                    f"mask for {modality!r} must match signal shape")
            return signal.masked_fill(
                ~mask.to(device=signal.device, dtype=torch.bool), 0.0)

        eeg = _masked_input(eeg, "eeg")
        fmri = _masked_input(fmri, "fmri")
        meg = _masked_input(meg, "meg")
        if isinstance(channel_names, list) and channel_names and isinstance(channel_names[0], list):
            channel_names = channel_names[0]
        eeg_out = self.eeg_encoder(
            eeg,
            channel_names,
            channel_types,
            **({"return_embeddings": True} if self.eeg_backend == "v1" else {"return_pooler": False}),
        )
        eeg_tokens = eeg_out["embeddings"]

        fmri_out = self.fmri_encoder(fmri)
        fmri_tokens = self.fmri_projection(fmri_out["last_hidden"])

        # Optional MEG branch (shares BERT-medium backbone with EEG)
        meg_tokens = None
        if self.use_meg and meg is not None and self.meg_encoder is not None:
            meg_out = self.meg_encoder(meg, return_embeddings=True)
            meg_tokens = meg_out["embeddings"]

        # --- Slow Manifold Projector + Latent HRF Bridge ---
        # Operate on full token sequences (not just hub tokens)
        eeg_slow = self.slow_projector(eeg_tokens)   # (B, L_eeg, 256)
        fmri_slow = self.slow_projector(fmri_tokens)  # (B, L_fmri, 256)
        z_pred_fmri_slow, hrf_align_loss = self.latent_hrf(
            eeg_slow, fmri_slow, subject_features=subject_features,
            pair_labels=cross_modal_labels)

        # Hub token fusion
        if self.use_meg and meg_tokens is not None:
            z_global, hubs = self.hub_fusion(eeg_tokens, fmri_tokens, meg_tokens)
            hub_eeg = hubs["eeg"]
            hub_fmri = hubs["fmri"]
            hub_meg = hubs["meg"]
        else:
            z_global, hubs = self.hub_fusion(eeg_tokens, fmri_tokens)
            hub_eeg = hubs["eeg"]
            hub_fmri = hubs["fmri"]
            hub_meg = None

        z_global = self._apply_species_conditioning(
            z_global, species_ids=species_ids, species_names=species_names)
        if num_steps < 1:
            raise ValueError("num_steps must be at least 1")

        # Hebbian memory tracks the encoded state; the shared dynamics are
        # rolled out without re-encoding observations at every step.
        self.hebbian_memory.update_kda_state(z_global)
        hrf_residual = self.slow_projector.inverse_project(z_pred_fmri_slow.mean(dim=1))
        z_t = z_global
        states = [z_t] if return_all else []
        control_terms = []
        delta_z_seq = []
        emit_sequences = bool(return_sequences or num_steps > 1)
        rollout_states = []
        use_noise = (self.noise_mode == "always"
                     or (self.noise_mode == "train" and self.training)
                     or (self.noise_mode == "rollout" and self.training
                         and num_steps > 1))
        noise_state = None
        substep_dt = step_dt
        if substep_dt is None and dt is not None:
            substep_dt = (
                dt / float(num_steps)
                if not isinstance(dt, torch.Tensor)
                else dt / float(num_steps))
        for k in range(num_steps):
            step_out = self._latent_step(
                z_t, perturbation=perturbation, apply_noise=use_noise,
                step_index=k, noise_state=noise_state, dt=substep_dt)
            noise_state = step_out.get("noise_state")
            delta_z_seq.append(step_out["delta_z"])
            z_t = (
                z_t + self.latent_step_dt(substep_dt, z_t)
                * step_out["delta_z"]
                + 0.05 * hrf_residual)
            control_terms.append(step_out["vb_out"]["control_term"])
            if emit_sequences:
                rollout_states.append(z_t)
            if return_all:
                states.append(z_t)

        z_next = z_t
        vb_out = step_out["vb_out"]
        generic_delta_z = step_out["generic_delta_z"]
        delta_z = step_out["delta_z"]
        moe_routing = step_out["moe_routing"]
        grassmannian_loss = step_out["grassmannian_loss"]

        # Decoder routing is shared across rollout states; only the final
        # decoder output keeps the legacy scalar-horizon keys.
        if self.use_kda_decoder:
            eeg_patches = (
                (eeg.shape[-1] - 256) // 128 + 1
                if eeg.shape[-1] >= 256 else 1)
            decoder_kwargs = {
                "eeg_seq_length": max(1, eeg_patches),
                "fmri_seq_length": fmri.shape[-1],
            }
            if self.use_meg and hub_meg is not None:
                decoder_kwargs["hub_meg"] = hub_meg
                decoder_kwargs["meg_seq_length"] = (
                    meg.shape[-1] if meg is not None else 256)

        def decode_state(state):
            if self.use_kda_decoder:
                return self.decoder_router(
                    state, hub_eeg, hub_fmri, **decoder_kwargs)
            if self.use_meg and hub_meg is not None:
                return self.decoder_router(
                    state, hub_eeg=hub_eeg, hub_fmri=hub_fmri,
                    hub_meg=hub_meg)
            return self.decoder_router(
                state, hub_eeg=hub_eeg, hub_fmri=hub_fmri)

        states_to_decode = rollout_states if emit_sequences else [z_next]
        decoder_steps = [decode_state(state) for state in states_to_decode]
        decoder_out = decoder_steps[-1]

        result = {
            "z_global": z_global,
            "z_next": z_next,
            "delta_z": delta_z,
            "hub_eeg": hub_eeg,
            "hub_fmri": hub_fmri,
            "eeg_recon": decoder_out["eeg_recon"],
            "fmri_recon": decoder_out["fmri_recon"],
            "moe_routing": moe_routing,
            "eeg_slow": eeg_slow,
            "fmri_slow": fmri_slow,
            "z_pred_fmri_slow": z_pred_fmri_slow,
            "hrf_align_loss": hrf_align_loss,
            "grad_E": vb_out["grad_E"],
            "grad_S": vb_out["grad_S"],
            "L_z": vb_out["L_z"],
            "M_diag": vb_out["M_diag"],
            "generic_delta_z": generic_delta_z,
            "generic_constraint_residual": step_out[
                "generic_constraint_residual"],
            "grassmannian_loss": grassmannian_loss,
            "control_term": vb_out["control_term"],
            "hebbian_weights": self.hebbian_memory.hebbian_weight.W.data,
        }
        if emit_sequences:
            for key in ("eeg_recon", "fmri_recon", "meg_recon"):
                values = [step.get(key) for step in decoder_steps]
                if values and all(
                        isinstance(value, torch.Tensor) for value in values):
                    result[f"{key}_sequence"] = torch.stack(values, dim=1)
        if len(delta_z_seq) > 1:
            # Rollout velocity trace for temporal losses (velocity TV, ks).
            result["delta_z_sequence"] = torch.stack(delta_z_seq, dim=1)
        if emit_sequences:
            result["z_next_sequence"] = torch.stack(rollout_states, dim=1)
        if return_all:
            result["states"] = torch.stack(states, dim=1)
            result["control_terms"] = torch.stack(control_terms, dim=1)
        if hub_meg is not None:
            result["hub_meg"] = hub_meg
        if "meg_recon" in decoder_out:
            result["meg_recon"] = decoder_out["meg_recon"]

        if self.use_active_inference and mode == "perception":
            self._update_kda_history(z_next)

            predicted_parts = []
            actual_parts = []
            for predicted, actual in (
                (decoder_out.get("eeg_recon"), actual_eeg),
                (decoder_out.get("fmri_recon"), actual_fmri),
                (decoder_out.get("meg_recon"), actual_meg),
            ):
                if predicted is None or actual is None:
                    continue
                if predicted.dim() == 3 and actual.dim() == 3:
                    if predicted.shape[1] != actual.shape[1]:
                        raise ValueError(
                            "feedback prediction and target channel counts "
                            "must match")
                    if predicted.shape[-1] != actual.shape[-1]:
                        actual = F.adaptive_avg_pool1d(
                            actual, predicted.shape[-1])
                predicted_parts.append(predicted.reshape(predicted.shape[0], -1))
                actual_parts.append(actual.reshape(actual.shape[0], -1))

            if predicted_parts:
                predicted_signal = torch.cat(predicted_parts, dim=1)
                actual_signal = torch.cat(actual_parts, dim=1)
                w_q = getattr(self, "_wiener_q_factor", None)
                w_a = getattr(self, "_wiener_ataxia", None)
                w_c = getattr(self, "_wiener_catalepsy", None)
                ai_result = self.active_inference.forward_perception(
                    z_next,
                    predicted_signal,
                    actual_signal,
                    action,
                    self.kda_state_history,
                    q_factor=w_q,
                    ataxia_score=w_a,
                    catalepsy_score=w_c,
                )
                result["corrected_z"] = ai_result.get(
                    "corrected_z", z_next)
                result["value"] = ai_result.get("value")
                result["feedback_metrics"] = ai_result.get("metrics", {})

                if ai_result.get("corrected_z") is not None:
                    result["z_next"] = ai_result["corrected_z"]

        if mode == "imagination" and self.use_imagination and self.counterfactual_search is not None:
            cfts_result = self.counterfactual_search(
                z_next,
                goal_attractors=goal_attractors,
                task_cue=task_cue,
            )
            result["selected_action"] = cfts_result["selected_action"]
            result["selected_trajectory"] = cfts_result["selected_trajectory"]
            result["imagination_scores"] = cfts_result["scores"]

            imagined = self.imagination_sampler(z_next, num_samples=4)
            result["imagined_states"] = imagined["imagined_states"]
            result["z_imagined"] = imagined["mean"][:, 0, :]
            if self.hebbian_memory.kda_state is not None:
                result["z_engram"] = self.hebbian_memory.kda_state

            if self.use_active_inference:
                efe, efe_metrics = self.active_inference.value_function.compute_efe(
                    cfts_result["selected_trajectory"][:, -1],
                    goal_attractors=goal_attractors,
                )
                result["efe"] = efe
                result["efe_metrics"] = efe_metrics


        if mode == "perception" and self.use_imagination and self.counterfactual_search is not None and self.training and getattr(self, "_imagination_active", True):
            cfts_result = self.counterfactual_search(
                z_next,
                goal_attractors=goal_attractors,
                task_cue=task_cue,
            )
            best_action = cfts_result["selected_action"]

            imagined = self.imagination_sampler(z_next, num_samples=4)
            result["z_imagined"] = imagined["mean"][:, 0, :]
            if self.hebbian_memory.kda_state is not None:
                result["z_engram"] = self.hebbian_memory.kda_state

            # EFE-driven correction.  The latent takes a step *down* the
            # free-energy gradient evaluated at the current state, so the
            # update is a variational step rather than a pull toward a detached
            # rollout endpoint.  The gradient flows through z_next, so the
            # dynamics and potentials are trained by the correction instead of
            # being bypassed by it.
            efe, efe_metrics = self.active_inference.value_function.compute_efe(
                z_next, goal_attractors=goal_attractors)
            result["efe"] = efe
            result["efe_metrics"] = efe_metrics

            if z_next.requires_grad:
                efe_grad = torch.autograd.grad(
                    efe.sum(), z_next, create_graph=True, retain_graph=True)[0]
                correction = -self.active_inference_step * efe_grad
                result["z_next"] = z_next + correction
                result["delta_z"] = delta_z + correction
                result["efe_step_norm"] = correction.norm(dim=-1).mean()

            # Replay: store imagined states for later comparison with real observations
            self._replay_buffer.append(imagined["mean"][:, 0, :].detach())
            if len(self._replay_buffer) > 256:
                self._replay_buffer = self._replay_buffer[-256:]

            # If we have stored replay states, provide a replay pair
            # (imagined past vs actual current) for the replay loss
            if len(self._replay_buffer) >= 2 and self.kda_state_history is not None:
                result["z_engram"] = self._replay_buffer[-2]

        return result

    def _update_kda_history(self, z: torch.Tensor):
        """Update KDA state history for Smith predictor. Shape: (B, T, d)."""
        z_unsqueezed = z.detach().float().unsqueeze(1)
        if self.kda_state_history is None:
            self.kda_state_history = z_unsqueezed
        else:
            self.kda_state_history = torch.cat([
                self.kda_state_history, z_unsqueezed
            ], dim=1)[:, -self.max_history:]

    def set_training_step(
        self,
        step: Optional[int] = None,
        freeze_epochs_steps: int = 1000,
        total_epochs: Optional[int] = None,
        *,
        epoch: Optional[int] = None,
    ):
        """
        Update model state based on training step.

        Args:
            step: current training step
            freeze_epochs_steps: number of steps equivalent to 1 epoch of frozen encoders
        """
        if step is None:
            if epoch is None:
                raise ValueError("step or epoch must be provided")
            step = epoch
        if total_epochs is not None and hasattr(self.eeg_encoder, "set_training_step"):
            self.eeg_encoder.set_training_step(
                epoch=step,
                total_epochs=total_epochs,
            )
        if step < freeze_epochs_steps:
            # Freeze encoders
            if hasattr(self.eeg_encoder, 'freeze_encoder'):
                self.eeg_encoder.freeze_encoder = True
            if hasattr(self.fmri_encoder, 'set_freeze'):
                self.fmri_encoder.set_freeze(True)
            if self.use_meg and self.meg_encoder is not None and hasattr(self.meg_encoder, 'set_freeze'):
                self.meg_encoder.set_freeze(True)
        else:
            # Thaw encoders with reduced LR
            if hasattr(self.eeg_encoder, 'freeze_encoder'):
                self.eeg_encoder.freeze_encoder = False
            if hasattr(self.fmri_encoder, 'set_freeze'):
                self.fmri_encoder.set_freeze(False)
            if self.use_meg and self.meg_encoder is not None and hasattr(self.meg_encoder, 'set_freeze'):
                self.meg_encoder.set_freeze(False)

    def set_context_length(self, context_length: int):
        """
        Update effective context length for progressive context expansion.

        Propagates to encoders (Mamba2 backends) and decoders so they can
        adjust their internal sequence-length-dependent buffers.

        Args:
            context_length: new target context length (e.g. 4096 → 16384 → 65536)
        """
        self._current_context_length = context_length
        if hasattr(self.eeg_encoder, "set_context_length"):
            self.eeg_encoder.set_context_length(context_length)
        if hasattr(self.fmri_encoder, "set_context_length"):
            self.fmri_encoder.set_context_length(context_length)
        if self.use_meg and self.meg_encoder is not None and hasattr(self.meg_encoder, "set_context_length"):
            self.meg_encoder.set_context_length(context_length)
        if self.use_kda_decoder and hasattr(self.decoder_router, "set_context_length"):
            self.decoder_router.set_context_length(context_length)

    def load_pretrained(
        self,
        eeg_checkpoint: Optional[str] = None,
        fmri_checkpoint: Optional[str] = None,
    ):
        """
        Load pretrained encoder weights into their respective submodules.

        Args:
            eeg_checkpoint: path to Magi pretrained weights (.pt)
            fmri_checkpoint: path to NeuroSTORM or BrainLM pretrained weights (.pt/.safetensors)
        """
        if eeg_checkpoint is not None:
            if hasattr(self.eeg_encoder, "load_pretrained"):
                self.eeg_encoder.load_pretrained(eeg_checkpoint)
            else:
                print("[BrainMoEPINN] EEG encoder has no load_pretrained method")

        if fmri_checkpoint is not None:
            if hasattr(self.fmri_encoder, "load_pretrained"):
                self.fmri_encoder.load_pretrained(fmri_checkpoint)
            else:
                print("[BrainMoEPINN] fMRI encoder has no load_pretrained method")

    def reset_runtime_state(
        self, batch_size: Optional[int] = None
    ) -> None:
        """Reset per-sequence router and multiscale dynamical memory."""
        if self.moe_velocity is not None:
            self.moe_velocity.reset_router_state(batch_size)
        if hasattr(self, "velocity_brain"):
            self.velocity_brain.step_counter = 0
            if hasattr(self.velocity_brain, "mt_kda"):
                self.velocity_brain.mt_kda.reset_state(batch_size)

    def reset_history(self):
        """Reset history, replay, router, and multiscale sequence state."""
        self._replay_buffer = []
        self.kda_state_history = None
        self.reset_runtime_state()
        if self.use_active_inference:
            self.active_inference.reset()

    def reset_router_state(self, batch_size: Optional[int] = None):
        """Reset the SSM router state (e.g., at phase boundaries)."""
        if self.moe_velocity is not None:
            self.moe_velocity.reset_router_state(batch_size)

    def get_num_params(self, trainable_only: bool = False) -> Dict[str, int]:
        """Return parameter counts by component."""
        counts = {}
        for name, mod in self.named_children():
            n = sum(p.numel() for p in mod.parameters() if (not trainable_only or p.requires_grad))
            counts[name] = n
        total = sum(p.numel() for p in self.parameters() if (not trainable_only or p.requires_grad))
        counts["total"] = total
        return counts
    def get_dynamics_num_params(self, trainable_only: bool = False) -> Dict[str, int]:
        """Return parameter counts for the latent dynamics stack only.

        The dynamics stack is the structured ``velocity_brain`` plus the
        optional ``moe_velocity`` residual that ``_latent_step`` adds to its
        output. A disabled MoE is reported as zero. Observation encoders,
        fusion/adapters, decoders, and active-inference helpers are
        intentionally excluded: they map observations to/from the latent
        dynamics and are not the species-capacity reference.
        """
        counts = {}
        for name in ("velocity_brain", "moe_velocity"):
            module = getattr(self, name, None)
            counts[name] = 0 if module is None else sum(
                p.numel()
                for p in module.parameters()
                if not trainable_only or p.requires_grad
            )
        counts["total"] = counts["velocity_brain"] + counts["moe_velocity"]
        counts["latent_dim"] = int(self.latent_dim)
        return counts


class BrainMoEPINNConfig:
    """Flat model-facing view over the unified experiment config."""

    def __init__(
        self,
        eeg_channels: int = 19,
        fmri_regions: int = 400,
        meg_channels: int = 306,
        latent_dim: int = 1024,
        latent_dt: Optional[float] = None,
        noise_mode: str = "off",
        scale_anchor: str = "off",
        control_gating: bool = True,
        use_neurostorm: bool = True,
        use_kda_decoder: bool = True,
        use_active_inference: bool = True,
        use_mamba2: bool = False,
        mamba2_kwargs: Optional[Dict] = None,
        tau_delay: float = 0.5,
        use_torch_compile: bool = False,
        use_deep_experts: bool = False,
        shared_depth: int = 50,
        routed_depth: int = 14,
        use_meg: bool = False,
        use_imagination: bool = False,
        use_generic_moe: bool = False,
        use_moe: bool = True,
        perturbation_dim: Optional[int] = None,
        eeg_backend: str = "v1",
        use_magi_v2: bool = False,
        use_channel_type_embed: bool = True,
        max_channels: int = 256,
        ecog_amplitude_scale: float = 20.0,
        moe_num_shared: int = 8,
        moe_num_routed: int = 6,
        moe_top_k: int = 3,
        poisson_rank: int = 64,
        latent_velocity_scale: float = 0.1,
        species: str = "human",
        species_vocab: Optional[List[str]] = None,
        use_species_conditioning: bool = False,
        use_sensor_emission: bool = False,
        sensor_specs: Optional[Dict[str, object]] = None,
        generic_observation_only: bool = False,
        initial_context_length: int = 256,
        max_context_length: int = 1024,
        context_expansion_steps: int = 10000,
        transition_mode: str = "ode",
        spectral_transition_mode: str = "off",
        spectral_dim: int = 14,
        spectral_decay: float = 0.7,
        diffusion_rank: Optional[int] = None,
        diffusion_floor: float = 1e-4,
        diffusion_scale: float = 1e-2,
        stochastic_samples: int = 4,
        observation_decoder_mode: str = "segments",
    ):
        self.eeg_channels = eeg_channels
        self.fmri_regions = fmri_regions
        self.meg_channels = meg_channels
        self.latent_dim = latent_dim
        self.latent_dt = latent_dt
        self.noise_mode = noise_mode
        self.scale_anchor = scale_anchor
        self.transition_mode = transition_mode
        self.spectral_transition_mode = spectral_transition_mode
        self.spectral_dim = int(spectral_dim)
        self.spectral_decay = float(spectral_decay)
        self.diffusion_rank = (
            None if diffusion_rank is None else int(diffusion_rank))
        self.diffusion_floor = float(diffusion_floor)
        self.diffusion_scale = float(diffusion_scale)
        self.stochastic_samples = int(stochastic_samples)
        self.control_gating = bool(control_gating)
        self.use_neurostorm = use_neurostorm
        self.use_kda_decoder = use_kda_decoder
        self.use_active_inference = use_active_inference
        self.use_mamba2 = use_mamba2
        self.mamba2_kwargs = mamba2_kwargs or {}
        self.tau_delay = tau_delay
        self.use_torch_compile = use_torch_compile
        self.use_deep_experts = use_deep_experts
        self.shared_depth = shared_depth
        self.routed_depth = routed_depth
        self.use_meg = use_meg
        self.use_imagination = use_imagination
        self.use_generic_moe = use_generic_moe
        self.use_moe = bool(use_moe)
        self.perturbation_dim = perturbation_dim
        self.eeg_backend = "v2" if use_magi_v2 else eeg_backend
        self.use_magi_v2 = use_magi_v2
        self.max_channels = max_channels
        self.ecog_amplitude_scale = ecog_amplitude_scale
        self.use_channel_type_embed = use_channel_type_embed
        self.moe_num_shared = moe_num_shared
        self.moe_num_routed = moe_num_routed
        self.latent_velocity_scale = float(latent_velocity_scale)
        self.moe_top_k = moe_top_k
        self.poisson_rank = int(poisson_rank)
        self.species = species
        self.species_vocab = tuple(species_vocab or SUPPORTED_SPECIES)
        self.use_species_conditioning = use_species_conditioning
        self.use_sensor_emission = bool(use_sensor_emission)
        self.sensor_specs = dict(sensor_specs or {})
        self.generic_observation_only = generic_observation_only
        self.observation_decoder_mode = observation_decoder_mode
        self.initial_context_length = initial_context_length
        self.max_context_length = max_context_length
        self.context_expansion_steps = context_expansion_steps


    @classmethod
    def from_experiment(cls, config: ExperimentConfig) -> "BrainMoEPINNConfig":
        features = config.features
        kwargs = dict(
            eeg_channels=config.data.channel_count,
            fmri_regions=config.data.region_count or 400,
            latent_dim=config.latent_dim,
            latent_dt=1.0 / config.data.sample_rate_hz,
            noise_mode=getattr(features, "noise_mode", "off"),
            scale_anchor=getattr(features, "scale_anchor", "off"),
            transition_mode=getattr(features, "transition_mode", "ode"),
            spectral_transition_mode=getattr(
                features, "spectral_transition_mode", "off"),
            spectral_dim=getattr(features, "spectral_dim", 14),
            spectral_decay=getattr(features, "spectral_decay", 0.7),
            diffusion_rank=getattr(features, "diffusion_rank", None),
            diffusion_floor=getattr(features, "diffusion_floor", 1e-4),
            diffusion_scale=getattr(features, "diffusion_scale", 1e-2),
            stochastic_samples=getattr(features, "stochastic_samples", 4),
            control_gating=getattr(features, "control_gating", True),
            use_kda_decoder=features.use_kda_decoder,
            use_active_inference=features.use_active_inference,
            use_mamba2=features.use_mamba2,
            use_deep_experts=features.use_deep_experts,
            use_meg=features.use_meg,
            use_imagination=features.use_imagination,
            use_generic_moe=features.use_generic_moe,
            use_moe=features.use_moe,
            perturbation_dim=features.perturbation_dim,
            eeg_backend=features.eeg_backend,
            use_channel_type_embed=features.use_channel_type_embed,
            moe_num_shared=features.moe_num_shared,
            moe_top_k=features.moe_top_k,
            poisson_rank=features.poisson_rank,
            latent_velocity_scale=features.latent_velocity_scale,
            generic_observation_only=features.use_generic_observation_adapter,
            observation_decoder_mode=features.observation_decoder_mode,
            species=config.species,
            species_vocab=list(config.species_vocab),
            use_sensor_emission=getattr(features, "use_sensor_emission", False),
            sensor_specs=(
                {m: s for m, s in config.sensor_specs().items()}
                if hasattr(config, "sensor_specs") else None),
            max_channels=config.data.max_channels,
            initial_context_length=config.training.initial_context_length,
            max_context_length=config.training.max_context_length,
            context_expansion_steps=config.training.context_expansion_steps,
        )
        return cls(**kwargs)

    @classmethod
    def from_file(cls, path: str) -> "BrainMoEPINNConfig":
        return cls.from_experiment(load_experiment_config(path))

    def to_model(self) -> BrainMoEPINN:
        """Create the single canonical BrainMoEPINN implementation."""
        return BrainMoEPINN(
            eeg_channels=self.eeg_channels,
            fmri_regions=self.fmri_regions,
            meg_channels=self.meg_channels,
            latent_dim=self.latent_dim,
            latent_dt=self.latent_dt,
            noise_mode=self.noise_mode,
            scale_anchor=self.scale_anchor,
            transition_mode=self.transition_mode,
            spectral_transition_mode=self.spectral_transition_mode,
            spectral_dim=self.spectral_dim,
            spectral_decay=self.spectral_decay,
            diffusion_rank=self.diffusion_rank,
            diffusion_floor=self.diffusion_floor,
            diffusion_scale=self.diffusion_scale,
            stochastic_samples=self.stochastic_samples,
            control_gating=self.control_gating,
            use_neurostorm=self.use_neurostorm,
            use_kda_decoder=self.use_kda_decoder,
            use_active_inference=self.use_active_inference,
            use_mamba2=self.use_mamba2,
            mamba2_kwargs=self.mamba2_kwargs,
            tau_delay=self.tau_delay,
            use_torch_compile=self.use_torch_compile,
            use_deep_experts=self.use_deep_experts,
            shared_depth=self.shared_depth,
            routed_depth=self.routed_depth,
            use_meg=self.use_meg,
            use_imagination=self.use_imagination,
            use_generic_moe=self.use_generic_moe,
            use_moe=self.use_moe,
            perturbation_dim=self.perturbation_dim,
            eeg_backend=self.eeg_backend,
            use_channel_type_embed=self.use_channel_type_embed,
            max_channels=self.max_channels,
            ecog_amplitude_scale=self.ecog_amplitude_scale,
            moe_num_shared=self.moe_num_shared,
            moe_num_routed=self.moe_num_routed,
            moe_top_k=self.moe_top_k,
            latent_velocity_scale=self.latent_velocity_scale,
            poisson_rank=self.poisson_rank,
            generic_observation_only=self.generic_observation_only,
            observation_decoder_mode=self.observation_decoder_mode,
            initial_context_length=self.initial_context_length,
            max_context_length=self.max_context_length,
            context_expansion_steps=self.context_expansion_steps,
            species=self.species,
            species_vocab=list(self.species_vocab),
            use_species_conditioning=self.use_species_conditioning,
            use_sensor_emission=self.use_sensor_emission,
            sensor_specs=self.sensor_specs,
        )


if __name__ == "__main__":
    print("Testing complete BrainMoEPINN model...")

    model = BrainMoEPINN(
        eeg_channels=19,
        fmri_regions=400,
        use_kda_decoder=True,
        use_active_inference=True,
    )

    B, C_eeg, T_eeg = 2, 19, 2560
    B, R, T_fmri = 2, 400, 100
    eeg_patches = (T_eeg - 256) // 128 + 1  # = 19 (encoder temporal resolution)

    dummy_eeg = torch.randn(B, C_eeg, T_eeg)
    dummy_fmri = torch.randn(B, R, T_fmri)
    dummy_actual_eeg = torch.randn(B, C_eeg, eeg_patches)  # patch resolution
    dummy_actual_fmri = torch.randn(B, R, T_fmri)
    dummy_action = torch.randn(B, 2048)

    print("\n--- Perception Mode ---")
    out = model(dummy_eeg, dummy_fmri, mode="perception")
    print(f"  z_global shape: {out['z_global'].shape}")
    print(f"  delta_z shape: {out['delta_z'].shape}")
    print(f"  eeg_recon shape: {out['eeg_recon'].shape}")
    print(f"  fmri_recon shape: {out['fmri_recon'].shape}")

    print("\n--- Perception Mode with Feedback ---")
    model.reset_history()
    out = model(
        dummy_eeg, dummy_fmri,
        mode="perception",
        actual_eeg=dummy_actual_eeg,
        actual_fmri=dummy_actual_fmri,
        action=dummy_action,
    )
    print(f"  corrected_z shape: {out.get('corrected_z').shape if out.get('corrected_z') is not None else 'None'}")
    print(f"  value: {out.get('value').mean().item() if out.get('value') is not None else 'None':.4f}")

    print("\n--- Imagination Mode ---")
    goals = torch.randn(B, 2, 2048)
    cue = torch.randn(B, 2048)
    out = model(dummy_eeg, dummy_fmri, mode="imagination", goal_attractors=goals, task_cue=cue)
    print(f"  selected_action shape: {out['selected_action'].shape}")
    print(f"  selected_trajectory shape: {out['selected_trajectory'].shape}")
    print(f"  imagined_states shape: {out['imagined_states'].shape}")
    print(f"  efe: {out.get('efe').mean().item() if out.get('efe') is not None else 'None':.4f}")

    print("\nAll tests passed!")