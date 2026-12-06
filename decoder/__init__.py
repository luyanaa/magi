"""MAGI-D Decoder-Centric Coarse-Grained Generative Realization package."""
from .assimilation import AssimilationConfig, CausalAssimilationAdapter
from .c22_event_calibration import EventHeteroscedasticScale, latest_matured_q, rank_auc
from .chart import CausalHuberDecomposer, CausalPCAChart
from .colored_residual import CoupledFactorResidual, FactorStateSpaceDistribution, fit_stationary_factor_cov
from .d2_decoders import CoupledNoAnchorDecoder, OrthogonalCoupledDecoder, OrthogonalStatefulDecoder
from .dynamical_decoder import (
    IndependentGaussianDecoder,
    LowRankColoredDecoder,
    PCAInverseDecoder,
    RidgeLinearDecoder,
    StatefulCalciumDecoder,
)
from .macro_dynamics import EquivariantTargetOptoKernel, SlowFastLinearMacro
from .orthogonal_anchor import CausalOrthogonalAnchor, orthogonal_residual_std
from .state import ObservationDistribution, RealizationState, woodbury_gaussian_log_prob

__all__ = [
    "RealizationState",
    "ObservationDistribution",
    "woodbury_gaussian_log_prob",
    "CausalPCAChart",
    "CausalHuberDecomposer",
    "CausalOrthogonalAnchor",
    "orthogonal_residual_std",
    "SlowFastLinearMacro",
    "EquivariantTargetOptoKernel",
    "PCAInverseDecoder",
    "RidgeLinearDecoder",
    "IndependentGaussianDecoder",
    "LowRankColoredDecoder",
    "StatefulCalciumDecoder",
    "CoupledFactorResidual",
    "FactorStateSpaceDistribution",
    "fit_stationary_factor_cov",
    "OrthogonalStatefulDecoder",
    "OrthogonalCoupledDecoder",
    "CoupledNoAnchorDecoder",
    "EventHeteroscedasticScale",
    "latest_matured_q",
    "rank_auc",
    "AssimilationConfig",
    "CausalAssimilationAdapter",
]
