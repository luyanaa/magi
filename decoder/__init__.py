"""MAGI-D Decoder-Centric Coarse-Grained Generative Realization package."""
from .assimilation import AssimilationConfig, CausalAssimilationAdapter
from .chart import CausalHuberDecomposer, CausalPCAChart
from .dynamical_decoder import (
    IndependentGaussianDecoder,
    LowRankColoredDecoder,
    PCAInverseDecoder,
    RidgeLinearDecoder,
    StatefulCalciumDecoder,
)
from .macro_dynamics import EquivariantTargetOptoKernel, SlowFastLinearMacro
from .state import ObservationDistribution, RealizationState, woodbury_gaussian_log_prob

__all__ = [
    "RealizationState",
    "ObservationDistribution",
    "woodbury_gaussian_log_prob",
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
]
