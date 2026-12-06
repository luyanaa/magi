"""MAGI-D Decoder-Centric Coarse-Grained Generative Realization package."""
from .assimilation import AssimilationConfig, CausalAssimilationAdapter
from .autonomous_realization import (
    AdaptiveOrthogonalAnchor,
    AutonomousRealizationGenerator,
    AutonomousState,
    StochasticSlowFastMacro,
)
from .belief_state import BeliefState, MAGIDDigitalTwin
from .bayesian_distillation import (
    BayesianFunctionalGraphDecoder,
    CrossProtocolCouplingAdapter,
    DistilledFunctionalEnsemble,
    FunctionalVarianceCalibrator,
    LowRankDynamicalResidual,
    RecordingDistilledPrior,
    distill_member_from_impulse_responses,
    epistemic_dynamical_observation_anova,
    estimate_positive_self_scale,
    map_recording_distilled_prior,
)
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
from .functional_graph import (
    AnatomicalConnectome,
    FunctionalGraphDecoder,
    build_graph_controls,
    causal_lag_basis,
    load_anatomical_connectome,
    map_recording_connectome,
)
from .integrated_magi_d import IntegratedMAGIDGenerator, IntegratedState
from .macro_dynamics import EquivariantTargetOptoKernel, SlowFastLinearMacro
from .multi_animal import (
    MultiAnimalChartAtlas,
    SharedMacroDynamicsPrior,
    align_loadings_procrustes,
    canonical_neuron_label,
)
from .orthogonal_anchor import CausalOrthogonalAnchor, orthogonal_residual_std
from .filter_consistency import ConsistentMismatchAssimilator
from .hierarchical_twin import (
    HierarchicalBeliefState,
    HierarchicalMultiAnimalTwin,
    PopulationPriorBundle,
)
from .population_covariance import PopulationCovariancePrior, block_diag_orth
from .state import ObservationDistribution, RealizationState, woodbury_gaussian_log_prob
from .stochastic_baselines import (
    DynamicFactorModelBaseline,
    StochasticPCAVAR2Baseline,
    StochasticPersistenceBaseline,
    evaluate_path_calibration,
)
from .support_selector import DataSupportModelSelector, compute_support_diagnostics
from .counterfactual_twin import (
    NonlinearBiophysicalCounterfactualWorld,
    MacroFeedbackTwinWrapper,
    StateConditionedEvokedOperator,
    compute_double_pulse_superposition,
    run_paired_counterfactual,
)
from .twin_diagnostics import (
    compute_controllability_diagnostics,
    compute_observability_diagnostics,
    compute_synchronizability_diagnostics,
    extract_evoked_coupling_matrix,
    select_channels_by_strategy,
    static_matched_filter_predict,
)
from .uncertainty_calibration import (
    AnisotropicMacroCalibrator,
    DecoupledFilterAssimilator,
    HeavyTailConformalCalibrator,
    NISAdaptiveAssimilator,
    rollout_student_t_macro,
)

__all__ = [
    "RealizationState",
    "AutonomousState",
    "ObservationDistribution",
    "woodbury_gaussian_log_prob",
    "CausalPCAChart",
    "CausalHuberDecomposer",
    "CausalOrthogonalAnchor",
    "AdaptiveOrthogonalAnchor",
    "orthogonal_residual_std",
    "SlowFastLinearMacro",
    "StochasticSlowFastMacro",
    "AutonomousRealizationGenerator",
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
    "AnatomicalConnectome",
    "FunctionalGraphDecoder",
    "load_anatomical_connectome",
    "map_recording_connectome",
    "build_graph_controls",
    "causal_lag_basis",
    "DistilledFunctionalEnsemble",
    "RecordingDistilledPrior",
    "BayesianFunctionalGraphDecoder",
    "CrossProtocolCouplingAdapter",
    "LowRankDynamicalResidual",
    "FunctionalVarianceCalibrator",
    "distill_member_from_impulse_responses",
    "map_recording_distilled_prior",
    "estimate_positive_self_scale",
    "epistemic_dynamical_observation_anova",
    "StochasticPersistenceBaseline",
    "StochasticPCAVAR2Baseline",
    "DynamicFactorModelBaseline",
    "evaluate_path_calibration",
    "IntegratedState",
    "IntegratedMAGIDGenerator",
    "BeliefState",
    "MAGIDDigitalTwin",
    "EventHeteroscedasticScale",
    "latest_matured_q",
    "rank_auc",
    "AssimilationConfig",
    "CausalAssimilationAdapter",
    "AnisotropicMacroCalibrator",
    "DecoupledFilterAssimilator",
    "HeavyTailConformalCalibrator",
    "NISAdaptiveAssimilator",
    "rollout_student_t_macro",
    "DataSupportModelSelector",
    "compute_support_diagnostics",
    "NonlinearBiophysicalCounterfactualWorld",
    "MacroFeedbackTwinWrapper",
    "StateConditionedEvokedOperator",
    "compute_double_pulse_superposition",
    "run_paired_counterfactual",
    "compute_controllability_diagnostics",
    "compute_observability_diagnostics",
    "compute_synchronizability_diagnostics",
    "extract_evoked_coupling_matrix",
    "select_channels_by_strategy",
    "static_matched_filter_predict",
    "MultiAnimalChartAtlas",
    "SharedMacroDynamicsPrior",
    "align_loadings_procrustes",
    "canonical_neuron_label",
    "ConsistentMismatchAssimilator",
    "PopulationPriorBundle",
    "HierarchicalBeliefState",
    "HierarchicalMultiAnimalTwin",
    "PopulationCovariancePrior",
    "block_diag_orth",
]
