# P5-A-v2 comparator contracts

This document records future comparison interfaces for the independent
N4SID-only P5-A-v2 method. It does not authorize fitting, alter the frozen
P5-A estimator, or change the v2 primary estimand.

## C: limited MLE refinement

The comparator takes the exact output of one successful v2 N4SID cell:

```text
fit_limited_mle(
    observations: float64[N, T, 14],
    controls: float64[T, 2],
    prehistory_controls: float64[10000, 2],
    n4sid_model: {A, B, C, D, Q, N, R},
    cell: {bundle_id, training_size, lambda_index},
    budget: {max_iterations, max_function_evaluations, max_seconds},
) -> (model | None, fit_record)
```

The implementation must convert the N4SID covariance back to the frozen
factor representation before invoking the existing exact innovation
objective. The frozen objective, correlated-noise recursion, stationary prior,
control-driven initial mean, spectral-radius constraint, and positive-lambda
support checks remain the reference semantics. The refinement is a separate
method label and result namespace; it must not call the frozen pilot runner or
write frozen P5-A artifacts.

The budget, stopping rule, and failure rule must be fixed before any outcome
is inspected. A cell fails if the budget is exhausted without the declared
convergence/support conditions, if an accepted iterate violates stability, or
if any innovation covariance is non-finite or lacks the required rank. There
is no fallback to another start, larger budget, validation-set selection, or
post-result retry. A failed C cell remains failed.

The primary comparison is paired held-out observable-Y Energy Score on the
same declared paths, origins, horizons, standard-normal forecast draws, and
score batches as the N4SID cell. Report N4SID and C separately, plus
`ES_N4SID - ES_C`; do not compare latent states or raw state-space matrices.
C is not part of the v2 primary claim until this contract receives its own
review and both methods are frozen.

## A: compiled MLE engineering branch

A compiled implementation has one purpose: reduce runtime while preserving
the frozen Python/SciPy MLE semantics. It must expose a fixture-level adapter
with the same packed parameter order `(A, B, C, D, G)` and the same return
contract:

```text
innovation_objective_and_gradient(
    packed_parameters: float64[P],
    observations: float64[N, T, 14],
    controls: float64[T, 2],
    prehistory_controls: float64[10000, 2],
) -> (objective: float64, gradient: float64[P])
```

The adapter must preserve double precision, array layout, transition and
observation indexing, correlated process/observation noise, stationary
covariance differentiation, deterministic prehistory mean differentiation,
and failure behavior. It must not add covariance jitter or silently clip an
infeasible transition.

Acceptance requires all of the following on deterministic fixtures before any
pilot use:

- objective relative error <= `1e-11` when the reference magnitude is at least
  one, otherwise absolute error <= `1e-12`;
- gradient infinity-norm difference <= `1e-9` times
  `max(1, ||gradient_reference||_inf)`;
- directional finite-difference agreement within `1e-6` relative error on
  finite, feasible fixtures;
- identical infeasible/failure classification for unstable transitions,
  unsupported innovation covariances, non-finite inputs, and non-finite
  derivatives;
- identical accepted-step objective sequence and convergence/failure result
  on a fixed bounded optimizer fixture, within the declared numerical
  tolerances;
- no selected-start or tie-break difference on a fixture containing multiple
  valid starts;
- measured wall-clock speedup reported separately for small and production
  shaped fixtures, with memory use and thread settings recorded.

Speedup alone is insufficient. A mismatch in objective, gradient, accepted
steps, failure behavior, or selected result blocks the branch. This branch
must remain separate from `tools/p5_a_v2_observer.py`,
`tools/p5_a_estimator.py`, and both pilot result namespaces.

## Review and authorization

This document is design-only. Before either comparator is implemented or run,
record its protocol hash, freeze its budgets and seeds, obtain independent
read-only review, and obtain explicit authorization for the relevant execution
stage. The v2 N4SID pilot remains independently gated.
