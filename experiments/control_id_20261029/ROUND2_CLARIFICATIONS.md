# Round2 clarifications before execution

No round2 generation, fit, audit or execution has occurred. These definitions resolve implementation ambiguity, preserve original cards/checkpoint and do not change seeds, numerical cutoffs, model class or real-data boundaries.

## C06: fully cross fitted models and reference realizations

Evaluate every combination of12frozen round1 fitted models ×12registered validation-reference seeds ×3heldout policies ×3reference families:1296 stress cells. Do not pair each fitted seed with only its same-index reference realization. All declared reference realizations are generated once from their independent registered streams and reused as fixed exogenous references across fitted models. Save/report every axis and cell;1296cells are NOT1296independent biological/statistical replicates. The registered IV-versus-OLS expected-KL inequalities apply to every cell in this full crossing. The numerical direct-rollout law check is unchanged: first validation seed's multisine reference,3policies and independently registered MC seeds6300..6302.

This stronger explicit layout was chosen before outcomes; it is not selection of a favorable fit/reference pairing. Reuse covariance/Cholesky per fitted-model/policy since exogenous references affect means, not covariance in this fixture.

## C04: retain the common admissible pole interval and raw OLS estimate

Both estimators use the registered admissible neural-pole interval `[0.01,0.98]`. For the inverse-filter method, compute ordinary no-intercept OLS first and retain its raw estimate, then project onto the same interval; in this scalar quadratic problem this is the exact bounded least-squares solution. Forward output-error fitting uses the same interval. This resolves the scope of the already registered `a_bounds` setting before outcomes, rather than adding a post-result constraint. The independent stationary-moment prediction for raw OLS is approximately0.399117 and lies strictly inside this interval. Any finite-panel clipping remains visible by comparing raw and bounded estimates; no failed or unstable estimate is silently erased.

## C06: reference-name interpretation

The source-frozen `piecewise_constant_8` reference has eight consecutive blocks of four frames over horizon32. The suffix counts blocks, not hold frames. C03's separately named `piecewise_constant_16` switches every16frames. These waveform definitions, the C03 Rademacher control choice and its fixed multisine phases are frozen in source before generation and explicitly reported with the resulting metrics.
