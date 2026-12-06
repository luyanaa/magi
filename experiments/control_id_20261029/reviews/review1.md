# Review1 — before first execution

Reviewer: `PreExecutionReview`, read-only scientific/code review. No experiment, fit, RNG generation, audit, test or build was executed by the reviewer.

## Finding and resolution

P1 `c01.py:206-208`: successful event metadata records lacked a `bytes` field subsequently required when constructing source provenance; this would deterministically raise KeyError. Parent added `bytes=int(path.stat().st_size)` to each successful event record before the first run. This is an execution correction, not a changed hypothesis, data selection or cutoff.

## Scientific gate

Reviewer found preregistration plus transparent pre-execution clarifications usable, and no further material blocker in C02–C06 or shared IO. It checked causal timestamps, exogenous-noise FIR regression, the actual small-data N4SID call, phase/active-frequency scope, required D-only control, cascade inversion, same within-record identity permutation, held-out-subject exclusion from fitting, aligned IV/OLS and both feedback/noise negative controls. It explicitly distinguished derived offsets from physical calibration and label strings from verified biological identities.

Registered workloads are bounded; C02 primary dense arrays were estimated around16MiB, C03 uses small Grams not quadratic trajectory projectors. Actual runtime/memory was not yet measured. Reviewer supported proceeding after the narrow C01 fix, NOT asserting any scientific criterion would pass. Real physical-input equivalence and real cross-animal transfer remain contingent on missing independent evidence. No unified acceptance flag is introduced.
