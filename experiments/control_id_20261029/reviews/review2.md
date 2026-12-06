# Review2 — evidence-led followup design

Reviewer `ImprovementDesignReview` conducted a read-only review of round1 findings, ROUND2_DESIGN.md and all six round2 registrations. No experiments, fits, audits, recomputations, tests, builds or edits were performed by the reviewer.

## Outcome

No material scientific-design or identifiability blocker found; approve isolated implementation, then manual source inspection and separate card executions. Approval covers the bounded design, not numerical success or unseen implementation correctness.

## Binding scope conditions

- C01: valid separate training/heldout pulse-width comparison; it cannot establish that delivered durations actually varied in real recordings. Physical equivalence remains paused.
- C02: revised frequency-grid maximum is explicitly exploratory and prespecified, with original coefficients frozen and all cells reported. Do not relabel it as failure at every frequency or restoration of the original failed composite criterion.
- C03: same-frequency phase repair, covariance repair, and rich-input response identification retain separate outcomes. No inference about historical Energy Score attribution.
- C04: constrained deconvolution regression creates a legitimate errors-in-variables comparison with forward output-error fitting. True b is supplied privileged synthetic calibration, not learned real calibration. Wrong calibration may preserve observable prediction while misidentifying an internal pole.
- C05: same input/output map within a subject, training-only alignment, given heldout maps, and explicit3/4coverage for a missing map. Do not fabricate unknown-map predictions or infer biological identity from source strings.
- C06: stated two-state recursion represents actual sequential feedback. The Gaussian output path must be y1..y32, excluding deterministic y0; Monte Carlo checks use independent seeds. Known noise structure and absent parameter-posterior uncertainty remain disclosed.
- Real evidence: manifest plus whitelisted resident sample112 only, after raw residency checks and size cap; no cold payload hydration, no representativeness claim or confirmed systemflag name. Full real audits/claims remain paused.
- Every followup must save enough evidence for actual numerical recomputation, including direct stochastic rollout moments. Keep both timeouts as consumed round1 attempts, all negative/mixed outcomes, and no combined pass flag.

Next: parent-owned bounded metadata helper, three independent followup implementation slices, manual source checks, per-card round2 execution and recomputation. Final review3 will inspect scientific/code/evidence conclusions.

## Parent source inspection after design approval, before round2 execution

All three implementation slices completed without execution. Parent inspected the actual followup sources, training/heldout separation, input/output timing, resident-only metadata capture and direct sequential Monte Carlo recursion.

A static C03 implementation defect was corrected before any round2 generation: the centered zero-input stochastic fit cannot supply the removed deterministic forced mean. Fresh-phase predictions now apply the training-only phase coefficients to fresh-phase `[u_t,u_(t-1)]` with the actual declared periodic prehistory at `t=-1`; the centered N4SID model supplies covariance only. The fresh-phase design and prehistory are saved for numerical recomputation. No seed, threshold, original source or original result changed.

`ROUND2_CLARIFICATIONS.md` explicitly freezes the common C04 admissible pole interval with raw OLS retained, full C06 fit/reference crossing, and reference-name interpretation before outcomes. `round2_execution_lock.json` will pin actual code/helpers/clarifications before the first round2 command. The reviewer approval above remains design approval, not a claim that the reviewer inspected these later source edits or observed numerical success.
