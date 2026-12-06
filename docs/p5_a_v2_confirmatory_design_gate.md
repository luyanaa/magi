# P5-A-v2 confirmatory design decision gate

_Status: independent review complete; design decision pending; confirmatory execution remains HOLD._

---

## Decision boundary

This gate records the pending sample-size design decision and its independent review. The reviewer recommends a prospectively frozen calibration standard; no revised criterion or sample size is adopted here. This gate does **not** authorize confirmatory execution.

| State | Value |
| --- | --- |
| Independent design review | Complete; recommends separately authorized expansion |
| Design decision | Pending |
| Sample size selected | No |
| Confirmatory execution | HOLD; not authorized |
| New simulations authorized | No |

```mermaid
flowchart TB
    accTitle: P5-A-v2 Design Gate
    accDescr: Independent review evaluates calibration and variance uncertainty before recommending a design disposition. Any confirmatory execution or new simulations require separate authorization.

    reviewed[Reviewed pilot outputs] --> coverage[Freeze coverage criterion and Monte Carlo error treatment]
    coverage --> variance[Assess plug-in variance-component uncertainty]
    variance --> disposition{Design disposition}
    disposition -->|Existing cell supported| candidate[Recommend minimum sufficient candidate]
    disposition -->|No cell qualifies| no_design[Declare no qualifying grid design]
    disposition -->|More evidence required| expand[Recommend separately authorized design expansion]
    candidate --> authorization[Separate confirmatory authorization remains required]
    no_design --> authorization
    expand --> authorization
```

## Evidence and reported grid behavior

The completed saved-array reanalysis and its independent result review are the evidence for this gate:

- Repaired result: [`p5_a_v2_inference_repair_v1_result.json`](../results/blocker_b/p5_a_v2_inference_repair_v1_result.json), SHA-256 `440f71b78ba2dab3dd0c04703e923286f078d6bc0eb949f019de977737b83f80`.
- Array sidecar: [`p5_a_v2_inference_repair_v1_arrays.npz`](../results/blocker_b/p5_a_v2_inference_repair_v1_arrays.npz), SHA-256 `385d218d17810e485c88b660197a6aa41d107a51a46d4718b543b0a3b3b13090`.
- Independent result review: [`p5_a_v2_inference_repair_v1_result_review.json`](../results/blocker_b/p5_a_v2_inference_repair_v1_result_review.json), verdict `APPROVE`; it made no design recommendation or confirmatory authorization.
- Method and limitations: [`p5_a_v2_inference_repair.md`](p5_a_v2_inference_repair.md), including the shared-batch variance model and the stated plug-in limitation.

The following grid observations are **reported by the study owner and were not recomputed for this gate**:

- `(R,T)=(16,32)` passes the legacy Wilson compatibility rule; `(16,40)` and `(20,56)` fail it.
- At Wilson confidence levels 90%, 95%, and 99%, the reported candidate counts are 3, 9, and 16, respectively.

These nonmonotone outcomes make it unsafe to infer that a larger grid cell is automatically better or to select a larger point post hoc. The repair appendix states that a Wilson interval containing 0.95 is a compatibility check, **not** evidence that coverage is at least 95%. The counts and cell outcomes above are review inputs, not a newly verified statistical finding in this gate.

## Review questions

The read-only reviewer assessed these questions using the reviewed outputs and existing protocol; no new statistics or simulations were run.

| Question | Required disposition |
| --- | --- |
| Coverage criterion | Recommend retaining “0.95 lies within the Wilson interval” only as a necessary compatibility condition, or replacing it with a specified predeclared calibration standard. State how Monte Carlo error enters the rule and why the rule supports the intended coverage claim. |
| Plug-in variance uncertainty | Assess whether variance components estimated from 12 pilot bundles, without propagating their estimation uncertainty, are adequate for releasing a sample-size design. If not, state the missing evidence and whether it requires new simulations. |
| Minimum sufficient design | Recommend `(16,32)` only if it meets the revised frozen criterion; otherwise declare that no current grid cell qualifies or recommend a separately authorized expansion. Do not use a larger existing cell as a post hoc escape from the `(16,32)` result. |

A reviewer recommendation is not a design selection or execution authorization. Any recommendation requiring new simulations returns for separate authorization before work begins.

## Independent review outcome

The reviewer recommends a separately authorized design expansion. This is a design-review recommendation, not a sample-size selection, a finding that no grid can ever qualify, or execution authorization.

- **Coverage criterion:** Replace “0.95 lies within the Wilson interval” as an acceptance gate; retain it only as a descriptive compatibility diagnostic. The reviewer recommends a one-sided exact-binomial lower confidence bound of at least 0.95 for both null-coverage contrasts, with 95% familywise Monte Carlo confidence over the 30 predeclared cells and two contrasts (for example, Bonferroni across 60 comparisons). If the target is calibration within an acceptable undercoverage margin instead, that margin must be justified and frozen prospectively.
- **Current Monte Carlo evidence:** For `(16,32)`, the stored coverage estimates are 0.9456 and 0.9462 from 5,000 trials. The respective two-sided 95% Wilson intervals are `[0.938964, 0.951551]` and `[0.939597, 0.952118]`. Containment of 0.95 is compatibility, not evidence that coverage is at least 95%; the intervals condition on the plug-in covariance estimates, and per-cell intervals do not control selection across the grid.
- **Variance-component uncertainty:** The precision simulations condition on plug-in components estimated from 12 bundles, 32 paths, and 8 batches. The reviewer found this insufficient to release a design because component-estimation uncertainty is not propagated; PSD-projection sensitivity does not address that omission. Recommended evidence: an outer uncertainty analysis that re-estimates the full multivariate components, including cross-contrast covariance, applies the declared PSD treatment, and propagates those draws through the inner coverage and half-width simulations. If 12 bundles cannot support that analysis, obtain more independent bundles or another justified uncertainty source.
- **Design disposition:** No current cell is certified by this review. The reviewer recommends re-planning/expansion under criteria frozen before any new run, rather than selecting a larger observed cell post hoc. The review does not declare that no grid design can qualify.
- **Authorization boundary:** The reviewer says additional simulations are required to address the uncertainty and calibration concerns. None were run for this review. Freeze the coverage claim, Monte Carlo error rule, grid-selection procedure, and any undercoverage margin first; obtain separate authorization before running simulations.

## Execution hold

No retraining, third pilot, new simulation, sample-size selection, or confirmatory fitting is part of this gate. P5-B, P5-C, G4, 192D, and MAGI remain gated. Confirmatory execution remains HOLD regardless of the review recommendation until separately authorized.
