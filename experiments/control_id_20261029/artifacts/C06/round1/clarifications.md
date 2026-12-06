# Round1 pre-execution clarification

Recorded in response to implementation ambiguity BEFORE any experiment generation, audit, fitting or execution. Original numeric cutoffs, fixed seeds, path counts and fixtures are unchanged. The additional C03 attribution control below is also declared before outcomes. Original registrations remain locked and preserved. Independent review1 must judge these definitions before first execution.

## C02: validation classes

Fresh phases at the SAME two training frequencies are held-out waveforms with the same spectral support. They are a distinct validation diagnostic, not the primary off-spectrum generalization endpoint. The registered `unseen` NRMSE criteria refer to the source-frozen unobserved-frequency / mixed-spectrum / bounded-rich input families, not merely new phases at the same frequencies. All families, including same schedule and fresh phases, must remain in results, even if they contradict a broad informal claim about 'any unseen input'. No family may be selected or dropped after outcomes. A low fresh-phase error is compatible with a linear FIR model having learned the response at the two excited frequencies but not other frequencies.

## C03: orthogonality and attributable frequencies

Let S be stacked reconstructed state rows at valid starts, and Phi the four sin/cos phase columns at the two fixed frequencies at those same starts. Define the registered relative state–input orthogonality statistic as `norm(S.T @ Phi, 'fro') / (norm(S,'fro')*norm(Phi,'fro'))`. It is a normalized cross-moment, not an orthogonal-projection energy fraction; its ideal exact-zero property is the one being tested. The registered tolerance remains1e-8. Also record future-residual/input orthogonality separately.

Only each frequency's actually excited input column is attributable in the learned control-response test. Full2x2 transfer maps may be reported descriptively but the other input column at that frequency is unexcited and must NOT be treated as additional projection-failure evidence.

## C05: preserve within-record target alignment

Both input targets and observed output cells denote the same four-cell population in this fixture. They therefore use the SAME permutation within each subject; only the mapping across subjects differs. This isolates missing cross-recording identity without introducing a separate within-record target/observation misalignment. The common-permutation negative control uses the same shared map for both sides.

The primary NRMSE compares predictions with the known synthetic noiseless conditional mean, using the centered noiseless response RMS as denominator and averaging held-out-subject values within seed. Fits still use noisy training outputs. Noisy observed-output NRMSE is retained as a secondary metric. This separates mapping-induced mean error from irreducible held-out noise; no acceptance cutoff, seed count or subject count changes.

## C03: required D-only attribution control

The D-only colored-noise negative control must have control-mean NRMSE strictly below0.05 in EVERY fixed seed. This uses the same error tolerance as the registered main-branch mean criterion, now explicitly applied to the negative control before any outcomes. If it fails, the selective periodic-mean-suppression attribution is unresolved even if the main fixture has poor mean recovery. Control failures remain reported, not discarded. Centered covariance remains descriptive in round1.
