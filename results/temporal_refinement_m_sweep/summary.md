# Temporal-refinement M sweep

Run status: complete.
Completed M values: 1, 3, 6, 15.

Hypothesis: If coarse temporal state is limiting, increasing M should improve path energy score, autocorrelation error, and TDE-RICA kernel-transition distance without requiring an increase in trace(Q). Encoded residuals should decrease or become less temporally predictable. M=3 or M=6 may outperform M=15; no monotonicity is assumed.

No aggregate rank or scalar score is computed. Metrics remain grouped by interpretation.

## Compute

| M | dt (s) | Optimizer updates | Latent transition evaluations | S_train | S_diagnostic |
|---:|---:|---:|---:|---:|---:|
| 1 | 15 | 18000 | 816000 | 8 | 32 |
| 3 | 5 | 18000 | 2448000 | 8 | 32 |
| 6 | 2.5 | 18000 | 4896000 | 8 | 32 |
| 15 | 1 | 18000 | 12240000 | 8 | 32 |

## Point / marginal

| M | dt (s) | Marginal CRPS | Overdispersion penalty |
|---:|---:|---:|---:|
| 1 | 15 | 0.812074 | 4.68804e-08 |
| 3 | 5 | 0.822021 | 6.12712e-07 |
| 6 | 2.5 | 0.78754 | 1.31165e-05 |
| 15 | 1 | 0.815352 | 1.59388e-06 |

## Path

| M | dt (s) | Path energy score | Path autocorrelation MSE | Native autocorrelation MSE |
|---:|---:|---:|---:|---:|
| 1 | 15 | 0.707098 | 0.0396979 | 0.0626 |
| 3 | 5 | 0.706522 | 0.0445956 | 0.039933 |
| 6 | 2.5 | 0.700605 | 0.0488536 | 0.0509758 |
| 15 | 1 | 0.700606 | 0.0572763 | 0.0375835 |

## State dynamics

| M | dt (s) | TDE-RICA D_kernel |
|---:|---:|---:|
| 1 | 15 | 1.74832 |
| 3 | 5 | 1.76508 |
| 6 | 2.5 | 1.74555 |
| 15 | 1 | 1.74916 |

## Distribution

| M | dt (s) | Pooled-sample W1 | Pooled-sample KL |
|---:|---:|---:|---:|
| 1 | 15 | 0.567292 | 4.15148 |
| 3 | 5 | 0.56974 | 3.04566 |
| 6 | 2.5 | 0.554398 | 6.3973 |
| 15 | 1 | 0.575851 | 5.92484 |

## Latent stochasticity

| M | dt (s) | P_f = E||f(z)||^2 | P_D = E[trace Q(z)] |
|---:|---:|---:|---:|
| 1 | 15 | 2.37061 | 2.67778 |
| 3 | 5 | 3.27609 | 1.12711 |
| 6 | 2.5 | 1.37468 | 3.24275 |
| 15 | 1 | 9.42276 | 0.163983 |

## Encoded residual

| M | dt (s) | Raw RMS | Trusted standardized RMS | Trusted dimension fraction | Mean per-window predictive std median | Mean per-window predictive std p05 | Mean per-window predictive std p95 | Lag-1 autocorrelation RMS | Lag-2 autocorrelation RMS | Lag-4 autocorrelation RMS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15 | 0.230956 | 0.33652 | 1 | 0.711596 | 0.485495 | 1.01624 | 0.374629 | 0.462683 | 0.58254 |
| 3 | 5 | 0.283187 | 0.401133 | 1 | 0.67227 | 0.40015 | 1.1901 | 0.288266 | 0.490561 | 0.640524 |
| 6 | 2.5 | 1.07178 | 1.73918 | 1 | 0.649451 | 0.405384 | 1.023 | 0.370315 | 0.456468 | 0.595201 |
| 15 | 1 | 1.85588 | 1.63641 | 1 | 1.1335 | 0.587143 | 2.22159 | 0.331553 | 0.346862 | 0.577583 |

## Calibration r_sigma(H)

| M | dt (s) | Horizon | r_sigma |
|---:|---:|---:|---:|
| 1 | 15 | 1 | 1.17481 |
| 1 | 15 | 2 | 1.52848 |
| 1 | 15 | 3 | 1.5211 |
| 1 | 15 | 4 | 1.12501 |
| 1 | 15 | 5 | 0.179643 |
| 1 | 15 | 6 | 0.183201 |
| 1 | 15 | 7 | 0.189563 |
| 1 | 15 | 8 | 0.16677 |
| 3 | 5 | 1 | 1.25901 |
| 3 | 5 | 2 | 1.55331 |
| 3 | 5 | 3 | 1.3074 |
| 3 | 5 | 4 | 0.296399 |
| 3 | 5 | 5 | 0.199298 |
| 3 | 5 | 6 | 0.199522 |
| 3 | 5 | 7 | 0.201167 |
| 3 | 5 | 8 | 0.173544 |
| 6 | 2.5 | 1 | 1.44904 |
| 6 | 2.5 | 2 | 1.47145 |
| 6 | 2.5 | 3 | 1.30666 |
| 6 | 2.5 | 4 | 0.676618 |
| 6 | 2.5 | 5 | 0.276073 |
| 6 | 2.5 | 6 | 0.251889 |
| 6 | 2.5 | 7 | 0.251591 |
| 6 | 2.5 | 8 | 0.215474 |
| 15 | 1 | 1 | 1.90474 |
| 15 | 1 | 2 | 0.911724 |
| 15 | 1 | 3 | 0.31838 |
| 15 | 1 | 4 | 0.215262 |
| 15 | 1 | 5 | 0.167733 |
| 15 | 1 | 6 | 0.16427 |
| 15 | 1 | 7 | 0.166077 |
| 15 | 1 | 8 | 0.144078 |

