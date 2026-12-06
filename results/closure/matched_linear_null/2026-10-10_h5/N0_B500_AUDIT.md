# N0 B=500 audit

- pinned output: `b1_white_gaussian_null_B500.json`
- pinned sha256: `87e39b7e83f30fbc8772dde3258511a6894027b24ca873ea00c704801c62a623`
- source run sha256: `a82fbb44bf316898bcb7f7b902e5bb219004eef7d69133f0ba7b9ff13944a898`
- tool sha256: `2a652e290be25e9413ad7276bc30254bd4d30bc88f8933ebd55ca7c695f7357a`
- replicates: 500
- master seed: 20261010 (SeedSequence.spawn)
- projector fit seed: 42; rica_max_iter 2000; width 30; history 32; burn-in 50
- generator: X_t = mu_X + eps_t, eps_t iid N(0, Sigma_X)
- estimator scope: train segment only (frames 0..2842)
- mu_X sha256: `215a938ba0a8c9ede44595e7c56771d96ad40a06a4cd606506a030a8041ffdaa`
- Sigma_X sha256: `4af89e1e5031fc26b29d77e191c3ad784e3e34b22d7ca2dc86e6cfa9708ccb38`
- projector condition: 2.502126

## Validation checklist

- full signed decomposition per replicate: residual max 9.11e-18
- model refit on simulated train only: yes (each replicate refits the scaled ridge on its own simulated training rows; the projector is never refit)
- test support: frozen contract (origins 82..2344 local, 2263 origins)
- projected basis refitting: none
- oracle future gain: h=8: 0.0e+00/0.0e+00, h=21: 0.0e+00/0.0e+00, h=30: 0.0e+00/0.0e+00, h=41: 0.0e+00/0.0e+00

## Summary (mean +/- MC standard error, and null predictive percentiles)

| key | delta_future mean | delta_future 2.5/50/97.5% | G_future mean | G_future 2.5/50/97.5% | delta_observed mean |
|---|---|---|---|---|---|
| past32_h8 | -0.00300 +/- 0.00001 | -0.00347 / -0.00300 / -0.00255 | -0.1838 +/- 0.0007 | -0.2115 / -0.1837 / -0.1559 | +0.02469 |
| nested32_h8 | -0.00311 +/- 0.00001 | -0.00360 / -0.00311 / -0.00267 | -0.1908 +/- 0.0007 | -0.2201 / -0.1907 / -0.1624 | +0.02810 |
| past32_h21 | -0.00801 +/- 0.00003 | -0.00945 / -0.00801 / -0.00664 | -0.1792 +/- 0.0008 | -0.2134 / -0.1797 / -0.1475 | +0.00753 |
| nested32_h21 | -0.00832 +/- 0.00003 | -0.00979 / -0.00831 / -0.00690 | -0.1862 +/- 0.0008 | -0.2207 / -0.1863 / -0.1537 | +0.00962 |
| past32_h30 | -0.01090 +/- 0.00005 | -0.01339 / -0.01084 / -0.00898 | -0.1742 +/- 0.0008 | -0.2156 / -0.1729 / -0.1427 | +0.00000 |
| nested32_h30 | -0.01132 +/- 0.00005 | -0.01383 / -0.01120 / -0.00933 | -0.1809 +/- 0.0009 | -0.2225 / -0.1800 / -0.1476 | +0.00000 |
| past32_h41 | -0.01090 +/- 0.00005 | -0.01309 / -0.01084 / -0.00885 | -0.1741 +/- 0.0008 | -0.2128 / -0.1732 / -0.1410 | +0.00000 |
| nested32_h41 | -0.01132 +/- 0.00005 | -0.01357 / -0.01128 / -0.00926 | -0.1809 +/- 0.0008 | -0.2202 / -0.1802 / -0.1474 | +0.00000 |

## Descriptive tails (not a matched-null test)

| key | real G_fut | null max | descriptive fraction |
|---|---|---|---|
| past32_h8 | +0.08393 | -0.1448 | 0.0020 |
| nested32_h8 | +0.13480 | -0.1515 | 0.0020 |
| past32_h21 | -0.03570 | -0.1406 | 0.0020 |
| nested32_h21 | +0.00800 | -0.1441 | 0.0020 |
| past32_h30 | -0.05650 | -0.1204 | 0.0020 |
| nested32_h30 | -0.02030 | -0.1264 | 0.0020 |
| past32_h41 | -0.09830 | -0.1260 | 0.0020 |
| nested32_h41 | -0.08700 | -0.1319 | 0.0020 |

The white N0 generator preserves the raw same-time covariance only; it is a geometric positive control, not a temporally matched null. The tail fractions are descriptive and must not be presented as a matched-null significance test. The B=50 pilot was superseded by this B=500 run (its seeds come from `SeedSequence(master_seed).spawn` and therefore differ from the 500-run seeds); the pilot summary values are preserved in the artifact ledger.
