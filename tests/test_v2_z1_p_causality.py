"""Unit tests for Z1-P preprocessing causality invariants."""
from __future__ import annotations

import numpy as np

from experiments.zebrafish_v2_round import z1_p_preprocessing_causality as z1p


def test_causality_perturbation_invariance() -> None:
    rng = np.random.default_rng(42)
    raw = 250.0 + rng.normal(0.0, 5.0, size=(2400, 16))
    # Perturbing Eval (cut > train_end): all 4 non-centered arms are strictly invariant before cut.
    report = z1p.verify_causality(raw, train_end=1500, cut=1900, dt_s=0.5)

    for arm in ("train_fixed", "causal_quantile", "causal_ewma", "raw_slow_drift"):
        assert report[arm]["strictly_causal"] is True, arm
        assert report[arm]["max_abs_diff_up_to_cut"] == 0.0, arm
        assert report[arm]["earliest_leaked_frame"] is None, arm

    pub = report["published_centered"]
    assert pub["strictly_causal"] is False
    assert pub["max_abs_diff_up_to_cut"] > 0.0
    assert pub["lookahead_frames"] > 100

    # Even strictly inside Train (cut < train_end), online causal arms do not peek ahead.
    online = z1p.verify_causality(raw, train_end=1800, cut=1200, dt_s=0.5)
    for arm in ("causal_quantile", "causal_ewma", "raw_slow_drift"):
        assert online[arm]["strictly_causal"] is True, arm


def test_raw_slow_drift_orthonormality_and_slow_pole_recovery() -> None:
    rng = np.random.default_rng(7)
    t_len, n_cells, dt_s = 3600, 32, 0.5
    rho_slow = float(np.exp(-dt_s / 300.0))
    sigma_slow = float(np.sqrt(1.0 - rho_slow ** 2))
    rho_fast = float(np.exp(-dt_s / 2.0))
    sigma_fast = float(np.sqrt(1.0 - rho_fast ** 2))

    z_slow = np.zeros(t_len)
    z_fast = np.zeros((t_len, 4))
    for t in range(1, t_len):
        z_slow[t] = rho_slow * z_slow[t - 1] + sigma_slow * rng.standard_normal()
        z_fast[t] = rho_fast * z_fast[t - 1] + sigma_fast * rng.standard_normal(4)

    Q, _ = np.linalg.qr(rng.standard_normal((n_cells, 5)), mode="reduced")
    raw = 250.0 + 40.0 * np.outer(z_slow, Q[:, 0]) + 15.0 * (z_fast @ Q[:, 1:].T)
    raw += rng.normal(0.0, 0.5, size=raw.shape)

    fit = z1p.fit_arm_chart_and_ou(raw, arm="raw_slow_drift", train_end=t_len, rank=16, slow_rank=4, dt_s=dt_s, seed=1)
    V = fit["V"]
    np.testing.assert_allclose(V.T @ V, np.eye(16), atol=1e-12)
    slow_taus = fit["model"].fitted_decay_s[0][:4]
    assert max(slow_taus) > 100.0, f"Expected recovered slow tau > 100 s, got {slow_taus}"


def test_recover_onset_streak_semantics() -> None:
    rms = np.array([0.5, 0.08, 0.09, 0.07, 0.08, 0.25, 0.05, 0.04, 0.06, 0.05, 0.04, 0.03])
    # First dip lasts only 4 frames (indices 1..4), second dip lasts 6 frames starting at index 6.
    assert z1p.recover_onset(rms, threshold=0.10, streak=5) == 6
    assert z1p.recover_onset(rms[:6], threshold=0.10, streak=5) is None


def test_filter_train_rois_ignores_eval_anomalies() -> None:
    rng = np.random.default_rng(99)
    raw = 100.0 + rng.normal(0.0, 2.0, size=(200, 6)).astype(np.float32)
    # Col 1 constant in train; Col 2 exact duplicate of Col 0 in train; Col 3 zero everywhere.
    raw[:100, 1] = 50.0
    raw[:100, 2] = raw[:100, 0]
    raw[:, 3] = 0.0
    # Inject NaNs and duplicates ONLY into Eval (t >= 100) for Col 4 and Col 5.
    raw[100:, 4] = np.nan
    raw[100:, 5] = raw[100:, 0]

    keep = z1p.filter_train_rois(raw, train_end=100)
    assert keep.tolist() == [0, 4, 5]
