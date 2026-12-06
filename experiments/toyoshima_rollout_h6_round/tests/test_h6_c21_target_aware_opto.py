from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_c21_target_aware_opto_card as c21


def test_c21_target_pca3_streams_are_strictly_causal_and_zero_shot_consistent() -> None:
    rng = np.random.default_rng(2101)
    T, C, H = 200, 12, 10
    y_fit = rng.normal(size=(80, C))
    chart = h6_core.b1_core.PCAChart.fit(y_fit)
    raw_to_kept = {c: c for c in range(C)}
    starts = np.asarray([30, 90], dtype=np.int64)
    targets = np.asarray([2, 7], dtype=np.int64)

    u_vec, phi_iso = c21.build_target_pca3_streams(
        n_frames=T, stim_targets=targets, stim_starts=starts,
        raw_to_kept=raw_to_kept, chart=chart, H_step=H,
    )
    # Causal check: zero activity strictly before first pulse start=30
    assert float(np.max(np.abs(u_vec[:30]))) == 0.0
    assert float(np.max(np.abs(phi_iso[:30]))) == 0.0

    # Unit-integral check: summing u_vec over [30, 40) recovers exact fit-only loading vector v_2
    v2_expected = chart.components[2] / np.sqrt(chart.eigenvalues)
    np.testing.assert_allclose(np.sum(u_vec[30:40], axis=0), v2_expected, rtol=1e-12, atol=1e-12)
    # Lag bin 0 active on [30, 40), lag bin 1 active on [40, 50)
    np.testing.assert_allclose(phi_iso[35, 0], v2_expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(phi_iso[45, 1], v2_expected, rtol=1e-12, atol=1e-12)
    assert float(np.max(np.abs(phi_iso[35, 1]))) == 0.0

    # Shuffled control preserves exact support timing but changes neuron direction
    _, phi_shuf = c21.build_target_pca3_streams(
        n_frames=T, stim_targets=targets, stim_starts=starts,
        raw_to_kept=raw_to_kept, chart=chart, H_step=H, shuffle_seed=12345,
    )
    assert float(np.max(np.abs(phi_shuf[:30]))) == 0.0
    assert not np.allclose(phi_shuf[35, 0], phi_iso[35, 0])


def test_c21_isotropic_kernel_recovers_synthetic_directional_impulse_zero_shot() -> None:
    rng = np.random.default_rng(2102)
    T, C, H = 400, 15, 10
    chart = h6_core.b1_core.PCAChart.fit(rng.normal(size=(100, C)))
    raw_to_kept = {c: c for c in range(C)}
    # Train pulses on neurons 0..6; test pulses strictly on UNSEEN neurons 7..14!
    fit_starts = np.asarray([30, 70, 110, 150], dtype=np.int64)
    fit_targs = np.asarray([0, 2, 4, 6], dtype=np.int64)
    tst_starts = np.asarray([230, 270, 310], dtype=np.int64)
    tst_targs = np.asarray([8, 11, 14], dtype=np.int64)
    starts = np.concatenate((fit_starts, tst_starts))
    targets = np.concatenate((fit_targs, tst_targs))

    _, phi = c21.build_target_pca3_streams(
        n_frames=T, stim_targets=targets, stim_starts=starts,
        raw_to_kept=raw_to_kept, chart=chart, H_step=H,
    )
    true_theta = np.asarray([2.0, 5.0, 4.0, 2.5, 1.0, 0.5, -1.0, -2.0, -1.5, -0.5, 0.0, 0.0], dtype=np.float64)
    fit_o = np.arange(20, 140, dtype=np.int64)
    tst_o = np.arange(220, 330, dtype=np.int64)
    y_fit = c21.predict_isotropic_pulse_kernel(phi_iso=phi, origins=fit_o, theta=true_theta, H_step=H)
    y_tst = c21.predict_isotropic_pulse_kernel(phi_iso=phi, origins=tst_o, theta=true_theta, H_step=H)

    th_hat = c21.fit_isotropic_pulse_kernel(phi_iso=phi, origins=fit_o, residuals_18d=y_fit, H_step=H, lam=1e-6)
    pred_tst = c21.predict_isotropic_pulse_kernel(phi_iso=phi, origins=tst_o, theta=th_hat, H_step=H)
    np.testing.assert_allclose(pred_tst, y_tst, rtol=1e-3, atol=1e-3)


def test_c21_past_only_kernel_has_strictly_zero_future_pulse_leakage() -> None:
    rng = np.random.default_rng(2103)
    T, C, H = 300, 12, 10
    chart = h6_core.b1_core.PCAChart.fit(rng.normal(size=(80, C)))
    raw_to_kept = {c: c for c in range(C)}
    o_eval = np.asarray([100, 105, 110], dtype=np.int64)
    # Past pulses <= 100 and future pulses > 110 (plus pulses right after 100 at 101..109)
    starts_a = np.asarray([85, 98, 115, 130], dtype=np.int64)
    targs_a = np.asarray([1, 3, 5, 7], dtype=np.int64)
    # Mutate all pulses strictly after origin 100 (st > 100) by adding massive extra future stimulations
    starts_b = np.asarray([85, 98, 101, 102, 103, 115, 125, 140], dtype=np.int64)
    targs_b = np.asarray([1, 3, 2, 4, 6, 9, 10, 11], dtype=np.int64)

    _, phi_a = c21.build_target_pca3_streams(n_frames=T, stim_targets=targs_a, stim_starts=starts_a, raw_to_kept=raw_to_kept, chart=chart, H_step=H)
    _, phi_b = c21.build_target_pca3_streams(n_frames=T, stim_targets=targs_b, stim_starts=starts_b, raw_to_kept=raw_to_kept, chart=chart, H_step=H)
    theta = np.asarray([3.0, 6.0, 5.0, 3.0, 1.5, 0.8, -1.0, -1.5, -1.0, -0.5, -0.2, 0.0], dtype=np.float64)

    pred_a = c21.predict_isotropic_pulse_kernel(phi_iso=phi_a, origins=np.asarray([100]), theta=theta, H_step=H, past_only=True)
    pred_b = c21.predict_isotropic_pulse_kernel(phi_iso=phi_b, origins=np.asarray([100]), theta=theta, H_step=H, past_only=True)
    np.testing.assert_array_equal(pred_a, pred_b)
    # Confirm non-trivial past adjustment was actually applied (st=98 <= 100)
    assert float(np.linalg.norm(pred_a)) > 1e-3
    # Meanwhile schedule-conditioned prediction MUST differ when future pulses change
    pred_sched_a = c21.predict_isotropic_pulse_kernel(phi_iso=phi_a, origins=o_eval, theta=theta, H_step=H, past_only=False)
    pred_sched_b = c21.predict_isotropic_pulse_kernel(phi_iso=phi_b, origins=o_eval, theta=theta, H_step=H, past_only=False)
    assert float(np.max(np.abs(pred_sched_a - pred_sched_b))) > 1e-2
