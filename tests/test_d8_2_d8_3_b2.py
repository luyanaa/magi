"""Phase B Batch B2 unit tests: uncertainty_calibration & support_selector."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ROUND_DIR = REPO_ROOT / "experiments" / "decoder_realization_round"
for _p in (REPO_ROOT, ROUND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    AnisotropicMacroCalibrator,
    CausalHuberDecomposer,
    CausalPCAChart,
    DataSupportModelSelector,
    HeavyTailConformalCalibrator,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
    NISAdaptiveAssimilator,
    compute_support_diagnostics,
    rollout_student_t_macro,
)
import d0_spontaneous_world as d0s  # noqa: E402


def _make_fitted_generator(seed: int = 501):
    cfg = d0s.SpontaneousWorldConfig(C=10, d=3, T=340, dt=0.5, macro_step_frames=5)
    theta = d0s.sample_theta(np.random.default_rng(seed), cfg, epistemic_scale=0.0)
    out = d0s.simulate_trajectory(theta, cfg, process_seed=seed + 11)
    y = out["y"]
    fit_end, cal_end = 170, 250
    chart = CausalPCAChart(dim=3).fit(y[:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=cfg.macro_step_frames)
    s, o = huber.transform(x)
    gen = IntegratedMAGIDGenerator(
        macro_cov_scale_grid=(1.0, 1.5),
        anchor_budget_grid=(0.5, 1.0),
        res_budget_grid=(0.5, 1.0),
    ).fit(
        chart, y_std[:fit_end], x[:fit_end], s[:fit_end], o[:fit_end],
        y_std[fit_end:cal_end], x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end],
        dt=cfg.dt, step_frames=cfg.macro_step_frames, seed=seed,
    )
    return gen, y_std, x, s, o, fit_end, cal_end, cfg.macro_step_frames


def test_anisotropic_calibrator_and_heavy_tail_student_t():
    gen, y_std, x, s, o, fit_end, cal_end, H = _make_fitted_generator(seed=501)
    cal = AnisotropicMacroCalibrator()
    clone = cal.calibrate_clone(gen, y_std[:cal_end], x[:cal_end], s[:cal_end], o[:cal_end], fit_end=fit_end, cal_end=cal_end, seed=501)

    assert cal.pc_std_scales_ is not None and cal.pc_std_scales_.shape == (3,)
    assert np.all((cal.pc_std_scales_ >= 0.55) & (cal.pc_std_scales_ <= 1.85))
    assert cal.anchor_budget_scale_ in cal.anchor_budget_grid
    assert clone.macro_cov_scale_ == 1.0
    Sig_b = clone.macro.L_blend_ @ clone.macro.L_blend_.T
    assert np.all(np.linalg.eigvalsh(0.5 * (Sig_b + Sig_b.T)) > 0.0)

    ht = HeavyTailConformalCalibrator().fit(clone, x[:cal_end], s[:cal_end], o[:cal_end], fit_end=fit_end, cal_end=cal_end, seed=501)
    assert 4.5 <= ht.nu_t_ <= 40.0
    assert ht.conf_q90_threshold_ > 0.0 and np.isfinite(ht.conf_q90_threshold_)

    # Variance-preserving check: Student-t macro rollout has matched variance (~Gaussian) and finite outputs
    xm_g, _, _, _ = clone.macro.rollout_macro_substepped(x[cal_end], x[cal_end - H], s[cal_end], s[cal_end - H], o[cal_end], n_steps=4, num_samples=800, rng=np.random.default_rng(7), stochastic=True, substep_bridge=False)
    xm_t, _, _, _ = rollout_student_t_macro(clone.macro, x[cal_end], x[cal_end - H], s[cal_end], s[cal_end - H], o[cal_end], n_steps=4, num_samples=800, rng=np.random.default_rng(8), nu_df=6.0, substep_bridge=False)
    v_g = float(np.mean(np.var(xm_g[:, -1, :], axis=0)))
    v_t = float(np.mean(np.var(xm_t[:, -1, :], axis=0)))
    assert abs(v_t - v_g) / max(v_g, 1e-6) < 0.25


def test_nis_adaptive_assimilator_inflates_on_burst_and_decays():
    gen, y_std, x, s, o, _, cal_end, H = _make_fitted_generator(seed=502)
    twin = MAGIDDigitalTwin(gen)
    base_Q = twin.Q_macro.copy()
    eng = NISAdaptiveAssimilator(twin, ema_decay=0.5, nis_threshold=1.2, beta=0.7, max_scale=4.0)
    b = twin.initial_belief_at(cal_end, y_std[: cal_end + 1], x[: cal_end + 1], s[: cal_end + 1], o[: cal_end + 1])

    # Normal block -> stays near 1.0
    b, info_norm = eng.assimilate_block(b, y_std[cal_end + 1 : cal_end + 1 + H])
    assert info_norm["assimilated"] is True
    assert 1.0 <= eng.q_scale <= 2.0

    # Large burst observation -> NIS spikes -> q_scale > 1.5
    y_burst = y_std[cal_end + 1 : cal_end + 1 + H] + 8.0
    b, info_burst = eng.assimilate_block(b, y_burst)
    assert info_burst["nis_macro"] > 5.0
    assert eng.q_scale > 1.5
    # Verify twin base Q_macro was never permanently mutated
    assert np.allclose(twin.Q_macro, base_Q)

    # Unobserved blackout blocks -> q_scale relaxes cleanly back toward 1.0
    q_peak = eng.q_scale
    for _ in range(10):
        b, _ = eng.assimilate_block(b, None)
    assert eng.q_scale < q_peak


def test_support_diagnostics_and_selector_tiers():
    rng = np.random.default_rng(601)
    T, H, d = 800, 5, 3
    x = np.cumsum(rng.normal(0.0, 0.2, size=(T, d)), axis=0)
    sel = DataSupportModelSelector(rho_low=0.55, rho_high=1.05, min_cal_origins_high=4, max_cond_high=80.0)

    # Ultra-short prefix -> Low_StochPersist
    d_low = compute_support_diagnostics(x[:50], fit_end=50, cal_end=90, step_frames=H)
    assert d_low["rho"] < 0.55
    assert sel.select_tier(d_low) == "Low_StochPersist"

    # Rich weakly-correlated prefix -> High_Integrated_D8_2
    x_iid = rng.normal(0.0, 1.0, size=(700, d))
    d_high = compute_support_diagnostics(x_iid, fit_end=500, cal_end=620, step_frames=H)
    assert d_high["rho"] >= 1.05
    assert sel.select_tier(d_high) == "High_Integrated_D8_2"

    # Limited cal origins (3 origins: 2 <= 3 < 4) -> downgrades High candidate to Medium_D5B
    d_med = compute_support_diagnostics(x_iid, fit_end=500, cal_end=545, step_frames=H)
    assert sel.select_tier(d_med) == "Medium_D5B"
