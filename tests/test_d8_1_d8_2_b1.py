"""Phase B Batch B1 unit tests: D8.1 interruption/recovery & D8.2 controlled uncertainty."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ROUND_DIR = REPO_ROOT / "experiments" / "decoder_realization_round"
for _p in (REPO_ROOT, ROUND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import CausalHuberDecomposer, CausalPCAChart, IntegratedMAGIDGenerator, MAGIDDigitalTwin  # noqa: E402
import d0_spontaneous_world as d0s  # noqa: E402
import d8_1_interruption_recovery as d81  # noqa: E402
import d8_2_controlled_uncertainty_audit as d82  # noqa: E402


def _make_fast_world(dyn_scale: float = 1.0, obs_scale: float = 1.0, seed: int = 202):
    cfg = d0s.SpontaneousWorldConfig(C=10, d=3, T=320, dt=0.5, macro_step_frames=5)
    theta = d0s.sample_theta(np.random.default_rng(seed), cfg, epistemic_scale=0.0)
    lat = d0s._simulate_latent(theta, cfg, np.random.default_rng(seed + 10), dyn_scale=dyn_scale)
    noise = d0s._sample_obs_noise(theta, cfg, np.random.default_rng(seed + 20), obs_scale=obs_scale)
    y = lat["latent_mean"] + noise
    fit_end, cal_end = 150, 220
    chart = CausalPCAChart(dim=3).fit(y[:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=cfg.macro_step_frames)
    s, o = huber.transform(x)
    return y_std, x, s, o, chart, fit_end, cal_end, cfg.T, cfg.macro_step_frames


def test_d8_1_standard_kf_and_interruption_harness():
    y_std, x, s, o, chart, fit_end, cal_end, T, H = _make_fast_world(seed=301)
    kf = d81.StandardMacroAR1KF(step_frames=H).fit(chart, y_std[:fit_end], x[:fit_end], y_std[fit_end:cal_end], x[fit_end:cal_end])
    st0 = kf.initial_state_at(cal_end, y_std[: cal_end + 1], x[: cal_end + 1])
    st_blk, mom = kf.assimilate_block(st0, None)
    assert mom["assimilated"] is False
    st_post, info = kf.assimilate_block(st0, y_std[cal_end + 1 : cal_end + 1 + H])
    assert info["assimilated"] is True
    assert 0.0 < info["contraction_macro"] < 1.0
    assert np.isfinite(st_post["m_mean"]).all()

    res = d81._evaluate_record_interruption(
        y_std, x, s, o, chart,
        fit_end=fit_end, cal_end=cal_end, test_start=cal_end, test_end=T,
        dt=0.5, H=H, seed=301, schedule_mode="blackout_20s", mc_draws=6,
    )
    assert len(res["arms"]) == 5
    for arm_name, metrics in res["arms"].items():
        assert metrics["all_finite"] is True, f"{arm_name} produced nonfinite values"
    magi = res["arms"]["MAGI_D_BeliefState"]
    assert 0.0 < magi["posterior_contraction_macro"] < 1.0
    assert 0.0 < magi["posterior_contraction_channel"] < 1.0


def test_d8_2_p0_q_r_and_structural_shift_invariants():
    s1 = d82._audit_source1_p0(seed=20261206)
    assert s1["passed"] is True
    assert s1["end_block_assim_y_var_max_over_min"] < 1.20
    assert s1["end_block_assim_ch_max_over_min"] < 1.02

    # Fast Q and R monotonicity check on single synthetic seed
    q_vars, r_floors = [], []
    for ds in (0.5, 2.0):
        twin, y_std, x, s, o, u0, _, H = d82._fit_d0_twin(dyn_scale=ds, obs_scale=1.0, seed=401)
        b = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
        for _ in range(4):
            b, m = twin.predict_block(b)
        q_vars.append(float(np.mean(m["y_var_diag"])))
    assert q_vars[0] < q_vars[1]

    for os_val in (0.5, 2.0):
        twin, _, _, _, _, _, _, _ = d82._fit_d0_twin(dyn_scale=1.0, obs_scale=os_val, seed=402)
        r_floors.append(float(np.mean(twin.nu_var)))
    assert 0.0 < r_floors[0] < r_floors[1]

    s5 = d82._audit_source5_structural_error(seed=20261206)
    assert s5["passed"] is True
    assert s5["nis_elevation_ratio"] > 1.5
