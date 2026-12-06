from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_c18b_matured_bias_tracker_card as c18b


def test_c18b_ewma_tracks_large_offset_without_008_ceiling_and_is_causal() -> None:
    # Steady 0.50 offset (>> 0.08 old ceiling) should be tracked smoothly without saturating at 0.08.
    comp = np.arange(40, 240, dtype=np.int64)
    res = np.repeat(np.asarray([[0.50, -0.35, 0.25]], dtype=np.float64), comp.size, axis=0)
    eval_u = np.asarray([100, 160, 220], dtype=np.int64)
    b = c18b.compute_causal_ewma_bias_stream(
        completion_frames=comp, residuals_3d=res, eval_origins=eval_u,
        cycle_frames=40, tau_bias_cycles=1.0, kappa_init_cycles=0.5,
        clip_vec=np.full(3, 2.0), norm_cap=1.5,
    )
    assert float(np.linalg.norm(b[-1])) > 0.45
    assert b[-1, 0] > 0.35

    # Perturbing residuals strictly after cutoff=160 cannot alter b at u <= 160.
    res_future = res.copy()
    res_future[comp > 160] += 10.0
    b_future = c18b.compute_causal_ewma_bias_stream(
        completion_frames=comp, residuals_3d=res_future, eval_origins=eval_u,
        cycle_frames=40, tau_bias_cycles=1.0, kappa_init_cycles=0.5,
        clip_vec=np.full(3, 2.0), norm_cap=1.5,
    )
    np.testing.assert_array_equal(b[:2], b_future[:2])

    # Extending evaluation origins cannot alter earlier predictions.
    b_ext = c18b.compute_causal_ewma_bias_stream(
        completion_frames=comp, residuals_3d=res, eval_origins=np.asarray([100, 160, 220, 260], dtype=np.int64),
        cycle_frames=40, tau_bias_cycles=1.0, kappa_init_cycles=0.5,
        clip_vec=np.full(3, 2.0), norm_cap=1.5,
    )
    np.testing.assert_array_equal(b, b_ext[:3])


def test_c18b_both_modes_strictly_causal_under_suffix_perturbation_and_active_beta() -> None:
    H = 2
    n_frames = 360
    alpha_huber = 0.20
    s0 = np.asarray([0.10, -0.05, 0.05], dtype=np.float64)
    # Build synthetic series with a genuine persistent offset drift so both Bias6H and Bias1H activate beta > 0.
    t = np.arange(n_frames, dtype=np.float64)
    s = np.repeat(s0[None, :], n_frames, axis=0)
    o = np.column_stack((0.08 * t, -0.06 * t, 0.04 * t))
    x = s + o
    state = {"x": x, "s": s, "o": o, "huber": {"thr": np.ones(3), "alpha": alpha_huber, "sig_fit": np.full(3, 0.2)}}
    u_nom = np.zeros(n_frames, dtype=np.float64)
    probe = c18b.h6_c11b.driver_features_step(u_nom, np.asarray([40], dtype=np.int64), H, 0.0, 20.0)
    branch = {
        "A_current": np.eye(3, dtype=np.float64),
        "B_lag": np.zeros((3, 3), dtype=np.float64),
        "G_driver": np.zeros((3, probe.shape[1]), dtype=np.float64),
        "intercept": np.zeros(3, dtype=np.float64),
    }
    rec = {"edges": np.arange(0, n_frames + 1, 20, dtype=np.int64), "u_nom": u_nom, "first_frame": 0.0, "half_period": 20.0}
    eval_u = np.asarray([180, 220, 260], dtype=np.int64)
    mid_u = 220

    def run_mode(st: dict[str, object], mode: str, ev: np.ndarray) -> dict[str, np.ndarray]:
        ctx = c18b._build_base_and_tapes(
            rec=rec, state=st, raw_branch=branch, hub_branch=branch, fit_cycles=[0, 2],
            eval_origins=ev, alpha_prior=0.5, d_scale_alpha=0.1, kappa_prior=4.0,
            cycle_frames=20, H_step=H, steps=8,
        )
        return c18b._apply_gated_bias_tracker(
            ctx=ctx, mode=mode, tau_bias_cycles=1.0, gain=1.0, kappa_beta=0.25,
            cycle_frames=20, H_step=H,
        )

    suffix_state = {"x": x.copy(), "s": s.copy(), "o": o.copy(), "huber": state["huber"]}
    suffix_state["o"][mid_u + 1 :] += np.asarray([5.0, -4.0, 3.0])
    suffix_state["x"][mid_u + 1 :] = suffix_state["s"][mid_u + 1 :] + suffix_state["o"][mid_u + 1 :]

    for mode in ("Bias6H_Direct", "Bias1H_TotalX"):
        base_out = run_mode(state, mode, eval_u)
        assert float(base_out["beta_ttt_u"][1]) > 0.0
        assert float(np.linalg.norm(base_out["bias_eval"][1])) > 0.05

        suf_out = run_mode(suffix_state, mode, eval_u)
        np.testing.assert_allclose(suf_out["bias_eval"][:2], base_out["bias_eval"][:2], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(suf_out["beta_ttt_u"][:2], base_out["beta_ttt_u"][:2], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(suf_out["pred_blend"][:2], base_out["pred_blend"][:2], rtol=1e-6, atol=1e-6)

        ext_out = run_mode(state, mode, np.asarray([180, 220, 260, 300], dtype=np.int64))
        np.testing.assert_allclose(ext_out["pred_blend"][:2], base_out["pred_blend"][:2], rtol=1e-6, atol=1e-6)
