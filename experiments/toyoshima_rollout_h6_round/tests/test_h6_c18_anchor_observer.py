from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h6_c18_anchor_observer_card as h6_c18


def test_anchor_paths_distinguish_zero_offset_and_drift_propagation() -> None:
    H = 2
    s0 = np.asarray([[0.4, -0.3, 0.2]], dtype=np.float64)
    o0 = np.asarray([[3.0, -2.0, 1.0]], dtype=np.float64)
    s_traj = np.asarray(
        [[0.5, -0.2, 0.1, 0.6, -0.1, 0.0, 0.7, 0.0, -0.1, 0.8, 0.1, -0.2]],
        dtype=np.float64,
    )
    threshold = np.asarray([0.6, 0.4, 0.5], dtype=np.float64)
    base_o = h6_c18._huber_anchor_path(
        s0=s0, o0=o0, s_trajectory=s_traj, threshold=threshold, alpha=0.25, H_step=H,
    )
    base = s_traj + base_o
    zero = np.zeros((1, 3), dtype=np.float64)
    np.testing.assert_array_equal(h6_c18.apply_anchor_correction(base, zero, "offset"), base)
    np.testing.assert_array_equal(h6_c18.apply_anchor_correction(base, zero, "drift"), base)

    b_u = np.asarray([[0.2, -0.1, 0.05]], dtype=np.float64)
    offset = h6_c18.apply_anchor_correction(base, b_u, "offset")
    drift = h6_c18.apply_anchor_correction(base, b_u, "drift")
    offset_gains = h6_c18.anchor_gains("offset", 4)
    drift_gains = h6_c18.anchor_gains("drift", 4)
    np.testing.assert_array_equal(offset_gains, np.ones(4))
    np.testing.assert_allclose(drift_gains, [1.0, 1.9, 2.71, 3.439], rtol=0.0, atol=1e-14)
    for k in range(4):
        np.testing.assert_allclose(offset[:, 3 * k : 3 * (k + 1)] - base[:, 3 * k : 3 * (k + 1)], b_u)
        np.testing.assert_allclose(
            drift[:, 3 * k : 3 * (k + 1)] - base[:, 3 * k : 3 * (k + 1)],
            drift_gains[k] * b_u,
        )
    assert not np.allclose(offset[:, 3:6], drift[:, 3:6])


def _synthetic_anchor_series(n_frames: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n_frames, dtype=np.float64)
    s = np.column_stack((0.15 + 0.001 * t, -0.08 + 0.0005 * t, 0.03 - 0.0002 * t))
    o = np.zeros_like(s)
    alpha = 0.12
    threshold = np.asarray([0.5, 0.4, 0.3], dtype=np.float64)
    residual = np.asarray([0.025, -0.012, 0.018], dtype=np.float64)
    for tau in range(H, n_frames):
        o[tau] = o[tau - H] + H * alpha * np.clip(s[tau - H], -threshold, threshold) + residual
    return s, o


def test_matured_observer_stream_is_rebuilt_from_o_s_and_future_invariant() -> None:
    H = 4
    alpha = 0.12
    threshold = np.asarray([0.5, 0.4, 0.3], dtype=np.float64)
    clip_limit = np.asarray([0.2, 0.2, 0.2], dtype=np.float64)
    s, o = _synthetic_anchor_series(88, H)
    eval_origins = np.asarray([24, 36, 48], dtype=np.int64)
    kwargs = {
        "H_step": H,
        "alpha_huber": alpha,
        "threshold": threshold,
        "clip_limit": clip_limit,
        "adapt_start_frame": 2 * H,
        "eval_origins": eval_origins,
        "eta": 0.15,
    }
    weights = h6_c18.observer_weights_from_arrays(o=o, s=s, **kwargs)
    assert np.linalg.norm(weights[-1]) > 0.0

    # Editing observations strictly after u cannot change b_u or any earlier b.
    altered_future = o.copy()
    altered_future[49:] += np.asarray([20.0, -30.0, 40.0])
    weights_after_edit = h6_c18.observer_weights_from_arrays(o=altered_future, s=s, **kwargs)
    np.testing.assert_array_equal(weights_after_edit, weights)

    # Appending a later evaluation horizon also leaves already-issued observer states unchanged.
    n_more = 12
    s_extended = np.concatenate((s, np.repeat(s[-1:, :], n_more, axis=0)), axis=0)
    o_extended = np.zeros_like(s_extended)
    o_extended[: len(o)] = o
    for tau in range(len(o), len(o_extended)):
        o_extended[tau] = (
            o_extended[tau - H]
            + H * alpha * np.clip(s_extended[tau - H], -threshold, threshold)
            + np.asarray([0.025, -0.012, 0.018])
        )
    extended_eval = np.asarray([24, 36, 48, 64], dtype=np.int64)
    extended = h6_c18.observer_weights_from_arrays(
        o=o_extended, s=s_extended, **{**kwargs, "eval_origins": extended_eval},
    )
    np.testing.assert_array_equal(extended[: len(eval_origins)], weights)


def test_serving_gates_at_active_midpoint_are_causal_under_suffix_and_horizon_changes() -> None:
    H = 2
    n_frames = 360
    alpha_huber = 0.25
    s0 = np.asarray([0.16, -0.12, 0.08], dtype=np.float64)
    drift_per_H = np.asarray([0.04, -0.02, 0.03], dtype=np.float64)
    s = np.repeat(s0[None, :], n_frames, axis=0)
    o = np.arange(n_frames, dtype=np.float64)[:, None] * (
        alpha_huber * s0 + drift_per_H / H
    )[None, :]
    x = s + o
    threshold = np.ones(3, dtype=np.float64)
    state = {
        "x": x,
        "s": s,
        "o": o,
        "huber": {"thr": threshold, "alpha": alpha_huber, "sig_fit": np.full(3, 0.1)},
    }
    u_nom = np.zeros(n_frames, dtype=np.float64)
    probe_driver = h6_c18.h6_c11b.driver_features_step(
        u_nom, np.asarray([40], dtype=np.int64), H, 0.0, 20.0,
    )
    branch = {
        "A_current": np.eye(3, dtype=np.float64),
        "B_lag": np.zeros((3, 3), dtype=np.float64),
        "G_driver": np.zeros((3, probe_driver.shape[1]), dtype=np.float64),
        "intercept": np.zeros(3, dtype=np.float64),
    }
    rec = {
        "edges": np.arange(0, n_frames + 1, 20, dtype=np.int64),
        "u_nom": u_nom,
        "first_frame": 0.0,
        "half_period": 20.0,
    }
    eval_origins = np.asarray([200, 240, 280], dtype=np.int64)
    middle_u = 240
    adapt_start = max(int(rec["edges"][2]), 2 * H)

    def serve(test_state: dict[str, object], eval_u: np.ndarray) -> dict[str, object]:
        cache = h6_c18._prediction_cache(
            state=test_state,
            rec=rec,
            raw_branch=branch,
            hub_branch=branch,
            fit_cycles=[0, 2],
            eval_origins=eval_u,
            H_step=H,
            steps=8,
        )
        tape_u, residuals = h6_c18.anchor_residual_tape(
            test_state["o"], test_state["s"], H, alpha_huber, threshold,
        )
        weights = h6_c18._weight_stream_from_tape(
            tape_origins=tape_u,
            residuals=residuals,
            eval_origins=cache["all_origins"],
            adapt_start_frame=adapt_start,
            H_step=H,
            eta=0.15,
            clip_limit=np.full(3, 0.2, dtype=np.float64),
        )
        noadapt_res = h6_c18._residual_cache(cache, cache["hub_all"], test_state["x"], H)
        noadapt = h6_c18._dual_gate(
            residual=noadapt_res,
            eval_origins=eval_u,
            alpha_pre=0.4,
            d_scale_alpha=0.01,
            kappa_prior=4.0,
            cycle_frames=20,
            H_step=H,
        )
        hub_observer = h6_c18.apply_anchor_correction(cache["hub_all"], weights, "drift")
        observer_res = h6_c18._residual_cache(cache, hub_observer, test_state["x"], H)
        observer = h6_c18._dual_gate(
            residual=observer_res,
            eval_origins=eval_u,
            alpha_pre=0.4,
            d_scale_alpha=0.01,
            kappa_prior=4.0,
            cycle_frames=20,
            H_step=H,
        )
        beta = h6_c18._beta_gate(
            noadapt=noadapt,
            adapted=observer,
            stream_origins=cache["stream_origins"],
            eval_origins=eval_u,
            cycle_frames=20,
            H_step=H,
            kappa_beta=0.25,
        )
        mid_pos = int(np.searchsorted(eval_u, middle_u))
        all_pos = int(np.searchsorted(cache["all_origins"], middle_u))
        return {
            "weights_at_midpoint": weights[all_pos],
            "alpha_noadapt": float(noadapt["alpha_3d_eval"][mid_pos]),
            "alpha_observer": float(observer["alpha_3d_eval"][mid_pos]),
            "beta": float(beta["beta_ttt_u"][mid_pos]),
            "pred_noadapt": noadapt["pred_blend"][mid_pos],
            "pred_gated": beta["pred_blend"][mid_pos],
            "stream_origins": cache["stream_origins"],
            "hub_errors": noadapt_res["stream_context"]["e_hub_stream"],
        }

    base = serve(state, eval_origins)
    assert np.linalg.norm(base["weights_at_midpoint"]) > 0.0
    assert 0.0 <= base["alpha_noadapt"] <= 1.0
    assert 0.0 <= base["alpha_observer"] <= 1.0
    assert not np.isclose(base["alpha_noadapt"], 0.4, atol=1e-4)
    assert base["beta"] > 0.0
    assert np.linalg.norm(base["pred_gated"] - base["pred_noadapt"]) > 1e-6

    # Future observations and future targets alter suffix residuals, but not the served prefix.
    cutoff = middle_u
    suffix = {
        "x": x.copy(),
        "s": s.copy(),
        "o": o.copy(),
        "huber": state["huber"],
    }
    suffix["s"][cutoff + 1 :] += np.asarray([0.2, -0.1, 0.05])
    suffix["o"][cutoff + 1 :] += np.asarray([2.0, -1.5, 1.0])
    suffix["x"][cutoff + 1 :] = suffix["s"][cutoff + 1 :] + suffix["o"][cutoff + 1 :]
    changed = serve(suffix, eval_origins)
    suffix_mask = base["stream_origins"] > cutoff - 6 * H
    assert np.linalg.norm(changed["hub_errors"][suffix_mask] - base["hub_errors"][suffix_mask]) > 0.0
    np.testing.assert_allclose(changed["weights_at_midpoint"], base["weights_at_midpoint"], rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(changed["alpha_noadapt"], base["alpha_noadapt"], rtol=1e-6, atol=2e-6)
    np.testing.assert_allclose(changed["alpha_observer"], base["alpha_observer"], rtol=1e-6, atol=2e-6)
    np.testing.assert_allclose(changed["beta"], base["beta"], rtol=1e-6, atol=2e-6)
    np.testing.assert_allclose(changed["pred_gated"], base["pred_gated"], rtol=1e-6, atol=2e-6)

    # Extending the eval horizon preserves the intermediate b_u, alpha, beta, and gated forecast.
    extended = serve(state, np.asarray([200, 240, 280, 320], dtype=np.int64))
    np.testing.assert_allclose(extended["weights_at_midpoint"], base["weights_at_midpoint"], rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(extended["alpha_noadapt"], base["alpha_noadapt"], rtol=1e-6, atol=2e-6)
    np.testing.assert_allclose(extended["alpha_observer"], base["alpha_observer"], rtol=1e-6, atol=2e-6)
    np.testing.assert_allclose(extended["beta"], base["beta"], rtol=1e-6, atol=2e-6)
    np.testing.assert_allclose(extended["pred_gated"], base["pred_gated"], rtol=1e-6, atol=2e-6)
