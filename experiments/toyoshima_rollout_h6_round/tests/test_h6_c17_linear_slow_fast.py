from __future__ import annotations

import math

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h6_c17_linear_slow_fast_card as h6_c17
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c13_gate_ttt_factorial_card as h6_c13
import h6_c9_self_contained_kimi_ttt_card as h6_c9
import h6_c8_zero_noise_blend_card as h6_c8


def test_linear_adapter_reproduces_known_macro_path_and_zero_score() -> None:
    H = 2
    T = 96
    A = np.eye(3, dtype=np.float64) * 0.35
    B = np.eye(3, dtype=np.float64) * 0.10
    G = np.zeros((3, H + 8), dtype=np.float64)
    intercept = np.asarray([0.20, -0.10, 0.05], dtype=np.float64)
    sde = h6_c17._build_linear_sde(A, B, G, intercept, np.eye(3, dtype=np.float64), 6 + H + 8)

    state = np.zeros((T, 3), dtype=np.float64)
    state[0] = [0.1, -0.2, 0.3]
    state[H] = [-0.1, 0.15, 0.25]
    for macro_idx in range(2, T // H):
        state[macro_idx * H] = (
            intercept
            + A @ state[(macro_idx - 1) * H]
            + B @ state[(macro_idx - 2) * H]
        )
    origins = np.asarray([20, 40], dtype=np.int64)
    driver = np.zeros(T, dtype=np.float64)
    predicted = h6_c11b.rollout_macro_sde_det_step(
        sde=sde,
        state_all=state,
        u_nom=driver,
        origins=origins,
        first_frame=0.0,
        half_period=math.inf,
        H_step=H,
        steps=8,
        eval_dim=3,
    )
    expected = np.concatenate(
        [state[origins + j * H] for j in range(1, 9)], axis=1
    )
    np.testing.assert_allclose(predicted, expected, rtol=1e-6, atol=1e-6)

    score = h6_c8.score_deterministic_windows(
        pred_24=predicted,
        tgt_24=expected,
        cids=np.asarray([0, 0], dtype=np.int64),
        cycle_range=(0, 1),
    )
    assert score["W_46"]["cycle_equal_summary"]["trace_S_E"] < 1e-12
    assert score["W_68"]["cycle_equal_summary"]["trace_S_E"] < 1e-12


def _stream_cache(stream_origins: np.ndarray, eval_origins: np.ndarray, raw_err: float, hub_err: float, raw_pred: float, hub_pred: float) -> dict[str, object]:
    raw_e = np.full((stream_origins.size, 9), raw_err, dtype=np.float64)
    hub_e = np.full((stream_origins.size, 9), hub_err, dtype=np.float64)
    return {
        "pred_raw": np.full((eval_origins.size, 24), raw_pred, dtype=np.float64),
        "pred_hub": np.full((eval_origins.size, 24), hub_pred, dtype=np.float64),
        "stream_context": {
            "stream_origins": stream_origins,
            "e_raw_stream": raw_e,
            "e_hub_stream": hub_e,
            "err_raw_sq": np.sum(raw_e * raw_e, axis=1),
            "err_hub_sq": np.sum(hub_e * hub_e, axis=1),
            "err_cross": np.sum(raw_e * hub_e, axis=1),
        },
    }


def _causal_gates(res_no: dict[str, object], res_bias: dict[str, object], eval_origins: np.ndarray) -> tuple[dict[str, object], dict[str, object]]:
    no_bias = h6_c13.evaluate_decoupled_dual_gate_step(
        alpha_mode="plain_ewma",
        zeta_mode="plain_ewma",
        res_3d=res_no,
        res_z=res_no,
        eval_origins=eval_origins,
        d_scale_alpha=20.0,
        d_scale_zeta=0.0,
        alpha_pre=0.4,
        zeta_pre=0.0,
        cycle_frames=20,
        H_step=2,
        kappa_prior=4.0,
        gamma_surp_alpha=0.0,
        kappa_zeta=4.0,
    )
    with_bias = h6_c13.evaluate_decoupled_dual_gate_step(
        alpha_mode="plain_ewma",
        zeta_mode="plain_ewma",
        res_3d=res_bias,
        res_z=res_bias,
        eval_origins=eval_origins,
        d_scale_alpha=20.0,
        d_scale_zeta=0.0,
        alpha_pre=0.4,
        zeta_pre=0.0,
        cycle_frames=20,
        H_step=2,
        kappa_prior=4.0,
        gamma_surp_alpha=0.0,
        kappa_zeta=4.0,
    )
    gated = h6_c13.apply_common_causal_beta_gate_step(
        dual_noW=no_bias,
        dual_withW=with_bias,
        stream_origins=res_no["stream_context"]["stream_origins"],
        eval_origins=eval_origins,
        cycle_frames=20,
        H_step=2,
        kappa_beta=1.0,
        d_scale_beta_floor=0.05,
    )
    return no_bias, gated


def test_active_alpha_beta_and_bias_updates_are_future_invariant() -> None:
    stream_origins = np.arange(20, 141, dtype=np.int64)
    eval_origins = np.asarray([100, 120, 140], dtype=np.int64)
    no_base = _stream_cache(stream_origins, eval_origins, 1.0, 0.6, 0.0, 1.0)
    bias_base = _stream_cache(stream_origins, eval_origins, 0.4, 0.2, 0.0, 0.7)
    alpha_base, beta_base = _causal_gates(no_base, bias_base, eval_origins)
    alpha_values = np.asarray(alpha_base["alpha_3d_eval"], dtype=np.float64)
    beta_values = np.asarray(beta_base["beta_ttt_u"], dtype=np.float64)
    assert alpha_values[0] > 0.0
    assert abs(alpha_values[0] - 0.4) > 1e-6
    assert beta_values[0] > 0.0
    assert abs(beta_base["pred_blend"][0] - alpha_base["pred_blend"][0]).max() > 1e-8

    # A W_s bias-only update is active, but future 1-step residuals cannot alter earlier weights.
    update_origins = np.arange(2, 202, dtype=np.int64)
    features = np.ones((update_origins.size, 1), dtype=np.float64)
    residuals = np.full((update_origins.size, 3), 0.1, dtype=np.float64)
    weight_eval_origins = np.asarray([60, 100, 140], dtype=np.int64)
    weights_base = h6_c11b._update_kimi_delta_stream_step(
        origins=update_origins,
        k_feat=features,
        r_err=residuals,
        adapt_start_frame=20,
        eval_origins=weight_eval_origins,
        H_step=2,
        d_out=3,
        d_phi=1,
        eta_ttt=0.15,
        lambda_forget=h6_c9.LAMBDA_FORGET_TTT,
        w_clip_norm=h6_c9.DELTA_MAX_TTT,
    )
    assert float(np.max(np.abs(weights_base[1]))) > 0.0

    cutoff = int(eval_origins[0])
    future_stream = stream_origins + 6 * 2 > cutoff
    no_future = _stream_cache(stream_origins, eval_origins, 1.0, 0.6, 0.0, 1.0)
    bias_future = _stream_cache(stream_origins, eval_origins, 0.4, 0.2, 0.0, 0.7)
    bias_ctx = bias_future["stream_context"]
    bias_ctx["e_raw_stream"][future_stream] += 50.0
    bias_ctx["e_hub_stream"][future_stream] += 50.0
    bias_ctx["err_raw_sq"] = np.sum(bias_ctx["e_raw_stream"] ** 2, axis=1)
    bias_ctx["err_hub_sq"] = np.sum(bias_ctx["e_hub_stream"] ** 2, axis=1)
    bias_ctx["err_cross"] = np.sum(bias_ctx["e_raw_stream"] * bias_ctx["e_hub_stream"], axis=1)
    alpha_future, beta_future = _causal_gates(no_future, bias_future, eval_origins)
    np.testing.assert_array_equal(alpha_values[0], alpha_future["alpha_3d_eval"][0])
    np.testing.assert_array_equal(beta_values[0], beta_future["beta_ttt_u"][0])

    residuals_future = residuals.copy()
    residuals_future[update_origins > cutoff] += 9.0
    weights_future = h6_c11b._update_kimi_delta_stream_step(
        origins=update_origins,
        k_feat=features,
        r_err=residuals_future,
        adapt_start_frame=20,
        eval_origins=weight_eval_origins,
        H_step=2,
        d_out=3,
        d_phi=1,
        eta_ttt=0.15,
        lambda_forget=h6_c9.LAMBDA_FORGET_TTT,
        w_clip_norm=h6_c9.DELTA_MAX_TTT,
    )
    np.testing.assert_array_equal(weights_base[:2], weights_future[:2])
