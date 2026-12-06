"""H6-C13: 3x2 Gate x TTT Factorial Ablation & Mechanism Attribution Card.

Scientific question:
  Under shared backbones, SelfZ operator (C_sh), driver features, and strictly causal
  feedback timing (v + 6H <= u), does the C12 structural alpha-gate (D_mean/V_cen burst
  guard + prior-regret filter + surprise relaxation) add genuine W_46 tr(S_E) benefit
  over a plain causal regularized EWMA convex gate, and does any gain depend on TTT?

Key anti-confound design (avoiding C12 cross-layer gamma_surp coupling):
  - All 3 alpha-gate families (Fixed, PlainEWMA, C12Structural) are decoupled from
    gamma_surp at the zeta and beta layers, which share identical causal EWMA rules:
      * w_zeta_u: plain causal regularized EWMA (gamma_surp=0) with kappa_zeta
      * beta_ttt_u: zero-prior-trust causal 6H self-validation EWMA (gamma_surp=0)
        using causal running prefix mean d_scale_stream (floor=0.05) with kappa_beta.
  - Bridge diagnostics also record:
      * FixedAlpha + PlainZetaEWMA (isolating dynamic alpha vs dynamic w_zeta), and
      * Original C12 coupled Arms 3 & 4 (with gamma_surp shared across alpha/zeta/beta).
  - Track A (Structural Ablation): fixed parameters + shared fast-weight streams; swaps
    only the alpha update formula.
  - Track B (Fair Method Comparison): each gate row optimizes its own hyperparameters on
    the exact same inner.val prefix and existing parameter grids (no grid expansion).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_c2_late_target_baseline_card as h6_c2
import h6_c4_zero_dc_exogenous_card as h6_c4
import h6_c5_ito_consistent_state_card as h6_c5
import h6_c6_gated_multiscale_ito_card as h6_c6
import h6_c8_zero_noise_blend_card as h6_c8
import h6_c9_self_contained_kimi_ttt_card as h6_c9
import h6_c10_closed_loop_fullz_ttt_card as h6_c10
import h6_c11_closed_loop_surprise_ttt_card as h6_c11
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c12_inphase_structural_ttt_card as h6_c12
import h6_late_path_replication_card as h6_late

DEFAULT_C13_BM_RESULTS = ROUND_DIR / "c13_benchmark_factorial_results.json"
DEFAULT_C13_EXT_RESULTS = ROUND_DIR / "c13_external_factorial_results.json"

ARM_ORDER_TRACK_A = (
    "C13_Ref_Arm1_3D_Frozen",
    "C13A_FixedAlpha_NoTTT_Arm2",
    "C13A_FixedAlpha_TTT",
    "C13A_PlainEWMA_NoTTT",
    "C13A_PlainEWMA_TTT",
    "C13A_StructAlpha_NoTTT",
    "C13A_StructAlpha_TTT",
    "C13A_Bridge_FixedAlpha_PlainZeta_NoTTT",
    "C13A_Bridge_FixedAlpha_PlainZeta_TTT",
    "C13_Ref_C12Orig_Arm3",
    "C13_Ref_C12Orig_Arm4",
)

ARM_ORDER_TRACK_B = (
    "C13_Ref_Arm1_3D_Frozen",
    "C13B_FixedAlpha_NoTTT_Arm2",
    "C13B_FixedAlpha_TTT",
    "C13B_PlainEWMA_NoTTT",
    "C13B_PlainEWMA_TTT",
    "C13B_StructAlpha_NoTTT",
    "C13B_StructAlpha_TTT",
)


def frozen_protocol_descriptor() -> dict[str, Any]:
    """Return deterministic descriptor + SHA256 lock of the C13 factorial experiment."""
    spec = {
        "schema": "omp.toyoshima.rollout_h6_c13_factorial_lock.v1",
        "c12_protocol_sha256": h6_c12.frozen_protocol_descriptor()["protocol_sha256"],
        "common_zeta_rule": "plain_causal_ewma_gamma0",
        "common_beta_rule": "plain_causal_prefix_selfval_gamma0_prior0",
        "tau_gate_cycles": h6_c12.TAU_GATE_C12,
        "alpha_surp_thresh_struct": h6_c12.SURP_THRESH_C12,
        "b_cen_thresh_struct": h6_c12.B_CEN_THRESH_C12,
        "kappa_prior_grid": list(h6_c12.KAPPA_PRIOR_GRID_C12),
        "gamma_surp_grid_struct": list(h6_c12.GAMMA_SURP_GRID_C12),
        "kappa_zeta_grid": list(h6_c12.KAPPA_ZETA_GRID_C12),
        "eta_s_grid": list(h6_c12.ETA_S_GRID_C12),
        "eta_h_grid": list(h6_c12.ETA_H_GRID_C12),
        "kappa_beta_grid": list(h6_c12.KAPPA_BETA_GRID_C12),
        "c_sh_modes": list(h6_c12.C_SH_MODES_C12),
        "lam_sh_grid": list(h6_c12.LAM_SH_GRID_C12),
        "zeta_grid": list(h6_c12.ZETA_GRID_C12),
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


def compute_plain_ewma_gate_step(
    *,
    eval_origins: np.ndarray,
    stream_origins: np.ndarray,
    err_a_sq: np.ndarray,
    err_b_sq: np.ndarray,
    err_cross: np.ndarray,
    d_scale: float,
    prior_weight_val: float,
    cycle_frames: int,
    H_step: int,
    kappa_prior: float,
    tau_gate_cycles: float = h6_c12.TAU_GATE_C12,
    d_scale_stream: np.ndarray | None = None,
    scale_floor: float = 1e-4,
) -> np.ndarray:
    """Strictly causal plain regularized EWMA convex gate (zero burst guard/regret/surprise relaxation)."""
    return h6_c11b.compute_surprise_adaptive_gate_step(
        eval_origins=eval_origins,
        stream_origins=stream_origins,
        err_a_sq=err_a_sq,
        err_b_sq=err_b_sq,
        err_cross=err_cross,
        d_scale=d_scale,
        prior_weight_val=prior_weight_val,
        cycle_frames=cycle_frames,
        H_step=H_step,
        kappa_prior=kappa_prior,
        gamma_surp=0.0,
        tau_gate_cycles=tau_gate_cycles,
        surp_thresh=0.50,
        d_scale_stream=d_scale_stream,
        scale_floor=scale_floor,
    )


def _eval_alpha_gate_vector(
    *,
    alpha_mode: str,
    eval_origins: np.ndarray,
    sc: Mapping[str, Any],
    d_scale_alpha: float,
    alpha_pre: float,
    cycle_frames: int,
    H_step: int,
    kappa_prior: float,
    gamma_surp: float,
    cal_end_frame: int,
) -> np.ndarray:
    """Compute alpha_u vector for one stream under 'fixed', 'plain_ewma', or 'c12_structural'."""
    if alpha_mode == "fixed":
        return np.full(eval_origins.size, float(alpha_pre), dtype=np.float64)
    st_orig = sc["stream_origins"]
    if alpha_mode == "plain_ewma":
        return compute_plain_ewma_gate_step(
            eval_origins=eval_origins, stream_origins=st_orig,
            err_a_sq=sc["err_raw_sq"], err_b_sq=sc["err_hub_sq"], err_cross=sc["err_cross"],
            d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames,
            H_step=H_step, kappa_prior=kappa_prior, tau_gate_cycles=h6_c12.TAU_GATE_C12,
        )
    if alpha_mode == "c12_structural":
        return h6_c12.compute_c12_structural_gate_step(
            eval_origins=eval_origins, stream_origins=st_orig,
            e_a_stream=sc["e_raw_stream"], e_b_stream=sc["e_hub_stream"],
            err_a_sq=sc["err_raw_sq"], err_b_sq=sc["err_hub_sq"], err_cross=sc["err_cross"],
            d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames,
            H_step=H_step, kappa_prior=kappa_prior, gamma_surp=gamma_surp, cal_end_frame=cal_end_frame,
        )
    raise ValueError(f"Unknown alpha_mode: {alpha_mode}")


def evaluate_decoupled_dual_gate_step(
    *,
    alpha_mode: str,
    zeta_mode: str,
    res_3d: Mapping[str, Any],
    res_z: Mapping[str, Any],
    eval_origins: np.ndarray,
    d_scale_alpha: float,
    d_scale_zeta: float,
    alpha_pre: float,
    zeta_pre: float,
    cycle_frames: int,
    H_step: int,
    kappa_prior: float,
    gamma_surp_alpha: float,
    kappa_zeta: float,
    cal_end_frame: int = 0,
) -> dict[str, Any]:
    """Compute dual-gate blend with explicit alpha_mode and fixed common zeta_mode."""
    if alpha_mode not in ("fixed", "plain_ewma", "c12_structural"):
        raise ValueError(f"Invalid alpha_mode: {alpha_mode}")
    if zeta_mode not in ("fixed_one", "plain_ewma"):
        raise ValueError(f"Invalid zeta_mode: {zeta_mode}")

    sc3, scz = res_3d["stream_context"], res_z["stream_context"]
    st_orig = sc3["stream_origins"]

    alpha_3d_eval = _eval_alpha_gate_vector(
        alpha_mode=alpha_mode, eval_origins=eval_origins, sc=sc3,
        d_scale_alpha=d_scale_alpha, alpha_pre=alpha_pre, cycle_frames=cycle_frames,
        H_step=H_step, kappa_prior=kappa_prior, gamma_surp=gamma_surp_alpha, cal_end_frame=cal_end_frame,
    )
    blend_3d_eval = (1.0 - alpha_3d_eval[:, None]) * res_3d["pred_raw"] + alpha_3d_eval[:, None] * res_3d["pred_hub"]

    alpha_z_eval = _eval_alpha_gate_vector(
        alpha_mode=alpha_mode, eval_origins=eval_origins, sc=scz,
        d_scale_alpha=d_scale_alpha, alpha_pre=alpha_pre, cycle_frames=cycle_frames,
        H_step=H_step, kappa_prior=kappa_prior, gamma_surp=gamma_surp_alpha, cal_end_frame=cal_end_frame,
    )
    blend_z_eval = (1.0 - alpha_z_eval[:, None]) * res_z["pred_raw"] + alpha_z_eval[:, None] * res_z["pred_hub"]

    if st_orig.size > 0:
        alpha_3d_st = _eval_alpha_gate_vector(
            alpha_mode=alpha_mode, eval_origins=st_orig, sc=sc3,
            d_scale_alpha=d_scale_alpha, alpha_pre=alpha_pre, cycle_frames=cycle_frames,
            H_step=H_step, kappa_prior=kappa_prior, gamma_surp=gamma_surp_alpha, cal_end_frame=cal_end_frame,
        )
        e_3d = (1.0 - alpha_3d_st[:, None]) * sc3["e_raw_stream"] + alpha_3d_st[:, None] * sc3["e_hub_stream"]
    else:
        e_3d = np.empty((0, 9), dtype=np.float64)

    if abs(float(zeta_pre)) <= 0.0:
        return {
            "pred_blend": blend_3d_eval,
            "alpha_3d_eval": alpha_3d_eval,
            "alpha_z_eval": alpha_z_eval,
            "w_zeta_u": np.zeros(eval_origins.size, dtype=np.float64),
            "e_dual_stream": e_3d,
        }

    if st_orig.size > 0:
        alpha_z_st = _eval_alpha_gate_vector(
            alpha_mode=alpha_mode, eval_origins=st_orig, sc=scz,
            d_scale_alpha=d_scale_alpha, alpha_pre=alpha_pre, cycle_frames=cycle_frames,
            H_step=H_step, kappa_prior=kappa_prior, gamma_surp=gamma_surp_alpha, cal_end_frame=cal_end_frame,
        )
        e_z = (1.0 - alpha_z_st[:, None]) * scz["e_raw_stream"] + alpha_z_st[:, None] * scz["e_hub_stream"]
    else:
        e_z = np.empty((0, 9), dtype=np.float64)

    if zeta_mode == "fixed_one":
        w_zeta_u = np.ones(eval_origins.size, dtype=np.float64)
        pred_blend = blend_z_eval
        e_dual_stream = e_z
    else:
        if st_orig.size > 0:
            err_3d_sq = np.sum(e_3d * e_3d, axis=1)
            err_z_sq = np.sum(e_z * e_z, axis=1)
            err_cross_z = np.sum(e_3d * e_z, axis=1)
            w_zeta_st = compute_plain_ewma_gate_step(
                eval_origins=st_orig, stream_origins=st_orig,
                err_a_sq=err_3d_sq, err_b_sq=err_z_sq, err_cross=err_cross_z,
                d_scale=d_scale_zeta, prior_weight_val=1.0, cycle_frames=cycle_frames,
                H_step=H_step, kappa_prior=kappa_zeta, tau_gate_cycles=h6_c12.TAU_GATE_C12,
            )
            e_dual_stream = (1.0 - w_zeta_st[:, None]) * e_3d + w_zeta_st[:, None] * e_z
        else:
            err_3d_sq = err_z_sq = err_cross_z = np.empty(0, dtype=np.float64)
            e_dual_stream = np.empty((0, 9), dtype=np.float64)
        w_zeta_u = compute_plain_ewma_gate_step(
            eval_origins=eval_origins, stream_origins=st_orig,
            err_a_sq=err_3d_sq, err_b_sq=err_z_sq, err_cross=err_cross_z,
            d_scale=d_scale_zeta, prior_weight_val=1.0, cycle_frames=cycle_frames,
            H_step=H_step, kappa_prior=kappa_zeta, tau_gate_cycles=h6_c12.TAU_GATE_C12,
        )
        pred_blend = (1.0 - w_zeta_u[:, None]) * blend_3d_eval + w_zeta_u[:, None] * blend_z_eval

    return {
        "pred_blend": pred_blend,
        "alpha_3d_eval": alpha_3d_eval,
        "alpha_z_eval": alpha_z_eval,
        "w_zeta_u": w_zeta_u,
        "e_dual_stream": e_dual_stream,
    }


def apply_common_causal_beta_gate_step(
    *,
    dual_noW: Mapping[str, Any],
    dual_withW: Mapping[str, Any],
    stream_origins: np.ndarray,
    eval_origins: np.ndarray,
    cycle_frames: int,
    H_step: int,
    kappa_beta: float,
    d_scale_beta_floor: float = 0.05,
) -> dict[str, Any]:
    """Common decoupled causal 6H self-validation beta gate (gamma_beta=0.0, prior_weight_val=0.0)."""
    if stream_origins.size > 0:
        e_pre, e_ttt = dual_noW["e_dual_stream"], dual_withW["e_dual_stream"]
        err_pre_sq = np.sum(e_pre * e_pre, axis=1)
        err_ttt_sq = np.sum(e_ttt * e_ttt, axis=1)
        err_cross = np.sum(e_pre * e_ttt, axis=1)
        d_scale_stream = np.sum((e_ttt - e_pre) ** 2, axis=1)
    else:
        err_pre_sq = err_ttt_sq = err_cross = d_scale_stream = np.empty(0, dtype=np.float64)

    beta_u = compute_plain_ewma_gate_step(
        eval_origins=eval_origins,
        stream_origins=stream_origins,
        err_a_sq=err_pre_sq,
        err_b_sq=err_ttt_sq,
        err_cross=err_cross,
        d_scale=float(d_scale_beta_floor),
        prior_weight_val=h6_c12.BETA_PRIOR_WEIGHT_C12,
        cycle_frames=cycle_frames,
        H_step=H_step,
        kappa_prior=kappa_beta,
        tau_gate_cycles=h6_c12.TAU_GATE_C12,
        d_scale_stream=d_scale_stream,
        scale_floor=float(d_scale_beta_floor),
    )
    pred_final = (1.0 - beta_u[:, None]) * dual_noW["pred_blend"] + beta_u[:, None] * dual_withW["pred_blend"]
    return {"pred_blend": pred_final, "beta_ttt_u": beta_u}


def _select_ttt_for_dual_policy(
    *,
    alpha_mode: str,
    zeta_mode: str,
    dual_noW: Mapping[str, Any],
    val_mse_noW: float,
    cache_3d: Mapping[float, Mapping[str, Any]],
    cache_z: Mapping[tuple[float, float], Mapping[str, Any]],
    iv6: np.ndarray,
    ivc6: np.ndarray,
    tgt_x_val: np.ndarray,
    in_val_rng: Sequence[int],
    d_scale_alpha_in: float,
    d_scale_zeta_in: float,
    alpha_in_cal: float,
    zeta_pre: float,
    cycle_frames: int,
    Hs: int,
    kappa_prior: float,
    gamma_surp_alpha: float,
    kappa_zeta: float,
    cal_end_in: int,
) -> dict[str, Any]:
    """Select (eta_s, eta_h, kappa_beta) on inner.val for any fixed (alpha_mode, zeta_mode) policy."""
    s0, s1 = h6_c11b.WINDOWS["W_46"]
    stream_orig_in = cache_3d[0.0]["stream_context"]["stream_origins"]
    best_a4: tuple[tuple[float, float, float, float], dict[str, Any]] | None = None
    eh_opts = h6_c12.ETA_H_GRID_C12 if abs(float(zeta_pre)) > 0.0 else (0.0,)
    for es in h6_c12.ETA_S_GRID_C12:
        for eh in eh_opts:
            if float(es) == 0.0 and float(eh) == 0.0:
                mv0 = float(val_mse_noW)
                k0 = (mv0, -float(h6_c12.KAPPA_BETA_GRID_C12[-1]), 0.0, 0.0)
                if best_a4 is None or k0 < (best_a4[0][0] - 1e-12, best_a4[0][1], best_a4[0][2], best_a4[0][3]):
                    best_a4 = (k0, {"eta_s": 0.0, "eta_h": 0.0, "kappa_beta": float(h6_c12.KAPPA_BETA_GRID_C12[-1]), "val_mse": mv0})
                continue
            r3_w, rz_w = cache_3d[float(es)], cache_z[(float(es), float(eh))]
            dual_w = evaluate_decoupled_dual_gate_step(
                alpha_mode=alpha_mode, zeta_mode=zeta_mode, res_3d=r3_w, res_z=rz_w, eval_origins=iv6,
                d_scale_alpha=d_scale_alpha_in, d_scale_zeta=d_scale_zeta_in,
                alpha_pre=alpha_in_cal, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
                kappa_prior=kappa_prior, gamma_surp_alpha=gamma_surp_alpha, kappa_zeta=kappa_zeta, cal_end_frame=cal_end_in,
            )
            for kb in h6_c12.KAPPA_BETA_GRID_C12:
                g4 = apply_common_causal_beta_gate_step(
                    dual_noW=dual_noW, dual_withW=dual_w, stream_origins=stream_orig_in,
                    eval_origins=iv6, cycle_frames=cycle_frames, H_step=Hs, kappa_beta=float(kb),
                )
                mv4 = h6_c4._cycle_equal_mse(tgt_x_val, g4["pred_blend"][:, s0:s1], ivc6, in_val_rng)
                k4 = (mv4, -float(kb), float(es), float(eh))
                if best_a4 is None or k4 < (best_a4[0][0] - 1e-12, best_a4[0][1], best_a4[0][2], best_a4[0][3]):
                    best_a4 = (k4, {"eta_s": float(es), "eta_h": float(eh), "kappa_beta": float(kb), "val_mse": float(mv4)})
    assert best_a4 is not None
    return best_a4[1]


def _select_gate_and_ttt_fair(
    *,
    alpha_mode: str,
    zeta_mode: str,
    cache_3d: Mapping[float, Mapping[str, Any]],
    cache_z: Mapping[tuple[float, float], Mapping[str, Any]],
    iv6: np.ndarray,
    ivc6: np.ndarray,
    tgt_x_val: np.ndarray,
    in_val_rng: Sequence[int],
    d_scale_alpha_in: float,
    d_scale_zeta_in: float,
    alpha_in_cal: float,
    zeta_pre: float,
    cycle_frames: int,
    Hs: int,
    cal_end_in: int,
) -> dict[str, Any]:
    """Select gate params (if applicable) + TTT params on inner.val for one (alpha_mode, zeta_mode)."""
    s0, s1 = h6_c11b.WINDOWS["W_46"]
    r3_0, rz_0 = cache_3d[0.0], cache_z[(0.0, 0.0)]

    kp_opts = (float(h6_c12.KAPPA_PRIOR_GRID_C12[-1]),) if alpha_mode == "fixed" else h6_c12.KAPPA_PRIOR_GRID_C12
    gs_opts = h6_c12.GAMMA_SURP_GRID_C12 if alpha_mode == "c12_structural" else (0.0,)
    if zeta_mode == "fixed_one" or abs(float(zeta_pre)) <= 0.0:
        kz_opts: tuple[float, ...] = (float(h6_c12.KAPPA_ZETA_GRID_C12[-1]),)
    else:
        kz_opts = h6_c12.KAPPA_ZETA_GRID_C12

    best_gate: tuple[tuple[float, float, float, float], dict[str, Any]] | None = None
    for kp in kp_opts:
        for gs in gs_opts:
            for kz in kz_opts:
                d_cand = evaluate_decoupled_dual_gate_step(
                    alpha_mode=alpha_mode, zeta_mode=zeta_mode, res_3d=r3_0, res_z=rz_0, eval_origins=iv6,
                    d_scale_alpha=d_scale_alpha_in, d_scale_zeta=d_scale_zeta_in,
                    alpha_pre=alpha_in_cal, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
                    kappa_prior=float(kp), gamma_surp_alpha=float(gs), kappa_zeta=float(kz), cal_end_frame=cal_end_in,
                )
                mv = h6_c4._cycle_equal_mse(tgt_x_val, d_cand["pred_blend"][:, s0:s1], ivc6, in_val_rng)
                k_g = (mv, float(gs), -float(kp), -float(kz))
                if best_gate is None or k_g < (best_gate[0][0] - 1e-12, best_gate[0][1], best_gate[0][2], best_gate[0][3]):
                    best_gate = (k_g, {"kappa_prior": float(kp), "gamma_surp": float(gs), "kappa_zeta": float(kz), "val_mse": float(mv), "dual_noW": d_cand})
    assert best_gate is not None
    sel_g = best_gate[1]
    sel_ttt = _select_ttt_for_dual_policy(
        alpha_mode=alpha_mode, zeta_mode=zeta_mode,
        dual_noW=sel_g["dual_noW"], val_mse_noW=sel_g["val_mse"],
        cache_3d=cache_3d, cache_z=cache_z, iv6=iv6, ivc6=ivc6, tgt_x_val=tgt_x_val, in_val_rng=in_val_rng,
        d_scale_alpha_in=d_scale_alpha_in, d_scale_zeta_in=d_scale_zeta_in,
        alpha_in_cal=alpha_in_cal, zeta_pre=zeta_pre, cycle_frames=cycle_frames, Hs=Hs,
        kappa_prior=sel_g["kappa_prior"], gamma_surp_alpha=sel_g["gamma_surp"], kappa_zeta=sel_g["kappa_zeta"],
        cal_end_in=cal_end_in,
    )
    return {
        "gate_cfg": {"kappa_prior": sel_g["kappa_prior"], "gamma_surp": sel_g["gamma_surp"], "kappa_zeta": sel_g["kappa_zeta"], "val_mse": sel_g["val_mse"]},
        "ttt_cfg": sel_ttt,
    }


def _evaluate_c13_from_prepared_backbones(
    *,
    rec: Mapping[str, Any],
    fold: int,
    cohort_role: str,
    in_b: Mapping[str, Any],
    fin_b: Mapping[str, Any],
    in_fit_rng: Sequence[int],
    in_cal_rng: Sequence[int],
    in_val_rng: Sequence[int],
    fin_fit_rng: Sequence[int],
    fin_cal_rng: Sequence[int],
    fin_tst_rng: Sequence[int],
    alpha_3d: float,
    test_origins: np.ndarray,
    test_cids: np.ndarray,
    refs: Mapping[str, Any],
    H_step: int,
    c12_saved_task: Mapping[str, Any],
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate C13 Track A (matched-parameter ablation) & Track B (fair inner selection) on one fold."""
    Hs = int(H_step)
    y, u_nom, edges = rec["y"], rec["u_nom"], np.asarray(rec["edges"], dtype=np.int64)
    first_frame, half_period = float(rec["first_frame"]), float(rec["half_period"])
    cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
    min_origin = cycle_frames + Hs
    s0, s1 = h6_c11b.WINDOWS["W_46"]

    # --- 1) Shared Inner Base Selection (identical SelfZ & alpha_in_cal to C12) ---
    csf_in = in_b["csf"]
    x_in, s_in, o_in = csf_in["x"], csf_in["s"], csf_in["o"]
    huber_x_in = csf_in["huber_x"]
    sde_raw_in, sde_hub_in = in_b["sde_raw"], in_b["sde_hub"]
    A_raw_in, B_raw_in = in_b["raw_ABGbQ"][:2]
    A_hub_in, B_hub_in = in_b["hub_ABGbQ"][:2]

    io6, _, _ = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=6 * Hs, min_origin=min_origin)
    ic6, icc6, _ = h6_c2.enumerate_guarded_origins(edges, in_cal_rng, future_offset=6 * Hs, min_origin=min_origin)
    iv6, ivc6, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=6 * Hs, min_origin=min_origin)
    tgt_x_cal = np.concatenate([x_in[ic6 + j * Hs] for j in (4, 5, 6)], axis=1)
    tgt_x_val = np.concatenate([x_in[iv6 + j * Hs] for j in (4, 5, 6)], axis=1)
    cal_end_in = int(edges[int(in_cal_rng[1])])

    cal_roll = h6_c11b.rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
        origins=ic6, first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=0.0,
    )
    best_al = (1e18, 0.0)
    for al_cand in h6_c6.GATE_ALPHA_GRID:
        pred_al = (1.0 - float(al_cand)) * cal_roll["pred_raw"][:, s0:s1] + float(al_cand) * cal_roll["pred_hub"][:, s0:s1]
        mc = h6_c4._cycle_equal_mse(tgt_x_cal, pred_al, icc6, in_cal_rng)
        if mc < best_al[0] - 1e-12:
            best_al = (mc, float(al_cand))
    alpha_in_cal = float(best_al[1])

    fit_ref_3d_in = h6_c11b.rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
        origins=io6, first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_in_cal,
    )
    d_scale_alpha_in = float(np.mean(np.sum((fit_ref_3d_in["pred_raw"][:, s0:s1] - fit_ref_3d_in["pred_hub"][:, s0:s1]) ** 2, axis=1)))

    # Reuse SelfZ selection recorded in c12_saved_task (verify exact shared SelfZ parameters)
    sel_saved = c12_saved_task["inner_selection"]
    mode_sel = str(sel_saved["c_sh_mode"])
    lam_sel = float(sel_saved["lam_sh"])
    zeta_pre = float(sel_saved["zeta_pre"])

    z_fit_in = h6_c11b.fit_c11b_z_operator_step(
        y=y, u_nom=u_nom, chart=in_b["chart"], s_arr=s_in, x_arr=x_in, o_arr=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_perp=csf_in["u_perp"],
        sde_hub=sde_hub_in, sde_raw=sde_raw_in, A_raw=A_raw_in, B_raw=B_raw_in, A_hub=A_hub_in, B_hub=B_hub_in,
        edges=edges, fit_cycles=in_fit_rng, first_frame=first_frame, half_period=half_period,
        cycle_frames=cycle_frames, H_step=Hs, min_origin=min_origin, lam_sh_grid=h6_c12.LAM_SH_GRID_C12,
    )
    op_h_in, h_obs_in, h_filt_in = z_fit_in["op_h"], z_fit_in["h_obs_all"], z_fit_in["h_filt_all"]
    C_s_in_sel = z_fit_in["c_sh_by_mode"][mode_sel][lam_sel]["C_sh_s"]
    C_x_in_sel = z_fit_in["c_sh_by_mode"][mode_sel][lam_sel]["C_sh_x"]

    fit_ref_z_in = h6_c11b.rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
        origins=io6, first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_in_cal,
        op_h=op_h_in, h_filt_all=h_filt_in, C_sh_s=C_s_in_sel, C_sh_x=C_x_in_sel, zeta=zeta_pre,
    )
    d_scale_zeta_in = float(np.mean(np.sum((fit_ref_z_in["pred_blend"][:, s0:s1] - fit_ref_3d_in["pred_blend"][:, s0:s1]) ** 2, axis=1)))
    c_clip_in = 3.0 * huber_x_in["sig_fit"]

    # Precompute ONE shared inner stream cache across ETA_S x ETA_H grid
    cache_3d_in = {
        float(es): h6_c11b._run_c11b_branch_stream_step(
            sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
            thr_x=huber_x_in["thr"], c_clip_s=c_clip_in, alpha_hub_scalar=huber_x_in["alpha"], alpha_pre=alpha_in_cal,
            u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, eval_origins=iv6,
            first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=Hs,
            steps=6, eta_s=float(es), kappa_prior=h6_c12.KAPPA_PRIOR_GRID_C12[0], d_scale_alpha=d_scale_alpha_in,
        )
        for es in h6_c12.ETA_S_GRID_C12
    }
    cache_z_in: dict[tuple[float, float], dict[str, Any]] = {}
    for eh in h6_c12.ETA_H_GRID_C12:
        for es in h6_c12.ETA_S_GRID_C12:
            if abs(zeta_pre) <= 0.0:
                cache_z_in[(float(es), float(eh))] = cache_3d_in[float(es)]
            else:
                cache_z_in[(float(es), float(eh))] = h6_c11b._run_c11b_branch_stream_step(
                    sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
                    thr_x=huber_x_in["thr"], c_clip_s=c_clip_in, alpha_hub_scalar=huber_x_in["alpha"], alpha_pre=alpha_in_cal,
                    u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, eval_origins=iv6,
                    first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=Hs,
                    steps=6, eta_s=float(es), kappa_prior=h6_c12.KAPPA_PRIOR_GRID_C12[0], d_scale_alpha=d_scale_alpha_in,
                    op_h=op_h_in, h_obs_all=h_obs_in, h_filt_all=h_filt_in,
                    C_sh_s=C_s_in_sel, C_sh_x=C_x_in_sel, zeta=zeta_pre, eta_h=float(eh),
                )

    # Fair inner selection per decoupled policy (shared grids, shared inner.val prefix)
    sel_struct = _select_gate_and_ttt_fair(
        alpha_mode="c12_structural", zeta_mode="plain_ewma",
        cache_3d=cache_3d_in, cache_z=cache_z_in, iv6=iv6, ivc6=ivc6, tgt_x_val=tgt_x_val, in_val_rng=in_val_rng,
        d_scale_alpha_in=d_scale_alpha_in, d_scale_zeta_in=d_scale_zeta_in, alpha_in_cal=alpha_in_cal,
        zeta_pre=zeta_pre, cycle_frames=cycle_frames, Hs=Hs, cal_end_in=cal_end_in,
    )
    sel_plain = _select_gate_and_ttt_fair(
        alpha_mode="plain_ewma", zeta_mode="plain_ewma",
        cache_3d=cache_3d_in, cache_z=cache_z_in, iv6=iv6, ivc6=ivc6, tgt_x_val=tgt_x_val, in_val_rng=in_val_rng,
        d_scale_alpha_in=d_scale_alpha_in, d_scale_zeta_in=d_scale_zeta_in, alpha_in_cal=alpha_in_cal,
        zeta_pre=zeta_pre, cycle_frames=cycle_frames, Hs=Hs, cal_end_in=cal_end_in,
    )
    sel_fixed = _select_gate_and_ttt_fair(
        alpha_mode="fixed", zeta_mode="fixed_one",
        cache_3d=cache_3d_in, cache_z=cache_z_in, iv6=iv6, ivc6=ivc6, tgt_x_val=tgt_x_val, in_val_rng=in_val_rng,
        d_scale_alpha_in=d_scale_alpha_in, d_scale_zeta_in=d_scale_zeta_in, alpha_in_cal=alpha_in_cal,
        zeta_pre=zeta_pre, cycle_frames=cycle_frames, Hs=Hs, cal_end_in=cal_end_in,
    )
    # Track A matched tuple = sel_struct parameters (pure structural formula swap around C12Struct)
    matched_g = sel_struct["gate_cfg"]
    matched_t = sel_struct["ttt_cfg"]

    # --- 2) Shared Final Fit + Single Final Fast-Weight Stream Cache ---
    csf_fin = fin_b["csf"]
    x_fin, s_fin, o_fin = csf_fin["x"], csf_fin["s"], csf_fin["o"]
    huber_fin = csf_fin["huber_x"]
    sde_raw_k1, sde_hub_k1 = fin_b["sde_raw"], fin_b["sde_hub"]
    A_raw_f, B_raw_f = fin_b["raw_ABGbQ"][:2]
    A_hub_f, B_hub_f = fin_b["hub_ABGbQ"][:2]
    cal_end_fin = int(edges[int(fin_cal_rng[1])])

    z_op_fin = h6_c11b.fit_c11b_z_operator_step(
        y=y, u_nom=u_nom, chart=fin_b["chart"], s_arr=s_fin, x_arr=x_fin, o_arr=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_perp=csf_fin["u_perp"],
        sde_hub=sde_hub_k1, sde_raw=sde_raw_k1, A_raw=A_raw_f, B_raw=B_raw_f, A_hub=A_hub_f, B_hub=B_hub_f,
        edges=edges, fit_cycles=fin_fit_rng, first_frame=first_frame, half_period=half_period,
        cycle_frames=cycle_frames, H_step=Hs, min_origin=min_origin, lam_sh_grid=h6_c12.LAM_SH_GRID_C12,
    )
    C_s_fin = z_op_fin["c_sh_by_mode"][mode_sel][lam_sel]["C_sh_s"]
    C_x_fin = z_op_fin["c_sh_by_mode"][mode_sel][lam_sel]["C_sh_x"]

    orig_fin6, _, _ = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=6 * Hs, min_origin=min_origin)
    fit_ref_3d_fin = h6_c11b.rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=orig_fin6,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_3d,
    )
    d_scale_alpha_fin = float(np.mean(np.sum((fit_ref_3d_fin["pred_raw"][:, s0:s1] - fit_ref_3d_fin["pred_hub"][:, s0:s1]) ** 2, axis=1)))
    fit_ref_z_fin = h6_c11b.rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=orig_fin6,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_3d,
        op_h=z_op_fin["op_h"], h_filt_all=z_op_fin["h_filt_all"], C_sh_s=C_s_fin, C_sh_x=C_x_fin, zeta=zeta_pre,
    )
    d_scale_zeta_fin = float(np.mean(np.sum((fit_ref_z_fin["pred_blend"][:, s0:s1] - fit_ref_3d_fin["pred_blend"][:, s0:s1]) ** 2, axis=1)))
    c_clip_fin = 3.0 * huber_fin["sig_fit"]

    # Determine unique (eta_s, eta_h) streams needed on test_origins (always including (0,0))
    orig_a3_cfg = sel_saved["arm3_surprise_gate"]
    orig_a4_cfg = sel_saved["arm4_selfval_ttt"]
    needed_eh = {(0.0, 0.0)}
    for cfg in (matched_t, sel_plain["ttt_cfg"], sel_fixed["ttt_cfg"], orig_a4_cfg):
        needed_eh.add((float(cfg["eta_s"]), float(cfg["eta_h"])))

    fin_cache_3d: dict[float, dict[str, Any]] = {}
    fin_cache_z: dict[tuple[float, float], dict[str, Any]] = {}
    for es, eh in sorted(needed_eh):
        if es not in fin_cache_3d:
            fin_cache_3d[es] = h6_c11b._run_c11b_branch_stream_step(
                sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
                thr_x=huber_fin["thr"], c_clip_s=c_clip_fin, alpha_hub_scalar=huber_fin["alpha"], alpha_pre=alpha_3d,
                u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, eval_origins=test_origins,
                first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=Hs,
                steps=h6_late.STRESS_STEPS, eta_s=es, kappa_prior=h6_c12.KAPPA_PRIOR_GRID_C12[0], d_scale_alpha=d_scale_alpha_fin,
            )
        if abs(zeta_pre) <= 0.0:
            fin_cache_z[(es, eh)] = fin_cache_3d[es]
        else:
            fin_cache_z[(es, eh)] = h6_c11b._run_c11b_branch_stream_step(
                sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
                thr_x=huber_fin["thr"], c_clip_s=c_clip_fin, alpha_hub_scalar=huber_fin["alpha"], alpha_pre=alpha_3d,
                u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, eval_origins=test_origins,
                first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=Hs,
                steps=h6_late.STRESS_STEPS, eta_s=es, kappa_prior=h6_c12.KAPPA_PRIOR_GRID_C12[0], d_scale_alpha=d_scale_alpha_fin,
                op_h=z_op_fin["op_h"], h_obs_all=z_op_fin["h_obs_all"], h_filt_all=z_op_fin["h_filt_all"],
                C_sh_s=C_s_fin, C_sh_x=C_x_fin, zeta=zeta_pre, eta_h=eh,
            )

    r3_fin0, rz_fin0 = fin_cache_3d[0.0], fin_cache_z[(0.0, 0.0)]
    st_fin = r3_fin0["stream_context"]["stream_origins"]

    def _run_policy_pair(
        alpha_mode: str,
        zeta_mode: str,
        kp: float,
        gs: float,
        kz: float,
        es: float,
        eh: float,
        kb: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        dual0 = evaluate_decoupled_dual_gate_step(
            alpha_mode=alpha_mode, zeta_mode=zeta_mode, res_3d=r3_fin0, res_z=rz_fin0, eval_origins=test_origins,
            d_scale_alpha=d_scale_alpha_fin, d_scale_zeta=d_scale_zeta_fin, alpha_pre=alpha_3d, zeta_pre=zeta_pre,
            cycle_frames=cycle_frames, H_step=Hs, kappa_prior=kp, gamma_surp_alpha=gs, kappa_zeta=kz,
            cal_end_frame=cal_end_fin,
        )
        if es <= 0.0 and eh <= 0.0:
            dual_ttt = {**dual0, "beta_ttt_u": np.zeros(test_origins.size, dtype=np.float64)}
        else:
            dualW = evaluate_decoupled_dual_gate_step(
                alpha_mode=alpha_mode, zeta_mode=zeta_mode,
                res_3d=fin_cache_3d[es], res_z=fin_cache_z[(es, eh)], eval_origins=test_origins,
                d_scale_alpha=d_scale_alpha_fin, d_scale_zeta=d_scale_zeta_fin, alpha_pre=alpha_3d, zeta_pre=zeta_pre,
                cycle_frames=cycle_frames, H_step=Hs, kappa_prior=kp, gamma_surp_alpha=gs, kappa_zeta=kz,
                cal_end_frame=cal_end_fin,
            )
            gated = apply_common_causal_beta_gate_step(
                dual_noW=dual0, dual_withW=dualW, stream_origins=st_fin,
                eval_origins=test_origins, cycle_frames=cycle_frames, H_step=Hs, kappa_beta=kb,
            )
            dual_ttt = {**dual0, **gated}
        return dual0, dual_ttt

    # Reference frozen Arm1 & original C12 coupled Arm3/Arm4 on shared streams
    roll_arm1 = h6_c11b.rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=h6_late.STRESS_STEPS, alpha_blend=alpha_3d,
    )
    orig_c12_dual0 = h6_c12._compute_dual_gate_c12_step(
        res_3d=r3_fin0, res_z=rz_fin0, eval_origins=test_origins,
        d_scale_alpha=d_scale_alpha_fin, d_scale_zeta=d_scale_zeta_fin, alpha_pre=alpha_3d, zeta_pre=zeta_pre,
        cycle_frames=cycle_frames, H_step=Hs, kappa_prior=float(orig_a3_cfg["kappa_prior"]),
        gamma_surp=float(orig_a3_cfg["gamma_surp"]), kappa_zeta=float(orig_a3_cfg["kappa_zeta"]), cal_end_frame=cal_end_fin,
    )
    oes, oeh, okb = float(orig_a4_cfg["eta_s"]), float(orig_a4_cfg["eta_h"]), float(orig_a4_cfg["kappa_beta"])
    if oes <= 0.0 and oeh <= 0.0:
        orig_c12_ttt = {**orig_c12_dual0, "beta_ttt_u": np.zeros(test_origins.size, dtype=np.float64)}
    else:
        orig_c12_dualW = h6_c12._compute_dual_gate_c12_step(
            res_3d=fin_cache_3d[oes], res_z=fin_cache_z[(oes, oeh)], eval_origins=test_origins,
            d_scale_alpha=d_scale_alpha_fin, d_scale_zeta=d_scale_zeta_fin, alpha_pre=alpha_3d, zeta_pre=zeta_pre,
            cycle_frames=cycle_frames, H_step=Hs, kappa_prior=float(orig_a3_cfg["kappa_prior"]),
            gamma_surp=float(orig_a3_cfg["gamma_surp"]), kappa_zeta=float(orig_a3_cfg["kappa_zeta"]), cal_end_frame=cal_end_fin,
        )
        orig_beta = h6_c12._apply_selfval_beta_gate_c12(
            dual_noW=orig_c12_dual0, dual_withW=orig_c12_dualW, stream_origins=st_fin, eval_origins=test_origins,
            cycle_frames=cycle_frames, H_step=Hs, kappa_beta=okb, gamma_surp=float(orig_a3_cfg["gamma_surp"]),
        )
        orig_c12_ttt = {**orig_c12_dual0, **orig_beta}

    # --- Track A: Matched-parameter pure structural swap ---
    mkp, mgs, mkz = float(matched_g["kappa_prior"]), float(matched_g["gamma_surp"]), float(matched_g["kappa_zeta"])
    mes, meh, mkb = float(matched_t["eta_s"]), float(matched_t["eta_h"]), float(matched_t["kappa_beta"])
    ta_fix0, ta_fix1 = _run_policy_pair("fixed", "fixed_one", mkp, 0.0, mkz, mes, meh, mkb)
    ta_ord0, ta_ord1 = _run_policy_pair("plain_ewma", "plain_ewma", mkp, 0.0, mkz, mes, meh, mkb)
    ta_str0, ta_str1 = _run_policy_pair("c12_structural", "plain_ewma", mkp, mgs, mkz, mes, meh, mkb)
    ta_brg0, ta_brg1 = _run_policy_pair("fixed", "plain_ewma", mkp, 0.0, mkz, mes, meh, mkb)

    # --- Track B: Fair per-row inner selection ---
    tb_fix0, tb_fix1 = _run_policy_pair(
        "fixed", "fixed_one", float(sel_fixed["gate_cfg"]["kappa_prior"]), 0.0, float(sel_fixed["gate_cfg"]["kappa_zeta"]),
        float(sel_fixed["ttt_cfg"]["eta_s"]), float(sel_fixed["ttt_cfg"]["eta_h"]), float(sel_fixed["ttt_cfg"]["kappa_beta"]),
    )
    tb_ord0, tb_ord1 = _run_policy_pair(
        "plain_ewma", "plain_ewma", float(sel_plain["gate_cfg"]["kappa_prior"]), 0.0, float(sel_plain["gate_cfg"]["kappa_zeta"]),
        float(sel_plain["ttt_cfg"]["eta_s"]), float(sel_plain["ttt_cfg"]["eta_h"]), float(sel_plain["ttt_cfg"]["kappa_beta"]),
    )
    tb_str0, tb_str1 = ta_str0, ta_str1  # Track A uses sel_struct tuple by definition

    tgt_x_24 = np.concatenate([x_fin[test_origins + (j + 1) * Hs] for j in range(h6_late.STRESS_STEPS)], axis=1)

    def _score(pred_24: np.ndarray) -> dict[str, Any]:
        return h6_c8.score_deterministic_windows(pred_24=pred_24, tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng)

    track_a_arms = {
        "C13_Ref_Arm1_3D_Frozen": _score(roll_arm1["pred_blend"]),
        "C13A_FixedAlpha_NoTTT_Arm2": _score(ta_fix0["pred_blend"]),
        "C13A_FixedAlpha_TTT": _score(ta_fix1["pred_blend"]),
        "C13A_PlainEWMA_NoTTT": _score(ta_ord0["pred_blend"]),
        "C13A_PlainEWMA_TTT": _score(ta_ord1["pred_blend"]),
        "C13A_StructAlpha_NoTTT": _score(ta_str0["pred_blend"]),
        "C13A_StructAlpha_TTT": _score(ta_str1["pred_blend"]),
        "C13A_Bridge_FixedAlpha_PlainZeta_NoTTT": _score(ta_brg0["pred_blend"]),
        "C13A_Bridge_FixedAlpha_PlainZeta_TTT": _score(ta_brg1["pred_blend"]),
        "C13_Ref_C12Orig_Arm3": _score(orig_c12_dual0["pred_blend"]),
        "C13_Ref_C12Orig_Arm4": _score(orig_c12_ttt["pred_blend"]),
    }
    track_b_arms = {
        "C13_Ref_Arm1_3D_Frozen": track_a_arms["C13_Ref_Arm1_3D_Frozen"],
        "C13B_FixedAlpha_NoTTT_Arm2": _score(tb_fix0["pred_blend"]),
        "C13B_FixedAlpha_TTT": _score(tb_fix1["pred_blend"]),
        "C13B_PlainEWMA_NoTTT": _score(tb_ord0["pred_blend"]),
        "C13B_PlainEWMA_TTT": _score(tb_ord1["pred_blend"]),
        "C13B_StructAlpha_NoTTT": track_a_arms["C13A_StructAlpha_NoTTT"],
        "C13B_StructAlpha_TTT": track_a_arms["C13A_StructAlpha_TTT"],
    }

    return {
        "record_id": str(rec["record_id"]),
        "fold": int(fold),
        "rate_hz": float(rec["rate_hz"]),
        "H_step": int(Hs),
        "cycle_frames": int(cycle_frames),
        "n_test_origins": int(test_origins.size),
        "cohort_role": cohort_role,
        "test_cycles": list(fin_tst_rng),
        "frozen_alpha_3d": float(alpha_3d),
        "shared_selfz": {"c_sh_mode": mode_sel, "lam_sh": lam_sel, "zeta_pre": zeta_pre, "alpha_in_cal": alpha_in_cal},
        "selection_track_b": {"fixed": sel_fixed, "plain_ewma": sel_plain, "c12_structural": sel_struct},
        "online_gate_stats": {
            "ta_ord_alpha_z_mean": float(np.mean(ta_ord0["alpha_z_eval"])),
            "ta_str_alpha_z_mean": float(np.mean(ta_str0["alpha_z_eval"])),
            "tb_ord_alpha_z_mean": float(np.mean(tb_ord0["alpha_z_eval"])),
            "tb_fix_beta_mean": float(np.mean(tb_fix1["beta_ttt_u"])),
            "tb_ord_beta_mean": float(np.mean(tb_ord1["beta_ttt_u"])),
            "tb_str_beta_mean": float(np.mean(tb_str1["beta_ttt_u"])),
        },
        "track_a_arms": track_a_arms,
        "track_b_arms": track_b_arms,
        "strong_references": dict(refs),
        **dict(extra_meta or {}),
    }


def _summarize_track_contrasts(tasks: Mapping[str, Any], unit_key: str) -> dict[str, Any]:
    """Summarize unit-level paired metrics, relative deltas, worst cases, and 3x2 interaction contrasts."""
    units = sorted({str(t[unit_key]) for t in tasks.values()}, key=lambda x: (int(x) if x.isdigit() else 999, x))

    def _agg_unit_arm(klist: Sequence[str], track_field: str, arm_name: str, win: str) -> dict[str, float]:
        se = float(np.mean([tasks[k][track_field][arm_name][win]["cycle_equal_summary"]["trace_S_E"] for k in klist]))
        dm = float(np.mean([tasks[k][track_field][arm_name][win]["cycle_equal_summary"]["trace_D_mean"] for k in klist]))
        cn = float(np.mean([tasks[k][track_field][arm_name][win]["cycle_equal_summary"]["trace_centered"] for k in klist]))
        return {"SE": se, "D_mean": dm, "centered": cn}

    per_unit: dict[str, Any] = {}
    for uid in units:
        u_keys = sorted(k for k, v in tasks.items() if str(v[unit_key]) == uid)
        row: dict[str, Any] = {"task_keys": u_keys, "cohort_role": tasks[u_keys[0]]["cohort_role"]}
        for win in ("W_46", "W_68"):
            wrow: dict[str, Any] = {}
            wrow["track_a"] = {a: _agg_unit_arm(u_keys, "track_a_arms", a, win) for a in ARM_ORDER_TRACK_A}
            wrow["track_b"] = {a: _agg_unit_arm(u_keys, "track_b_arms", a, win) for a in ARM_ORDER_TRACK_B}
            # Include strong references averaged by unit
            refs_u: dict[str, float] = {}
            for rname in ("C5_VAR2_h29_orig", "Ref_VAR2_raw_3D", "Arm4_fullY_lagY_Ridge"):
                if all(rname in tasks[k]["strong_references"] and win in tasks[k]["strong_references"][rname] for k in u_keys):
                    refs_u[rname] = float(np.mean([tasks[k]["strong_references"][rname][win]["cycle_equal_summary"]["trace_S_E"] for k in u_keys]))
            wrow["refs"] = refs_u
            row[win] = wrow
        per_unit[uid] = row

    def _paired_summary(track_field: str, a_arm: str, b_arm: str, win: str) -> dict[str, Any]:
        # Unit-level paired a - b
        diffs, rels, dm_diffs, cn_diffs = [], [], [], []
        for uid in units:
            tkey = "track_a" if track_field == "track_a_arms" else "track_b"
            pa = per_unit[uid][win][tkey][a_arm]
            pb = per_unit[uid][win][tkey][b_arm]
            d = pa["SE"] - pb["SE"]
            diffs.append(d)
            rels.append(d / max(pb["SE"], 1e-12))
            dm_diffs.append(pa["D_mean"] - pb["D_mean"])
            cn_diffs.append(pa["centered"] - pb["centered"])
        # Task-level support count
        fold_diffs = [
            float(tasks[k][track_field][a_arm][win]["cycle_equal_summary"]["trace_S_E"])
            - float(tasks[k][track_field][b_arm][win]["cycle_equal_summary"]["trace_S_E"])
            for k in tasks
        ]
        return {
            "n_units": len(units),
            "n_folds": len(tasks),
            "unit_improved_count": sum(1 for x in diffs if x < 0.0),
            "fold_improved_count": sum(1 for x in fold_diffs if x < 0.0),
            "unit_mean_delta_SE": float(np.mean(diffs)),
            "unit_median_delta_SE": float(np.median(diffs)),
            "unit_mean_rel_pct": float(100.0 * np.mean(rels)),
            "unit_best_delta_SE": float(np.min(diffs)),
            "unit_worst_delta_SE": float(np.max(diffs)),
            "unit_mean_delta_D_mean": float(np.mean(dm_diffs)),
            "unit_mean_delta_centered": float(np.mean(cn_diffs)),
            "per_unit_delta_SE": {uid: float(diffs[i]) for i, uid in enumerate(units)},
        }

    def _interaction_summary(track_field: str, tkey: str, prefix: str, win: str) -> dict[str, Any]:
        # [(Struct+TTT - Struct) - (Plain+TTT - Plain)] at unit level
        vals = []
        fold_vals = []
        for uid in units:
            m = per_unit[uid][win][tkey]
            d_str = m[f"{prefix}_StructAlpha_TTT"]["SE"] - m[f"{prefix}_StructAlpha_NoTTT"]["SE"]
            d_ord = m[f"{prefix}_PlainEWMA_TTT"]["SE"] - m[f"{prefix}_PlainEWMA_NoTTT"]["SE"]
            vals.append(d_str - d_ord)
        for k in tasks:
            ta = tasks[k][track_field]
            ds = float(ta[f"{prefix}_StructAlpha_TTT"][win]["cycle_equal_summary"]["trace_S_E"]) - float(ta[f"{prefix}_StructAlpha_NoTTT"][win]["cycle_equal_summary"]["trace_S_E"])
            do = float(ta[f"{prefix}_PlainEWMA_TTT"][win]["cycle_equal_summary"]["trace_S_E"]) - float(ta[f"{prefix}_PlainEWMA_NoTTT"][win]["cycle_equal_summary"]["trace_S_E"])
            fold_vals.append(ds - do)
        return {
            "n_units": len(units),
            "unit_mean_interaction_SE": float(np.mean(vals)),
            "unit_median_interaction_SE": float(np.median(vals)),
            "unit_neg_interaction_count": sum(1 for x in vals if x < 0.0),
            "fold_neg_interaction_count": sum(1 for x in fold_vals if x < 0.0),
            "per_unit_interaction_SE": {uid: float(vals[i]) for i, uid in enumerate(units)},
        }

    contrasts: dict[str, Any] = {}
    for win in ("W_46", "W_68"):
        contrasts[win] = {
            "track_a": {
                "StructTTT_minus_PlainTTT": _paired_summary("track_a_arms", "C13A_StructAlpha_TTT", "C13A_PlainEWMA_TTT", win),
                "StructNoTTT_minus_PlainNoTTT": _paired_summary("track_a_arms", "C13A_StructAlpha_NoTTT", "C13A_PlainEWMA_NoTTT", win),
                "FixedTTT_minus_FixedNoTTT": _paired_summary("track_a_arms", "C13A_FixedAlpha_TTT", "C13A_FixedAlpha_NoTTT_Arm2", win),
                "PlainTTT_minus_PlainNoTTT": _paired_summary("track_a_arms", "C13A_PlainEWMA_TTT", "C13A_PlainEWMA_NoTTT", win),
                "StructTTT_minus_StructNoTTT": _paired_summary("track_a_arms", "C13A_StructAlpha_TTT", "C13A_StructAlpha_NoTTT", win),
                "BridgeFixedAlphaPlainZeta_minus_Arm2": _paired_summary("track_a_arms", "C13A_Bridge_FixedAlpha_PlainZeta_NoTTT", "C13A_FixedAlpha_NoTTT_Arm2", win),
                "PlainEWMA_NoTTT_minus_Arm2": _paired_summary("track_a_arms", "C13A_PlainEWMA_NoTTT", "C13A_FixedAlpha_NoTTT_Arm2", win),
                "StructAlpha_NoTTT_minus_Arm2": _paired_summary("track_a_arms", "C13A_StructAlpha_NoTTT", "C13A_FixedAlpha_NoTTT_Arm2", win),
                "Gate_x_TTT_interaction": _interaction_summary("track_a_arms", "track_a", "C13A", win),
            },
            "track_b": {
                "StructTTT_minus_PlainTTT": _paired_summary("track_b_arms", "C13B_StructAlpha_TTT", "C13B_PlainEWMA_TTT", win),
                "StructTTT_minus_FixedTTT": _paired_summary("track_b_arms", "C13B_StructAlpha_TTT", "C13B_FixedAlpha_TTT", win),
                "PlainTTT_minus_FixedTTT": _paired_summary("track_b_arms", "C13B_PlainEWMA_TTT", "C13B_FixedAlpha_TTT", win),
                "StructNoTTT_minus_PlainNoTTT": _paired_summary("track_b_arms", "C13B_StructAlpha_NoTTT", "C13B_PlainEWMA_NoTTT", win),
                "FixedTTT_minus_FixedNoTTT": _paired_summary("track_b_arms", "C13B_FixedAlpha_TTT", "C13B_FixedAlpha_NoTTT_Arm2", win),
                "PlainTTT_minus_PlainNoTTT": _paired_summary("track_b_arms", "C13B_PlainEWMA_TTT", "C13B_PlainEWMA_NoTTT", win),
                "StructTTT_minus_StructNoTTT": _paired_summary("track_b_arms", "C13B_StructAlpha_TTT", "C13B_StructAlpha_NoTTT", win),
                "PlainEWMA_NoTTT_minus_Arm2": _paired_summary("track_b_arms", "C13B_PlainEWMA_NoTTT", "C13B_FixedAlpha_NoTTT_Arm2", win),
                "StructAlpha_NoTTT_minus_Arm2": _paired_summary("track_b_arms", "C13B_StructAlpha_NoTTT", "C13B_FixedAlpha_NoTTT_Arm2", win),
                "PlainTTT_minus_Arm1": _paired_summary("track_b_arms", "C13B_PlainEWMA_TTT", "C13_Ref_Arm1_3D_Frozen", win),
                "StructTTT_minus_Arm1": _paired_summary("track_b_arms", "C13B_StructAlpha_TTT", "C13_Ref_Arm1_3D_Frozen", win),
                "FixedTTT_minus_Arm1": _paired_summary("track_b_arms", "C13B_FixedAlpha_TTT", "C13_Ref_Arm1_3D_Frozen", win),
                "Gate_x_TTT_interaction": _interaction_summary("track_b_arms", "track_b", "C13B", win),
            },
        }
    return {"per_unit_summary": per_unit, "paired_contrasts": contrasts}


def run_stage_bm(output_path: Path = DEFAULT_C13_BM_RESULTS) -> dict[str, Any]:
    """Run C13 3x2 factorial on Toyoshima benchmark cohort (2, 4, 5, 6, 7)."""
    prev_results = h6_core.strict_json_load(h6_c2.DEFAULT_REPLICATION_RESULTS)
    c4_results = h6_core.strict_json_load(h6_c4.DEFAULT_C4_RESULTS)
    c5_results = h6_core.strict_json_load(h6_c5.DEFAULT_C5_RESULTS)
    c6_results = h6_core.strict_json_load(h6_c6.DEFAULT_C6_RESULTS)
    c9_results = h6_core.strict_json_load(h6_c9.DEFAULT_C9_RESULTS)
    c12_results = h6_core.strict_json_load(h6_c12.DEFAULT_C12_RESULTS)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()

    tasks: dict[str, Any] = {}
    max_arm2_diff = 0.0
    for rid in h6_late.ALL_RECORDS:
        rec = h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto)
        Hs = h6_c11b.physical_step_frames(float(rec["rate_hz"]))
        cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
        min_origin = cycle_frames + Hs
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C13-BM] Running {key}...", flush=True)
            prev_t, c4_t, c5_t, c6_t = prev_results["tasks"][key], c4_results["tasks"][key], c5_results["tasks"][key], c6_results["tasks"][key]
            with np.load(h6_core.ROOT / c4_t["operator_archive"]["path"], allow_pickle=False) as z4f:
                z4 = {k: z4f[k] for k in z4f.files}
            with np.load(h6_core.ROOT / c5_t["operator_archive"]["path"], allow_pickle=False) as z5f:
                z5 = {k: z5f[k] for k in z5f.files}
            fs = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
            in_fit, in_cal, in_val = list(fs["inner"]["fit_cycles"]), list(fs["inner"]["calibration_cycles"]), list(fs["inner"]["validation_cycles"])
            fin_fit, fin_cal, fin_tst = list(fs["final"]["fit_cycles"]), list(fs["final"]["calibration_cycles"]), list(prev_t["test_cycles"])

            chart_fin = h6_core.b1_core.PCAChart(z5["pca_mean"], z5["pca_scale"], z5["pca_components"], z5["pca_eigenvalues"], int(rec["channels"]))
            fin_sl = slice(int(rec["edges"][0]), int(rec["edges"][int(fin_fit[1])]))
            csf_fin = h6_c9.extract_causal_slow_fast_perp(rec["y"], chart_fin, fin_sl, cycle_frames)
            c4_op = h6_c6._load_c4_semi_from_npz(z4)
            c5_op = h6_c6._load_named_macro_sde_from_c5_npz(z5, "ItoSDE_Macro_h29")
            sde_raw_k1, _ = h6_c4.build_macro_controlled_sde(A_lin=c4_op["A"], B_lin=c4_op["B"], G_lin=c4_op["G"], b_lin=c4_op["b"], rbf_model=c4_op["rbf"], diff_model=c4_op["diff"], Q_1step=c4_op["Q_1step"], dt=1.0, kappa=1.0)
            sde_hub_k1, _ = h6_c4.build_macro_controlled_sde(A_lin=c5_op["A"], B_lin=c5_op["B"], G_lin=c5_op["G"], b_lin=c5_op["b"], rbf_model=c5_op["rbf"], diff_model=c5_op["diff"], Q_1step=c5_op["Q_1step"], dt=1.0, kappa=1.0)
            fin_b = {
                "chart": chart_fin, "csf": csf_fin, "sde_raw": sde_raw_k1, "sde_hub": sde_hub_k1,
                "raw_ABGbQ": (c4_op["A"], c4_op["B"], c4_op["G"], c4_op["b"], c4_op["Q_1step"]),
                "hub_ABGbQ": (c5_op["A"], c5_op["B"], c5_op["G"], c5_op["b"], c5_op["Q_1step"]),
            }
            in_b_raw = h6_c9._fit_inner_3d_backbones(
                y=rec["y"], u_nom=rec["u_nom"], edges=rec["edges"], in_fit_rng=in_fit, in_cal_rng=in_cal,
                first_frame=rec["first_frame"], half_period=rec["half_period"], cycle_frames=cycle_frames, min_origin=min_origin,
                eta_arm1=float(prev_t["arms"]["Arm1_state_h"]["config"].get("eta", 1e-2)),
                lam_nl_raw=float(c4_op["rbf"]["lam_nl"]), lam_nl_hub=float(c5_op["rbf"]["lam_nl"]),
            )
            in_b = {
                "chart": in_b_raw["chart_in"], "csf": in_b_raw["csf_in"],
                "sde_raw": in_b_raw["sde_raw_in"], "sde_hub": in_b_raw["sde_hub_in"],
                "raw_ABGbQ": (in_b_raw["raw_AB"][0], in_b_raw["raw_AB"][1], None, None, None),
                "hub_ABGbQ": (in_b_raw["hub_AB"][0], in_b_raw["hub_AB"][1], None, None, None),
            }
            refs = {
                "C5_VAR2_h29_orig": c9_results["tasks"][key]["strong_references"]["C5_VAR2_h29_orig"],
                "Arm4_fullY_lagY_Ridge": c9_results["tasks"][key]["strong_references"]["Arm4_fullY_lagY_Ridge"],
            }
            role = "exploratory_replication" if rid in h6_late.REPLICATION_RECORDS else "reference_baseline"
            t_res = _evaluate_c13_from_prepared_backbones(
                rec=rec, fold=fold, cohort_role=role, in_b=in_b, fin_b=fin_b,
                in_fit_rng=in_fit, in_cal_rng=in_cal, in_val_rng=in_val,
                fin_fit_rng=fin_fit, fin_cal_rng=fin_cal, fin_tst_rng=fin_tst,
                alpha_3d=float(c6_t["inner_selection"]["alpha_3d"]),
                test_origins=z5["common_test_origins"], test_cids=z5["common_test_cycle_ids"],
                refs=refs, H_step=Hs, c12_saved_task=c12_results["tasks"][key],
                extra_meta={"animal_id": str(manifest_rows[rid]["animal"])},
            )
            tasks[key] = t_res
            for w in ("W_46", "W_68"):
                c13_a2 = float(t_res["track_b_arms"]["C13B_FixedAlpha_NoTTT_Arm2"][w]["cycle_equal_summary"]["trace_S_E"])
                c12_a2 = float(c12_results["tasks"][key]["arms"]["C12_Arm2_AntiOverfitCL_SelfZ_Frozen"][w]["cycle_equal_summary"]["trace_S_E"])
                max_arm2_diff = max(max_arm2_diff, abs(c13_a2 - c12_a2))
            gc.collect()
        del rec
        gc.collect()

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c13_factorial_bm.v1",
        "status": "ok",
        "protocol_lock": frozen_protocol_descriptor(),
        "max_arm2_abs_diff_vs_c12_SE": float(max_arm2_diff),
        "summary": _summarize_track_contrasts(tasks, unit_key="record_id"),
        "tasks": tasks,
    }
    output_path.write_text(json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def run_stage_ext(output_path: Path = DEFAULT_C13_EXT_RESULTS) -> dict[str, Any]:
    """Run C13 3x2 factorial across the 15 Toyoshima external records, stratified by anesthesia & animal."""
    c12_blind = h6_core.strict_json_load(h6_c12.DEFAULT_C12_BLIND_RESULTS)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()

    all_ext = [(rid, "external_awake_diagnostic") for rid in h6_c11b.BLIND_AWAKE_RECORDS] + [
        (rid, "external_anesthesia_diagnostic") for rid in h6_c11b.BLIND_ANESTHESIA_RECORDS
    ]
    tasks_awake: dict[str, Any] = {}
    tasks_anes: dict[str, Any] = {}
    max_arm2_diff = 0.0

    for rid, cohort_role in all_ext:
        mrow = manifest_rows[rid]
        rec = h6_late.load_verified_record(rid, mrow, b1_proto)
        Hs = h6_c11b.physical_step_frames(float(rec["rate_hz"]))
        animal_id = str(mrow["animal"])
        anesthesia = int(mrow["anesthesia"])
        n_cyc = int(rec["n_cycles"])
        c12_sub = c12_blind["cohort_awake_anesthesia0"] if anesthesia == 0 else c12_blind["cohort_anesthesia1"]
        for fold in h6_late.OUTER_FOLDS:
            fs_base = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
            fold_spec = {
                "inner": dict(fs_base["inner"]),
                "final": {
                    "fit_cycles": list(fs_base["final"]["fit_cycles"]),
                    "calibration_cycles": list(fs_base["final"]["calibration_cycles"]),
                    "test_cycles": [int(fs_base["final"]["test_cycles"][0]), n_cyc],
                },
            }
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C13-EXT] Running {key} (animal={animal_id}, anes={anesthesia}, H={Hs})...", flush=True)
            fit_res = h6_c11b._fit_from_scratch_backbones_and_refs(rec=rec, fold_spec=fold_spec, H_step=Hs)
            t_res = _evaluate_c13_from_prepared_backbones(
                rec=rec, fold=fold, cohort_role=cohort_role,
                in_b=fit_res["in_b"], fin_b=fit_res["fin_b"],
                in_fit_rng=fold_spec["inner"]["fit_cycles"], in_cal_rng=fold_spec["inner"]["calibration_cycles"], in_val_rng=fold_spec["inner"]["validation_cycles"],
                fin_fit_rng=fold_spec["final"]["fit_cycles"], fin_cal_rng=fold_spec["final"]["calibration_cycles"], fin_tst_rng=fold_spec["final"]["test_cycles"],
                alpha_3d=fit_res["alpha_3d"], test_origins=fit_res["test_origins"], test_cids=fit_res["test_cids"],
                refs=fit_res["refs"], H_step=Hs, c12_saved_task=c12_sub["tasks"][key],
                extra_meta={"animal_id": animal_id, "anesthesia": anesthesia},
            )
            for w in ("W_46", "W_68"):
                c13_a2 = float(t_res["track_b_arms"]["C13B_FixedAlpha_NoTTT_Arm2"][w]["cycle_equal_summary"]["trace_S_E"])
                c12_a2 = float(c12_sub["tasks"][key]["arms"]["C12_Arm2_AntiOverfitCL_SelfZ_Frozen"][w]["cycle_equal_summary"]["trace_S_E"])
                max_arm2_diff = max(max_arm2_diff, abs(c13_a2 - c12_a2))
            if anesthesia == 0:
                tasks_awake[key] = t_res
            else:
                tasks_anes[key] = t_res
            gc.collect()
        del rec
        gc.collect()

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c13_factorial_ext.v1",
        "status": "ok",
        "protocol_lock": frozen_protocol_descriptor(),
        "max_arm2_abs_diff_vs_c12_SE": float(max_arm2_diff),
        "cohort_awake_anesthesia0": {
            "n_records": len(h6_c11b.BLIND_AWAKE_RECORDS),
            "n_independent_animals": 6,
            "summary_by_animal": _summarize_track_contrasts(tasks_awake, unit_key="animal_id"),
            "tasks": tasks_awake,
        },
        "cohort_anesthesia1": {
            "n_records": len(h6_c11b.BLIND_ANESTHESIA_RECORDS),
            "summary_by_animal": _summarize_track_contrasts(tasks_anes, unit_key="animal_id"),
            "tasks": tasks_anes,
        },
    }
    output_path.write_text(json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def _print_cohort_report(title: str, summary_obj: Mapping[str, Any]) -> None:
    print(f"\n=== {title} (W_46 animal/unit-level) ===")
    for track_lbl, tkey in (("Track A [Matched Params]", "track_a"), ("Track B [Fair Per-Row Selection]", "track_b")):
        print(f"  -- {track_lbl} --")
        for cname, cval in summary_obj["paired_contrasts"]["W_46"][tkey].items():
            if "interaction" in cname:
                print(
                    f"    {cname:36s}: mean={cval['unit_mean_interaction_SE']:+.5f}, med={cval['unit_median_interaction_SE']:+.5f}, "
                    f"neg={cval['unit_neg_interaction_count']}/{cval['n_units']}"
                )
            else:
                print(
                    f"    {cname:36s}: mean={cval['unit_mean_delta_SE']:+.5f} ({cval['unit_mean_rel_pct']:+.2f}%), "
                    f"med={cval['unit_median_delta_SE']:+.5f}, wins={cval['unit_improved_count']}/{cval['n_units']} "
                    f"(folds={cval['fold_improved_count']}/{cval['n_folds']}), worst={cval['unit_worst_delta_SE']:+.5f} "
                    f"[dDm={cval['unit_mean_delta_D_mean']:+.5f}, dCen={cval['unit_mean_delta_centered']:+.5f}]"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="H6 C13 3x2 Gate x TTT Factorial Card")
    parser.add_argument("--stage", choices=("bm", "ext", "all"), default="all")
    args = parser.parse_args()
    if args.stage in ("bm", "all"):
        bm = run_stage_bm()
        print(f"[H6-C13] BM max_arm2_diff_vs_c12 = {bm['max_arm2_abs_diff_vs_c12_SE']:.3e}")
        _print_cohort_report("Benchmark (2,4,5,6,7)", bm["summary"])
    if args.stage in ("ext", "all"):
        ext = run_stage_ext()
        print(f"[H6-C13] EXT max_arm2_diff_vs_c12 = {ext['max_arm2_abs_diff_vs_c12_SE']:.3e}")
        _print_cohort_report("External Awake (6 independent animals)", ext["cohort_awake_anesthesia0"]["summary_by_animal"])
        _print_cohort_report("External Anesthesia (8 animals)", ext["cohort_anesthesia1"]["summary_by_animal"])


if __name__ == "__main__":
    main()
