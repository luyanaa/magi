"""H6-C14: State-Independent Causal Bias Adaptation vs State-Dependent Fast-Weight TTT Card.

Triggered by C13 finding:
  - TTT produces consistent -1.6%..-2.1% W_46 gains across Fixed and PlainEWMA gates
    in External Anesthesia (7/8 units) and Benchmark (4-5/5 units), with nearly 100% of
    gains concentrated in D_mean (slow work-point drift) and minimal Gate x TTT synergy.
  - PlainEWMA matches or outperforms C12 structural alpha-gating in Anesthesia & BM,
    while Fixed (Arm2) dominates adaptive alpha-gates in External Awake (6/6).

Experiment C14 holds both winning C13 gate configurations FIXED (Fixed-Gate [Arm2] and
PlainEWMA-Gate) on shared backbones and compares:
  1. Arm A: No adaptation (eta_s=0, eta_h=0)
  2. Arm B: State-independent low-DOF causal bias adaptation (b_s in R^3, b_h in R^{d_h},
            implemented via k_bias=[1.0] in the exact same step-wise Kimi-Delta stream:
            identical 1-step matured residuals r_s/r_h, identical arrival frame clock tau,
            identical lambda_forget^(1/H), eta/H step rate, DELTA_MAX=0.08 norm bound,
            rollout action position/decay, and causal 6H self-validation beta gate)
  3. Arm C: State-dependent fast-weight Kimi-Delta TTT (W_s in R^{3x7}, W_h in R^{d_hx10})

Both Track A (parameter-matched: Bias uses TTT's selected (eta_s, eta_h, kappa_beta)) and
Track B (fair independent inner.val selection over identical grids) are reported cleanly.
"""

from __future__ import annotations

import argparse
import gc
import json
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
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c12_inphase_structural_ttt_card as h6_c12
import h6_c13_gate_ttt_factorial_card as h6_c13
import h6_late_path_replication_card as h6_late

DEFAULT_C14_BM_RESULTS = ROUND_DIR / "c14_benchmark_bias_vs_ttt_results.json"
DEFAULT_C14_EXT_RESULTS = ROUND_DIR / "c14_external_bias_vs_ttt_results.json"

ARM_ORDER_C14 = (
    "C14_Ref_Arm1_3D_Frozen",
    "C14_FixedGate_NoAdapt_Arm2",
    "C14_FixedGate_Bias_TrackA",
    "C14_FixedGate_Bias_TrackB",
    "C14_FixedGate_FastWeightTTT",
    "C14_PlainEWMA_NoAdapt",
    "C14_PlainEWMA_Bias_TrackA",
    "C14_PlainEWMA_Bias_TrackB",
    "C14_PlainEWMA_FastWeightTTT",
)


def frozen_protocol_descriptor() -> dict[str, Any]:
    """Return deterministic JSON descriptor + SHA256 lock of the C14 protocol."""
    spec = {
        "schema": "omp.toyoshima.rollout_h6_c14_bias_vs_ttt.v1",
        "c13_protocol_sha256": h6_c13.frozen_protocol_descriptor()["protocol_sha256"],
        "fixed_gate_policies": ["fixed_arm2", "plain_ewma"],
        "bias_feature": "constant_scalar_one_matched_norm1",
        "matched_lr_and_clip": "lambda_forget^(1/H), eta/H, DELTA_MAX_TTT=0.08",
        "eta_s_grid": list(h6_c12.ETA_S_GRID_C12),
        "eta_h_grid": list(h6_c12.ETA_H_GRID_C12),
        "kappa_beta_grid": list(h6_c12.KAPPA_BETA_GRID_C12),
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


def _build_stream_cache(
    *,
    sde_raw: h6_c4.ControlledSDE,
    sde_hub: h6_c4.ControlledSDE,
    x_all: np.ndarray,
    s_all: np.ndarray,
    o_all: np.ndarray,
    thr_x: np.ndarray,
    c_clip_s: np.ndarray,
    alpha_hub_scalar: float,
    alpha_pre: float,
    u_nom: np.ndarray,
    edges: Sequence[int],
    fit_cycles: Sequence[int],
    eval_origins: np.ndarray,
    first_frame: float,
    half_period: float,
    cycle_frames: int,
    Hs: int,
    steps: int,
    d_scale_alpha: float,
    op_h: Mapping[str, Any],
    h_obs_all: np.ndarray,
    h_filt_all: np.ndarray,
    C_sh_s: np.ndarray,
    C_sh_x: np.ndarray,
    zeta_pre: float,
    bias_only: bool,
    pairs: Sequence[tuple[float, float]] | None = None,
) -> tuple[dict[float, dict[str, Any]], dict[tuple[float, float], dict[str, Any]]]:
    """Compute stream rollout cache for (eta_s, eta_h) pairs under either state-dependent TTT or scalar bias."""
    if pairs is None:
        eh_list = h6_c12.ETA_H_GRID_C12 if abs(float(zeta_pre)) > 0.0 else (0.0,)
        req = [(float(es), float(eh)) for es in h6_c12.ETA_S_GRID_C12 for eh in eh_list]
    else:
        req = sorted({(float(es), float(eh)) for es, eh in pairs})

    c3: dict[float, dict[str, Any]] = {}
    cz: dict[tuple[float, float], dict[str, Any]] = {}
    for es, eh in req:
        if es not in c3:
            c3[es] = h6_c11b._run_c11b_branch_stream_step(
                sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
                thr_x=thr_x, c_clip_s=c_clip_s, alpha_hub_scalar=alpha_hub_scalar, alpha_pre=alpha_pre,
                u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
                first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=Hs,
                steps=steps, eta_s=es, kappa_prior=h6_c12.KAPPA_PRIOR_GRID_C12[0], d_scale_alpha=d_scale_alpha,
                bias_only=bias_only,
            )
        if abs(float(zeta_pre)) <= 0.0:
            cz[(es, eh)] = c3[es]
        else:
            cz[(es, eh)] = h6_c11b._run_c11b_branch_stream_step(
                sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
                thr_x=thr_x, c_clip_s=c_clip_s, alpha_hub_scalar=alpha_hub_scalar, alpha_pre=alpha_pre,
                u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
                first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=Hs,
                steps=steps, eta_s=es, kappa_prior=h6_c12.KAPPA_PRIOR_GRID_C12[0], d_scale_alpha=d_scale_alpha,
                op_h=op_h, h_obs_all=h_obs_all, h_filt_all=h_filt_all,
                C_sh_s=C_sh_s, C_sh_x=C_sh_x, zeta=zeta_pre, eta_h=eh,
                bias_only=bias_only,
            )
    return c3, cz


def _evaluate_c14_from_prepared_backbones(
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
    fin_tst_rng: Sequence[int],
    alpha_3d: float,
    test_origins: np.ndarray,
    test_cids: np.ndarray,
    refs: Mapping[str, Any],
    H_step: int,
    c13_saved_task: Mapping[str, Any],
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate C14 NoAdapt vs CausalBias vs FastWeightTTT under Fixed and PlainEWMA gates."""
    Hs = int(H_step)
    y, u_nom, edges = rec["y"], rec["u_nom"], np.asarray(rec["edges"], dtype=np.int64)
    first_frame, half_period = float(rec["first_frame"]), float(rec["half_period"])
    cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
    min_origin = cycle_frames + Hs
    s0, s1 = h6_c11b.WINDOWS["W_46"]

    # Reuse C13 frozen SelfZ & winning gate configs (gates held strictly fixed!)
    selfz_cfg = c13_saved_task["shared_selfz"]
    mode_sel = str(selfz_cfg["c_sh_mode"])
    lam_sel = float(selfz_cfg["lam_sh"])
    zeta_pre = float(selfz_cfg["zeta_pre"])
    alpha_in_cal = float(selfz_cfg["alpha_in_cal"])

    sel_b = c13_saved_task["selection_track_b"]
    fix_gate_cfg = sel_b["fixed"]["gate_cfg"]
    fix_ttt_cfg = sel_b["fixed"]["ttt_cfg"]
    ord_gate_cfg = sel_b["plain_ewma"]["gate_cfg"]
    ord_ttt_cfg = sel_b["plain_ewma"]["ttt_cfg"]

    # --- 1) Inner selection for Causal Bias (bias_only=True) under the fixed gates ---
    csf_in = in_b["csf"]
    x_in, s_in, o_in = csf_in["x"], csf_in["s"], csf_in["o"]
    huber_in = csf_in["huber_x"]
    sde_raw_in, sde_hub_in = in_b["sde_raw"], in_b["sde_hub"]
    A_raw_in, B_raw_in = in_b["raw_ABGbQ"][:2]
    A_hub_in, B_hub_in = in_b["hub_ABGbQ"][:2]

    io6, _, _ = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=6 * Hs, min_origin=min_origin)
    iv6, ivc6, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=6 * Hs, min_origin=min_origin)
    tgt_x_val = np.concatenate([x_in[iv6 + j * Hs] for j in (4, 5, 6)], axis=1)
    cal_end_in = int(edges[int(in_cal_rng[1])])

    z_fit_in = h6_c11b.fit_c11b_z_operator_step(
        y=y, u_nom=u_nom, chart=in_b["chart"], s_arr=s_in, x_arr=x_in, o_arr=o_in,
        thr_x=huber_in["thr"], alpha_hub_scalar=huber_in["alpha"], u_perp=csf_in["u_perp"],
        sde_hub=sde_hub_in, sde_raw=sde_raw_in, A_raw=A_raw_in, B_raw=B_raw_in, A_hub=A_hub_in, B_hub=B_hub_in,
        edges=edges, fit_cycles=in_fit_rng, first_frame=first_frame, half_period=half_period,
        cycle_frames=cycle_frames, H_step=Hs, min_origin=min_origin, lam_sh_grid=h6_c12.LAM_SH_GRID_C12,
    )
    C_s_in = z_fit_in["c_sh_by_mode"][mode_sel][lam_sel]["C_sh_s"]
    C_x_in = z_fit_in["c_sh_by_mode"][mode_sel][lam_sel]["C_sh_x"]

    fit_ref_3d_in = h6_c11b.rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_in["thr"], alpha_hub_scalar=huber_in["alpha"], u_nom=u_nom, origins=io6,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_in_cal,
    )
    d_scale_alpha_in = float(np.mean(np.sum((fit_ref_3d_in["pred_raw"][:, s0:s1] - fit_ref_3d_in["pred_hub"][:, s0:s1]) ** 2, axis=1)))
    fit_ref_z_in = h6_c11b.rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_in["thr"], alpha_hub_scalar=huber_in["alpha"], u_nom=u_nom, origins=io6,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_in_cal,
        op_h=z_fit_in["op_h"], h_filt_all=z_fit_in["h_filt_all"], C_sh_s=C_s_in, C_sh_x=C_x_in, zeta=zeta_pre,
    )
    d_scale_zeta_in = float(np.mean(np.sum((fit_ref_z_in["pred_blend"][:, s0:s1] - fit_ref_3d_in["pred_blend"][:, s0:s1]) ** 2, axis=1)))
    c_clip_in = 3.0 * huber_in["sig_fit"]

    in_bias_3d, in_bias_z = _build_stream_cache(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_in["thr"], c_clip_s=c_clip_in, alpha_hub_scalar=huber_in["alpha"], alpha_pre=alpha_in_cal,
        u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, eval_origins=iv6,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, Hs=Hs, steps=6,
        d_scale_alpha=d_scale_alpha_in, op_h=z_fit_in["op_h"], h_obs_all=z_fit_in["h_obs_all"],
        h_filt_all=z_fit_in["h_filt_all"], C_sh_s=C_s_in, C_sh_x=C_x_in, zeta_pre=zeta_pre,
        bias_only=True,
    )

    in_no_fix = h6_c13.evaluate_decoupled_dual_gate_step(
        alpha_mode="fixed", zeta_mode="fixed_one", res_3d=in_bias_3d[0.0], res_z=in_bias_z[(0.0, 0.0)],
        eval_origins=iv6, d_scale_alpha=d_scale_alpha_in, d_scale_zeta=d_scale_zeta_in,
        alpha_pre=alpha_in_cal, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
        kappa_prior=float(fix_gate_cfg["kappa_prior"]), gamma_surp_alpha=0.0, kappa_zeta=float(fix_gate_cfg["kappa_zeta"]),
        cal_end_frame=cal_end_in,
    )
    bias_fix_sel = h6_c13._select_ttt_for_dual_policy(
        alpha_mode="fixed", zeta_mode="fixed_one", dual_noW=in_no_fix, val_mse_noW=float(fix_gate_cfg["val_mse"]),
        cache_3d=in_bias_3d, cache_z=in_bias_z, iv6=iv6, ivc6=ivc6, tgt_x_val=tgt_x_val, in_val_rng=in_val_rng,
        d_scale_alpha_in=d_scale_alpha_in, d_scale_zeta_in=d_scale_zeta_in, alpha_in_cal=alpha_in_cal,
        zeta_pre=zeta_pre, cycle_frames=cycle_frames, Hs=Hs,
        kappa_prior=float(fix_gate_cfg["kappa_prior"]), gamma_surp_alpha=0.0, kappa_zeta=float(fix_gate_cfg["kappa_zeta"]),
        cal_end_in=cal_end_in,
    )

    in_no_ord = h6_c13.evaluate_decoupled_dual_gate_step(
        alpha_mode="plain_ewma", zeta_mode="plain_ewma", res_3d=in_bias_3d[0.0], res_z=in_bias_z[(0.0, 0.0)],
        eval_origins=iv6, d_scale_alpha=d_scale_alpha_in, d_scale_zeta=d_scale_zeta_in,
        alpha_pre=alpha_in_cal, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
        kappa_prior=float(ord_gate_cfg["kappa_prior"]), gamma_surp_alpha=0.0, kappa_zeta=float(ord_gate_cfg["kappa_zeta"]),
        cal_end_frame=cal_end_in,
    )
    bias_ord_sel = h6_c13._select_ttt_for_dual_policy(
        alpha_mode="plain_ewma", zeta_mode="plain_ewma", dual_noW=in_no_ord, val_mse_noW=float(ord_gate_cfg["val_mse"]),
        cache_3d=in_bias_3d, cache_z=in_bias_z, iv6=iv6, ivc6=ivc6, tgt_x_val=tgt_x_val, in_val_rng=in_val_rng,
        d_scale_alpha_in=d_scale_alpha_in, d_scale_zeta_in=d_scale_zeta_in, alpha_in_cal=alpha_in_cal,
        zeta_pre=zeta_pre, cycle_frames=cycle_frames, Hs=Hs,
        kappa_prior=float(ord_gate_cfg["kappa_prior"]), gamma_surp_alpha=0.0, kappa_zeta=float(ord_gate_cfg["kappa_zeta"]),
        cal_end_in=cal_end_in,
    )

    # --- 2) Shared Final Evaluation ---
    csf_fin = fin_b["csf"]
    x_fin, s_fin, o_fin = csf_fin["x"], csf_fin["s"], csf_fin["o"]
    huber_fin = csf_fin["huber_x"]
    sde_raw_k1, sde_hub_k1 = fin_b["sde_raw"], fin_b["sde_hub"]
    A_raw_f, B_raw_f = fin_b["raw_ABGbQ"][:2]
    A_hub_f, B_hub_f = fin_b["hub_ABGbQ"][:2]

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

    ttt_pairs = [(0.0, 0.0), (float(fix_ttt_cfg["eta_s"]), float(fix_ttt_cfg["eta_h"])), (float(ord_ttt_cfg["eta_s"]), float(ord_ttt_cfg["eta_h"]))]
    bias_pairs = ttt_pairs + [(float(bias_fix_sel["eta_s"]), float(bias_fix_sel["eta_h"])), (float(bias_ord_sel["eta_s"]), float(bias_ord_sel["eta_h"]))]

    fin_ttt_3d, fin_ttt_z = _build_stream_cache(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], c_clip_s=c_clip_fin, alpha_hub_scalar=huber_fin["alpha"], alpha_pre=alpha_3d,
        u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, eval_origins=test_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, Hs=Hs, steps=h6_late.STRESS_STEPS,
        d_scale_alpha=d_scale_alpha_fin, op_h=z_op_fin["op_h"], h_obs_all=z_op_fin["h_obs_all"],
        h_filt_all=z_op_fin["h_filt_all"], C_sh_s=C_s_fin, C_sh_x=C_x_fin, zeta_pre=zeta_pre,
        bias_only=False, pairs=ttt_pairs,
    )
    fin_bias_3d, fin_bias_z = _build_stream_cache(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], c_clip_s=c_clip_fin, alpha_hub_scalar=huber_fin["alpha"], alpha_pre=alpha_3d,
        u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, eval_origins=test_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, Hs=Hs, steps=h6_late.STRESS_STEPS,
        d_scale_alpha=d_scale_alpha_fin, op_h=z_op_fin["op_h"], h_obs_all=z_op_fin["h_obs_all"],
        h_filt_all=z_op_fin["h_filt_all"], C_sh_s=C_s_fin, C_sh_x=C_x_fin, zeta_pre=zeta_pre,
        bias_only=True, pairs=bias_pairs,
    )
    st_fin = fin_ttt_3d[0.0]["stream_context"]["stream_origins"]

    def _eval_adapt_arm(
        alpha_mode: str,
        zeta_mode: str,
        kp: float,
        kz: float,
        c3: Mapping[float, Mapping[str, Any]],
        cz: Mapping[tuple[float, float], Mapping[str, Any]],
        dual0: Mapping[str, Any],
        es: float,
        eh: float,
        kb: float,
    ) -> dict[str, Any]:
        if es <= 0.0 and eh <= 0.0:
            return {**dual0, "beta_ttt_u": np.zeros(test_origins.size, dtype=np.float64)}
        dualW = h6_c13.evaluate_decoupled_dual_gate_step(
            alpha_mode=alpha_mode, zeta_mode=zeta_mode, res_3d=c3[es], res_z=cz[(es, eh)],
            eval_origins=test_origins, d_scale_alpha=d_scale_alpha_fin, d_scale_zeta=d_scale_zeta_fin,
            alpha_pre=alpha_3d, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
            kappa_prior=kp, gamma_surp_alpha=0.0, kappa_zeta=kz,
        )
        gated = h6_c13.apply_common_causal_beta_gate_step(
            dual_noW=dual0, dual_withW=dualW, stream_origins=st_fin,
            eval_origins=test_origins, cycle_frames=cycle_frames, H_step=Hs, kappa_beta=kb,
        )
        return {**dual0, **gated}

    # Fixed Gate (Arm2)
    f_kp, f_kz = float(fix_gate_cfg["kappa_prior"]), float(fix_gate_cfg["kappa_zeta"])
    dual0_fix = h6_c13.evaluate_decoupled_dual_gate_step(
        alpha_mode="fixed", zeta_mode="fixed_one", res_3d=fin_ttt_3d[0.0], res_z=fin_ttt_z[(0.0, 0.0)],
        eval_origins=test_origins, d_scale_alpha=d_scale_alpha_fin, d_scale_zeta=d_scale_zeta_fin,
        alpha_pre=alpha_3d, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
        kappa_prior=f_kp, gamma_surp_alpha=0.0, kappa_zeta=f_kz,
    )
    fix_bias_ta = _eval_adapt_arm("fixed", "fixed_one", f_kp, f_kz, fin_bias_3d, fin_bias_z, dual0_fix, float(fix_ttt_cfg["eta_s"]), float(fix_ttt_cfg["eta_h"]), float(fix_ttt_cfg["kappa_beta"]))
    fix_bias_tb = _eval_adapt_arm("fixed", "fixed_one", f_kp, f_kz, fin_bias_3d, fin_bias_z, dual0_fix, float(bias_fix_sel["eta_s"]), float(bias_fix_sel["eta_h"]), float(bias_fix_sel["kappa_beta"]))
    fix_ttt = _eval_adapt_arm("fixed", "fixed_one", f_kp, f_kz, fin_ttt_3d, fin_ttt_z, dual0_fix, float(fix_ttt_cfg["eta_s"]), float(fix_ttt_cfg["eta_h"]), float(fix_ttt_cfg["kappa_beta"]))

    # PlainEWMA Gate
    o_kp, o_kz = float(ord_gate_cfg["kappa_prior"]), float(ord_gate_cfg["kappa_zeta"])
    dual0_ord = h6_c13.evaluate_decoupled_dual_gate_step(
        alpha_mode="plain_ewma", zeta_mode="plain_ewma", res_3d=fin_ttt_3d[0.0], res_z=fin_ttt_z[(0.0, 0.0)],
        eval_origins=test_origins, d_scale_alpha=d_scale_alpha_fin, d_scale_zeta=d_scale_zeta_fin,
        alpha_pre=alpha_3d, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
        kappa_prior=o_kp, gamma_surp_alpha=0.0, kappa_zeta=o_kz,
    )
    ord_bias_ta = _eval_adapt_arm("plain_ewma", "plain_ewma", o_kp, o_kz, fin_bias_3d, fin_bias_z, dual0_ord, float(ord_ttt_cfg["eta_s"]), float(ord_ttt_cfg["eta_h"]), float(ord_ttt_cfg["kappa_beta"]))
    ord_bias_tb = _eval_adapt_arm("plain_ewma", "plain_ewma", o_kp, o_kz, fin_bias_3d, fin_bias_z, dual0_ord, float(bias_ord_sel["eta_s"]), float(bias_ord_sel["eta_h"]), float(bias_ord_sel["kappa_beta"]))
    ord_ttt = _eval_adapt_arm("plain_ewma", "plain_ewma", o_kp, o_kz, fin_ttt_3d, fin_ttt_z, dual0_ord, float(ord_ttt_cfg["eta_s"]), float(ord_ttt_cfg["eta_h"]), float(ord_ttt_cfg["kappa_beta"]))

    roll_arm1 = h6_c11b.rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=h6_late.STRESS_STEPS, alpha_blend=alpha_3d,
    )
    tgt_x_24 = np.concatenate([x_fin[test_origins + (j + 1) * Hs] for j in range(h6_late.STRESS_STEPS)], axis=1)

    def _score(pred_24: np.ndarray) -> dict[str, Any]:
        return h6_c8.score_deterministic_windows(pred_24=pred_24, tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng)

    arms = {
        "C14_Ref_Arm1_3D_Frozen": _score(roll_arm1["pred_blend"]),
        "C14_FixedGate_NoAdapt_Arm2": _score(dual0_fix["pred_blend"]),
        "C14_FixedGate_Bias_TrackA": _score(fix_bias_ta["pred_blend"]),
        "C14_FixedGate_Bias_TrackB": _score(fix_bias_tb["pred_blend"]),
        "C14_FixedGate_FastWeightTTT": _score(fix_ttt["pred_blend"]),
        "C14_PlainEWMA_NoAdapt": _score(dual0_ord["pred_blend"]),
        "C14_PlainEWMA_Bias_TrackA": _score(ord_bias_ta["pred_blend"]),
        "C14_PlainEWMA_Bias_TrackB": _score(ord_bias_tb["pred_blend"]),
        "C14_PlainEWMA_FastWeightTTT": _score(ord_ttt["pred_blend"]),
    }

    return {
        "record_id": str(rec["record_id"]),
        "fold": int(fold),
        "rate_hz": float(rec["rate_hz"]),
        "H_step": int(Hs),
        "cohort_role": cohort_role,
        "bias_selection": {"fixed_gate": bias_fix_sel, "plain_ewma_gate": bias_ord_sel},
        "ttt_selection": {"fixed_gate": fix_ttt_cfg, "plain_ewma_gate": ord_ttt_cfg},
        "online_beta_means": {
            "fix_bias_ta": float(np.mean(fix_bias_ta["beta_ttt_u"])),
            "fix_bias_tb": float(np.mean(fix_bias_tb["beta_ttt_u"])),
            "fix_ttt": float(np.mean(fix_ttt["beta_ttt_u"])),
            "ord_bias_ta": float(np.mean(ord_bias_ta["beta_ttt_u"])),
            "ord_bias_tb": float(np.mean(ord_bias_tb["beta_ttt_u"])),
            "ord_ttt": float(np.mean(ord_ttt["beta_ttt_u"])),
        },
        "arms": arms,
        "strong_references": dict(refs),
        **dict(extra_meta or {}),
    }


def _summarize_c14_units(tasks: Mapping[str, Any], unit_key: str) -> dict[str, Any]:
    """Summarize C14 unit-level Bias vs TTT contrasts across W_46 and W_68."""
    units = sorted({str(t[unit_key]) for t in tasks.values()}, key=lambda x: (int(x) if x.isdigit() else 999, x))
    per_unit: dict[str, Any] = {}
    for uid in units:
        u_keys = sorted(k for k, v in tasks.items() if str(v[unit_key]) == uid)
        row: dict[str, Any] = {"task_keys": u_keys, "cohort_role": tasks[u_keys[0]]["cohort_role"]}
        for win in ("W_46", "W_68"):
            row[win] = {
                a: {
                    "SE": float(np.mean([tasks[k]["arms"][a][win]["cycle_equal_summary"]["trace_S_E"] for k in u_keys])),
                    "D_mean": float(np.mean([tasks[k]["arms"][a][win]["cycle_equal_summary"]["trace_D_mean"] for k in u_keys])),
                    "centered": float(np.mean([tasks[k]["arms"][a][win]["cycle_equal_summary"]["trace_centered"] for k in u_keys])),
                }
                for a in ARM_ORDER_C14
            }
        per_unit[uid] = row

    def _paired(a_arm: str, b_arm: str, win: str) -> dict[str, Any]:
        diffs = [per_unit[u][win][a_arm]["SE"] - per_unit[u][win][b_arm]["SE"] for u in units]
        rels = [diffs[i] / max(per_unit[units[i]][win][b_arm]["SE"], 1e-12) for i in range(len(units))]
        dm = [per_unit[u][win][a_arm]["D_mean"] - per_unit[u][win][b_arm]["D_mean"] for u in units]
        cn = [per_unit[u][win][a_arm]["centered"] - per_unit[u][win][b_arm]["centered"] for u in units]
        fdiffs = [
            float(tasks[k]["arms"][a_arm][win]["cycle_equal_summary"]["trace_S_E"])
            - float(tasks[k]["arms"][b_arm][win]["cycle_equal_summary"]["trace_S_E"])
            for k in tasks
        ]
        return {
            "n_units": len(units),
            "n_folds": len(tasks),
            "unit_improved_count": sum(1 for x in diffs if x < 0.0),
            "fold_improved_count": sum(1 for x in fdiffs if x < 0.0),
            "unit_mean_delta_SE": float(np.mean(diffs)),
            "unit_median_delta_SE": float(np.median(diffs)),
            "unit_mean_rel_pct": float(100.0 * np.mean(rels)),
            "unit_best_delta_SE": float(np.min(diffs)),
            "unit_worst_delta_SE": float(np.max(diffs)),
            "unit_mean_delta_D_mean": float(np.mean(dm)),
            "unit_mean_delta_centered": float(np.mean(cn)),
            "per_unit_delta_SE": {units[i]: float(diffs[i]) for i in range(len(units))},
        }

    contrasts: dict[str, Any] = {}
    for win in ("W_46", "W_68"):
        contrasts[win] = {
            "FixedGate_BiasTA_minus_NoAdapt": _paired("C14_FixedGate_Bias_TrackA", "C14_FixedGate_NoAdapt_Arm2", win),
            "FixedGate_BiasTB_minus_NoAdapt": _paired("C14_FixedGate_Bias_TrackB", "C14_FixedGate_NoAdapt_Arm2", win),
            "FixedGate_TTT_minus_NoAdapt": _paired("C14_FixedGate_FastWeightTTT", "C14_FixedGate_NoAdapt_Arm2", win),
            "FixedGate_TTT_minus_BiasTA": _paired("C14_FixedGate_FastWeightTTT", "C14_FixedGate_Bias_TrackA", win),
            "FixedGate_TTT_minus_BiasTB": _paired("C14_FixedGate_FastWeightTTT", "C14_FixedGate_Bias_TrackB", win),
            "PlainEWMA_BiasTA_minus_NoAdapt": _paired("C14_PlainEWMA_Bias_TrackA", "C14_PlainEWMA_NoAdapt", win),
            "PlainEWMA_BiasTB_minus_NoAdapt": _paired("C14_PlainEWMA_Bias_TrackB", "C14_PlainEWMA_NoAdapt", win),
            "PlainEWMA_TTT_minus_NoAdapt": _paired("C14_PlainEWMA_FastWeightTTT", "C14_PlainEWMA_NoAdapt", win),
            "PlainEWMA_TTT_minus_BiasTA": _paired("C14_PlainEWMA_FastWeightTTT", "C14_PlainEWMA_Bias_TrackA", win),
            "PlainEWMA_TTT_minus_BiasTB": _paired("C14_PlainEWMA_FastWeightTTT", "C14_PlainEWMA_Bias_TrackB", win),
            "PlainEWMA_BiasTB_minus_Arm1": _paired("C14_PlainEWMA_Bias_TrackB", "C14_Ref_Arm1_3D_Frozen", win),
            "FixedGate_BiasTB_minus_Arm1": _paired("C14_FixedGate_Bias_TrackB", "C14_Ref_Arm1_3D_Frozen", win),
        }
    return {"per_unit_summary": per_unit, "paired_contrasts": contrasts}


def run_stage_bm(output_path: Path = DEFAULT_C14_BM_RESULTS) -> dict[str, Any]:
    """Run C14 on Toyoshima benchmark cohort (2, 4, 5, 6, 7)."""
    prev_results = h6_core.strict_json_load(h6_c2.DEFAULT_REPLICATION_RESULTS)
    c4_results = h6_core.strict_json_load(h6_c4.DEFAULT_C4_RESULTS)
    c5_results = h6_core.strict_json_load(h6_c5.DEFAULT_C5_RESULTS)
    c6_results = h6_core.strict_json_load(h6_c6.DEFAULT_C6_RESULTS)
    c9_results = h6_core.strict_json_load(h6_c9.DEFAULT_C9_RESULTS)
    c13_bm = h6_core.strict_json_load(h6_c13.DEFAULT_C13_BM_RESULTS)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()

    tasks: dict[str, Any] = {}
    max_c13_ttt_diff = 0.0
    for rid in h6_late.ALL_RECORDS:
        rec = h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto)
        Hs = h6_c11b.physical_step_frames(float(rec["rate_hz"]))
        cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
        min_origin = cycle_frames + Hs
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C14-BM] Running {key}...", flush=True)
            prev_t, c4_t, c5_t, c6_t = prev_results["tasks"][key], c4_results["tasks"][key], c5_results["tasks"][key], c6_results["tasks"][key]
            with np.load(h6_core.ROOT / c4_t["operator_archive"]["path"], allow_pickle=False) as z4f:
                z4 = {k: z4f[k] for k in z4f.files}
            with np.load(h6_core.ROOT / c5_t["operator_archive"]["path"], allow_pickle=False) as z5f:
                z5 = {k: z5f[k] for k in z5f.files}
            fs = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
            in_fit, in_cal, in_val = list(fs["inner"]["fit_cycles"]), list(fs["inner"]["calibration_cycles"]), list(fs["inner"]["validation_cycles"])
            fin_fit, fin_tst = list(fs["final"]["fit_cycles"]), list(prev_t["test_cycles"])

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
            t_res = _evaluate_c14_from_prepared_backbones(
                rec=rec, fold=fold, cohort_role=role, in_b=in_b, fin_b=fin_b,
                in_fit_rng=in_fit, in_cal_rng=in_cal, in_val_rng=in_val,
                fin_fit_rng=fin_fit, fin_tst_rng=fin_tst,
                alpha_3d=float(c6_t["inner_selection"]["alpha_3d"]),
                test_origins=z5["common_test_origins"], test_cids=z5["common_test_cycle_ids"],
                refs=refs, H_step=Hs, c13_saved_task=c13_bm["tasks"][key],
                extra_meta={"animal_id": str(manifest_rows[rid]["animal"])},
            )
            tasks[key] = t_res
            for w in ("W_46", "W_68"):
                max_c13_ttt_diff = max(
                    max_c13_ttt_diff,
                    abs(float(t_res["arms"]["C14_PlainEWMA_FastWeightTTT"][w]["cycle_equal_summary"]["trace_S_E"])
                        - float(c13_bm["tasks"][key]["track_b_arms"]["C13B_PlainEWMA_TTT"][w]["cycle_equal_summary"]["trace_S_E"])),
                )
            gc.collect()
        del rec
        gc.collect()

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c14_bias_vs_ttt_bm.v1",
        "status": "ok",
        "protocol_lock": frozen_protocol_descriptor(),
        "max_c14_vs_c13_plain_ttt_diff_SE": float(max_c13_ttt_diff),
        "summary": _summarize_c14_units(tasks, unit_key="record_id"),
        "tasks": tasks,
    }
    output_path.write_text(json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def run_stage_ext(output_path: Path = DEFAULT_C14_EXT_RESULTS) -> dict[str, Any]:
    """Run C14 across the 15 Toyoshima external records, stratified by anesthesia & animal."""
    c13_ext = h6_core.strict_json_load(h6_c13.DEFAULT_C13_EXT_RESULTS)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()

    all_ext = [(rid, "external_awake_diagnostic") for rid in h6_c11b.BLIND_AWAKE_RECORDS] + [
        (rid, "external_anesthesia_diagnostic") for rid in h6_c11b.BLIND_ANESTHESIA_RECORDS
    ]
    tasks_awake: dict[str, Any] = {}
    tasks_anes: dict[str, Any] = {}
    max_c13_ttt_diff = 0.0

    for rid, cohort_role in all_ext:
        mrow = manifest_rows[rid]
        rec = h6_late.load_verified_record(rid, mrow, b1_proto)
        Hs = h6_c11b.physical_step_frames(float(rec["rate_hz"]))
        animal_id = str(mrow["animal"])
        anesthesia = int(mrow["anesthesia"])
        n_cyc = int(rec["n_cycles"])
        c13_sub = c13_ext["cohort_awake_anesthesia0"] if anesthesia == 0 else c13_ext["cohort_anesthesia1"]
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
            print(f"[H6-C14-EXT] Running {key} (animal={animal_id}, anes={anesthesia}, H={Hs})...", flush=True)
            fit_res = h6_c11b._fit_from_scratch_backbones_and_refs(rec=rec, fold_spec=fold_spec, H_step=Hs)
            t_res = _evaluate_c14_from_prepared_backbones(
                rec=rec, fold=fold, cohort_role=cohort_role,
                in_b=fit_res["in_b"], fin_b=fit_res["fin_b"],
                in_fit_rng=fold_spec["inner"]["fit_cycles"], in_cal_rng=fold_spec["inner"]["calibration_cycles"], in_val_rng=fold_spec["inner"]["validation_cycles"],
                fin_fit_rng=fold_spec["final"]["fit_cycles"], fin_tst_rng=fold_spec["final"]["test_cycles"],
                alpha_3d=fit_res["alpha_3d"], test_origins=fit_res["test_origins"], test_cids=fit_res["test_cids"],
                refs=fit_res["refs"], H_step=Hs, c13_saved_task=c13_sub["tasks"][key],
                extra_meta={"animal_id": animal_id, "anesthesia": anesthesia},
            )
            for w in ("W_46", "W_68"):
                max_c13_ttt_diff = max(
                    max_c13_ttt_diff,
                    abs(float(t_res["arms"]["C14_PlainEWMA_FastWeightTTT"][w]["cycle_equal_summary"]["trace_S_E"])
                        - float(c13_sub["tasks"][key]["track_b_arms"]["C13B_PlainEWMA_TTT"][w]["cycle_equal_summary"]["trace_S_E"])),
                )
            if anesthesia == 0:
                tasks_awake[key] = t_res
            else:
                tasks_anes[key] = t_res
            gc.collect()
        del rec
        gc.collect()

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c14_bias_vs_ttt_ext.v1",
        "status": "ok",
        "protocol_lock": frozen_protocol_descriptor(),
        "max_c14_vs_c13_plain_ttt_diff_SE": float(max_c13_ttt_diff),
        "cohort_awake_anesthesia0": {
            "n_records": len(h6_c11b.BLIND_AWAKE_RECORDS),
            "n_independent_animals": 6,
            "summary_by_animal": _summarize_c14_units(tasks_awake, unit_key="animal_id"),
            "tasks": tasks_awake,
        },
        "cohort_anesthesia1": {
            "n_records": len(h6_c11b.BLIND_ANESTHESIA_RECORDS),
            "summary_by_animal": _summarize_c14_units(tasks_anes, unit_key="animal_id"),
            "tasks": tasks_anes,
        },
    }
    output_path.write_text(json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def _print_c14_report(title: str, summary_obj: Mapping[str, Any]) -> None:
    print(f"\n=== {title} (W_46 animal/unit-level) ===")
    for cname, cval in summary_obj["paired_contrasts"]["W_46"].items():
        print(
            f"  {cname:34s}: mean={cval['unit_mean_delta_SE']:+.5f} ({cval['unit_mean_rel_pct']:+.2f}%), "
            f"med={cval['unit_median_delta_SE']:+.5f}, wins={cval['unit_improved_count']}/{cval['n_units']} "
            f"(folds={cval['fold_improved_count']}/{cval['n_folds']}), worst={cval['unit_worst_delta_SE']:+.5f} "
            f"[dDm={cval['unit_mean_delta_D_mean']:+.5f}, dCen={cval['unit_mean_delta_centered']:+.5f}]"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="H6 C14 Causal Bias vs Fast-Weight TTT Card")
    parser.add_argument("--stage", choices=("bm", "ext", "all"), default="all")
    args = parser.parse_args()
    if args.stage in ("bm", "all"):
        bm = run_stage_bm()
        print(f"[H6-C14] BM max_vs_c13_ttt = {bm['max_c14_vs_c13_plain_ttt_diff_SE']:.3e}")
        _print_c14_report("Benchmark (2,4,5,6,7)", bm["summary"])
    if args.stage in ("ext", "all"):
        ext = run_stage_ext()
        print(f"[H6-C14] EXT max_vs_c13_ttt = {ext['max_c14_vs_c13_plain_ttt_diff_SE']:.3e}")
        _print_c14_report("External Awake (6 independent animals)", ext["cohort_awake_anesthesia0"]["summary_by_animal"])
        _print_c14_report("External Anesthesia (8 animals)", ext["cohort_anesthesia1"]["summary_by_animal"])


if __name__ == "__main__":
    main()
