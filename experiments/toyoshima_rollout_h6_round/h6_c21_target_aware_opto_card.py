"""C21: Target-aware fit-only PCA3-projected optogenetic driver verification on RawRandi (clean14 & top26)."""
from __future__ import annotations

import argparse
import csv
import gc
import math
from pathlib import Path
import sys
import time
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
import h6_c6_gated_multiscale_ito_card as h6_c6
import h6_c8_zero_noise_blend_card as h6_c8
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c13_gate_ttt_factorial_card as h6_c13
import h6_c15_long_cohort_batch1_card as h6_c15
import h6_c17_linear_slow_fast_card as h6_c17
import h6_c18_anchor_observer_card as h6_c18


OUTPUT_DIR = ROUND_DIR / "c21_fold2_results"
INDEX_PATH = OUTPUT_DIR / "c21_target_aware_opto_results.json"
N_ISO_BINS = 6
ISO_LAMBDA_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
ARM_NAMES = (
    "NoDriver",
    "ScalarPulse",
    "TargetPCA3_VAR2",
    "TargetPCA3_IsoKernel",
    "TargetPCA3_IsoKernel_PastOnly",
    "TargetPCA3_ShuffledControl",
)


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "omp.toyoshima.rollout_h6_c21_target_aware_opto.v2",
        "hypothesis": "Fit-only whitened PCA3 loading vector v_k = components[k]/sqrt(eigenvalues) projects single-neuron optogenetic targets zero-shot into signed 3D whole-brain drive, unlocking directional evoked response prediction missed by identity-blind scalar pulses.",
        "arms": list(ARM_NAMES),
        "cohorts": ["randi_clean14", "randi_top26"],
        "fold": 2,
        "iso_bins": N_ISO_BINS,
        "iso_ridge_normalization": "trace_per_active_col",
        "iso_lambda_grid": list(ISO_LAMBDA_GRID),
        "strata": ["all", "pulse_onset_1H", "pulse_onset_1H_kept_target", "pulse_active_W46", "quiet_1H"],
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


def build_target_pca3_streams(
    *,
    n_frames: int,
    stim_targets: np.ndarray,
    stim_starts: np.ndarray,
    raw_to_kept: Mapping[int, int],
    chart: h6_core.b1_core.PCAChart,
    H_step: int,
    n_bins: int = N_ISO_BINS,
    shuffle_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly fit-only PCA3-projected pulse streams (u_vec [T,3] and lag-bin tensor phi_iso [T,n_bins,3])."""
    Hs = int(H_step)
    T = int(n_frames)
    load_v = np.asarray(chart.components, dtype=np.float64) / np.sqrt(np.asarray(chart.eigenvalues, dtype=np.float64))[None, :]
    n_kept = int(load_v.shape[0])
    if shuffle_seed is not None:
        rng = np.random.default_rng(int(shuffle_seed))
        perm = rng.permutation(n_kept)
        load_v = load_v[perm]

    u_vec = np.zeros((T, 3), dtype=np.float64)
    phi_iso = np.zeros((T, int(n_bins), 3), dtype=np.float64)
    for tg, st in zip(np.asarray(stim_targets, dtype=np.int64).tolist(), np.asarray(stim_starts, dtype=np.int64).tolist()):
        if int(tg) not in raw_to_kept or not (0 <= int(st) < T):
            continue
        vk = load_v[raw_to_kept[int(tg)]]
        # Unit-integral causal boxcar of width H on [st, st+H) for VAR2 step drive
        e0 = min(T, int(st) + Hs)
        u_vec[int(st) : e0] += vk[None, :] / float(Hs)
        # Causal lag-bin indicator: frame t falls in bin b iff b*H <= t - st < (b+1)*H
        for b in range(int(n_bins)):
            a = int(st) + b * Hs
            c = min(T, int(st) + (b + 1) * Hs)
            if a < T and c > a:
                phi_iso[a:c, b, :] += vk[None, :]
    return u_vec, phi_iso


def target_var2_driver_features(u_vec: np.ndarray, origins: np.ndarray, H_step: int) -> np.ndarray:
    """Compact 9D strictly causal step-level target-projected drive: [cur, lag1, lag2] integrals."""
    Hs = int(H_step)
    T = int(u_vec.shape[0])
    rows = np.asarray(origins, dtype=np.int64)
    if rows.size == 0:
        return np.empty((0, 9), dtype=np.float64)
    cs = np.vstack((np.zeros((1, 3), dtype=np.float64), np.cumsum(u_vec, axis=0)))
    def _win_sum(start_arr: np.ndarray, stop_arr: np.ndarray) -> np.ndarray:
        a = np.clip(start_arr, 0, T)
        b = np.clip(stop_arr, 0, T)
        return cs[b] - cs[a]
    d0 = _win_sum(rows, rows + Hs)
    d1 = _win_sum(rows - Hs, rows)
    d2 = _win_sum(rows - 2 * Hs, rows - Hs)
    return np.hstack((d0, d1, d2))


def _roll_linear_custom_driver(
    *,
    A: np.ndarray,
    B: np.ndarray,
    G: np.ndarray,
    b: np.ndarray,
    state_arr: np.ndarray,
    u_vec: np.ndarray,
    origins: np.ndarray,
    H_step: int,
    steps: int,
) -> np.ndarray:
    Hs = int(H_step)
    orig = np.asarray(origins, dtype=np.int64)
    if orig.size == 0:
        return np.empty((0, int(steps) * 3), dtype=np.float64)
    cur = np.asarray(state_arr[orig], dtype=np.float64).copy()
    prv = np.asarray(state_arr[orig - Hs], dtype=np.float64).copy()
    out = np.empty((orig.size, int(steps) * 3), dtype=np.float64)
    for j in range(int(steps)):
        drv = target_var2_driver_features(u_vec, orig + j * Hs, Hs)
        nxt = b[None, :] + cur @ A.T + prv @ B.T + drv @ G.T
        out[:, 3 * j : 3 * (j + 1)] = nxt
        prv, cur = cur, nxt
    return out


def _fit_target_var2_branch(
    *,
    state_arr: np.ndarray,
    u_vec: np.ndarray,
    origins: np.ndarray,
    weights: np.ndarray,
    H_step: int,
    eta: float,
) -> dict[str, Any]:
    Hs = int(H_step)
    drv = target_var2_driver_features(u_vec, origins, Hs)
    inp = np.column_stack((state_arr[origins], state_arr[origins - Hs], drv))
    tgt = state_arr[origins + Hs]
    mdl = h6_core.b1_core.fit_conditional_gmm(inp, tgt, weights, components=1, eta=float(eta))
    # Extract affine parameters generically from K=1 conditional Gaussian (input_dim = 6 + 9 = 15, output_dim = 3)
    d_in = inp.shape[1]
    jm = np.asarray(mdl.joint_means[0], dtype=np.float64)
    jc = np.asarray(mdl.joint_covariances[0], dtype=np.float64)
    s_xx = h6_core.b1_core._require_spd(jc[:d_in, :d_in], "target_var2_sxx")
    lower = np.linalg.cholesky(s_xx)
    h_mat = h6_core.b1_core._chol_solve(lower, jc[:d_in, d_in:]).T  # (3, d_in)
    sc = np.asarray(mdl.input_scaler.scale, dtype=np.float64)
    mn = np.asarray(mdl.input_scaler.mean, dtype=np.float64)
    w_raw = h_mat / sc[None, :]
    b_vec = jm[d_in:] - h_mat @ jm[:d_in] - w_raw @ mn
    return {"A": w_raw[:, 0:3], "B": w_raw[:, 3:6], "G": w_raw[:, 6:], "b": b_vec, "eta": float(eta)}


def fit_isotropic_pulse_kernel(
    *,
    phi_iso: np.ndarray,
    origins: np.ndarray,
    residuals_18d: np.ndarray,
    H_step: int,
    lam: float,
    past_only: bool = False,
) -> np.ndarray:
    """Fit 12-scalar isotropic target-directed kernel theta = [theta_tgt(6), theta_org(6)] with dimensionless trace-normalized ridge."""
    Hs = int(H_step)
    orig = np.asarray(origins, dtype=np.int64)
    n_bins = int(phi_iso.shape[1])
    p = 2 * n_bins
    g_mat = np.zeros((p, p), dtype=np.float64)
    rhs = np.zeros(p, dtype=np.float64)
    phi_org = phi_iso[orig]  # (N, n_bins, 3)
    n_tot = 0
    for j in range(1, 7):
        phi_tgt = phi_iso[orig + j * Hs].copy()  # (N, n_bins, 3)
        if past_only:
            # Exact causal partition: bins b < j correspond strictly to future pulses (st > orig); b >= j to st <= orig.
            phi_tgt[:, : min(j, n_bins), :] = 0.0
        # Design matrix stacking 3 coordinates as independent isotropic equations: shape (N*3, 2*n_bins)
        feat = np.concatenate((phi_tgt, phi_org), axis=1).transpose(0, 2, 1).reshape(-1, p)
        y_vec = residuals_18d[:, 3 * (j - 1) : 3 * j].reshape(-1)
        g_mat += feat.T @ feat
        rhs += feat.T @ y_vec
        n_tot += y_vec.size
    g_mat = g_mat / max(n_tot, 1)
    rhs = rhs / max(n_tot, 1)
    diag = np.diag(g_mat)
    active_cols = max(int(np.count_nonzero(diag > 0.0)), 1)
    g_scale = max(float(np.sum(diag)) / active_cols, 1e-12)
    return np.linalg.solve(g_mat + float(lam) * g_scale * np.eye(p, dtype=np.float64), rhs)


def predict_isotropic_pulse_kernel(
    *,
    phi_iso: np.ndarray,
    origins: np.ndarray,
    theta: np.ndarray,
    H_step: int,
    past_only: bool = False,
) -> np.ndarray:
    """Predict 18D (steps 1..6) isotropic target-directed residual adjustment."""
    Hs = int(H_step)
    orig = np.asarray(origins, dtype=np.int64)
    n_bins = int(phi_iso.shape[1])
    th_tgt = np.asarray(theta[:n_bins], dtype=np.float64)
    th_org = np.asarray(theta[n_bins:], dtype=np.float64)
    base_org = np.einsum("nbd,b->nd", phi_iso[orig], th_org)  # (N, 3)
    out = np.empty((orig.size, 18), dtype=np.float64)
    for j in range(1, 7):
        if past_only:
            th_step = th_tgt.copy()
            th_step[: min(j, n_bins)] = 0.0
        else:
            th_step = th_tgt
        out[:, 3 * (j - 1) : 3 * j] = np.einsum("nbd,b->nd", phi_iso[orig + j * Hs], th_step) + base_org
    return out


def _run_target_var2_pipeline(
    *,
    rec_no: Mapping[str, Any],
    stim_targets: np.ndarray,
    stim_starts: np.ndarray,
    raw_to_kept: Mapping[int, int],
    fold_spec: Mapping[str, Any],
    H_step: int,
    cycle_frames: int,
    tst_origins: np.ndarray,
) -> np.ndarray:
    """Fit full C17-symmetric Linear_PlainEWMA using strictly fit-only 9D TargetPCA3 driver."""
    Hs = int(H_step)
    edges = np.asarray(rec_no["edges"], dtype=np.int64)
    min_origin = int(cycle_frames) + Hs
    in_fit, in_cal, in_val = list(fold_spec["inner"]["fit_cycles"]), list(fold_spec["inner"]["calibration_cycles"]), list(fold_spec["inner"]["validation_cycles"])
    fin_fit, fin_cal = list(fold_spec["final"]["fit_cycles"]), list(fold_spec["final"]["calibration_cycles"])
    s0, s1 = h6_c11b.WINDOWS["W_46"]

    # 1) Inner fit & hyperparam selection (eta_raw, eta_hub, kappa_prior) strictly on inner.val W46
    in_st = h6_c17._fit_chart_and_huber(rec_no, in_fit, cycle_frames)
    u_vec_in, _ = build_target_pca3_streams(
        n_frames=in_st["x"].shape[0], stim_targets=stim_targets, stim_starts=stim_starts,
        raw_to_kept=raw_to_kept, chart=in_st["chart"], H_step=Hs,
    )
    in_fo, _, in_fw = h6_c2.enumerate_guarded_origins(edges, in_fit, future_offset=2 * Hs, min_origin=min_origin)
    in_vo, in_vc, _ = h6_c2.enumerate_guarded_origins(edges, in_val, future_offset=6 * Hs, min_origin=min_origin)
    in_co, in_cc, _ = h6_c2.enumerate_guarded_origins(edges, in_cal, future_offset=6 * Hs, min_origin=min_origin)
    tgt_in_v = np.concatenate([in_st["x"][in_vo + j * Hs] for j in (4, 5, 6)], axis=1)

    def _sel_eta(state_key: str) -> tuple[dict[str, Any], float]:
        best = (math.inf, None, 0.05)
        for eta in h6_core.b1_core.ETA_GRID:
            m = _fit_target_var2_branch(state_arr=in_st[state_key], u_vec=u_vec_in, origins=in_fo, weights=in_fw, H_step=Hs, eta=float(eta))
            p = _roll_linear_custom_driver(A=m["A"], B=m["B"], G=m["G"], b=m["b"], state_arr=in_st[state_key], u_vec=u_vec_in, origins=in_vo, H_step=Hs, steps=6)
            if state_key == "s":
                p = p + h6_c18._huber_anchor_path(s0=in_st["s"][in_vo], o0=in_st["o"][in_vo], s_trajectory=p, threshold=in_st["huber"]["thr"], alpha=float(in_st["huber"]["alpha"]), H_step=Hs)
            mse = float(h6_c4._cycle_equal_mse(tgt_in_v, p[:, s0:s1], in_vc, in_val))
            if mse < best[0] - 1e-12:
                best = (mse, m, float(eta))
        assert best[1] is not None
        return best[1], best[2]

    in_raw, eta_raw = _sel_eta("x")
    in_hub, eta_hub = _sel_eta("s")

    # Inner alpha & kappa_prior
    p_raw_cal = _roll_linear_custom_driver(A=in_raw["A"], B=in_raw["B"], G=in_raw["G"], b=in_raw["b"], state_arr=in_st["x"], u_vec=u_vec_in, origins=in_co, H_step=Hs, steps=6)
    p_s_cal = _roll_linear_custom_driver(A=in_hub["A"], B=in_hub["B"], G=in_hub["G"], b=in_hub["b"], state_arr=in_st["s"], u_vec=u_vec_in, origins=in_co, H_step=Hs, steps=6)
    p_hub_cal = p_s_cal + h6_c18._huber_anchor_path(s0=in_st["s"][in_co], o0=in_st["o"][in_co], s_trajectory=p_s_cal, threshold=in_st["huber"]["thr"], alpha=float(in_st["huber"]["alpha"]), H_step=Hs)
    alpha_in, _ = h6_c17._select_alpha(p_raw_cal, p_hub_cal, in_st["x"], in_co, in_cc, in_cal, Hs)

    fit_o6_in, _, _ = h6_c2.enumerate_guarded_origins(edges, in_fit, future_offset=6 * Hs, min_origin=min_origin)
    pr_f = _roll_linear_custom_driver(A=in_raw["A"], B=in_raw["B"], G=in_raw["G"], b=in_raw["b"], state_arr=in_st["x"], u_vec=u_vec_in, origins=fit_o6_in, H_step=Hs, steps=6)
    ps_f = _roll_linear_custom_driver(A=in_hub["A"], B=in_hub["B"], G=in_hub["G"], b=in_hub["b"], state_arr=in_st["s"], u_vec=u_vec_in, origins=fit_o6_in, H_step=Hs, steps=6)
    ph_f = ps_f + h6_c18._huber_anchor_path(s0=in_st["s"][fit_o6_in], o0=in_st["o"][fit_o6_in], s_trajectory=ps_f, threshold=in_st["huber"]["thr"], alpha=float(in_st["huber"]["alpha"]), H_step=Hs)
    d_scale_in = float(np.mean(np.sum((pr_f[:, s0:s1] - ph_f[:, s0:s1]) ** 2, axis=1)))

    st_in = h6_c18._stream_origins(edges=edges, fit_cycles=in_fit, eval_origins=in_vo, n_frames=in_st["x"].shape[0], H_step=Hs)
    all_in = np.unique(np.concatenate((st_in, in_vo)))
    pr_ai = _roll_linear_custom_driver(A=in_raw["A"], B=in_raw["B"], G=in_raw["G"], b=in_raw["b"], state_arr=in_st["x"], u_vec=u_vec_in, origins=all_in, H_step=Hs, steps=6)
    ps_ai = _roll_linear_custom_driver(A=in_hub["A"], B=in_hub["B"], G=in_hub["G"], b=in_hub["b"], state_arr=in_st["s"], u_vec=u_vec_in, origins=all_in, H_step=Hs, steps=6)
    ph_ai = ps_ai + h6_c18._huber_anchor_path(s0=in_st["s"][all_in], o0=in_st["o"][all_in], s_trajectory=ps_ai, threshold=in_st["huber"]["thr"], alpha=float(in_st["huber"]["alpha"]), H_step=Hs)
    res_in = h6_c18._residual_cache(
        {"stream_origins": st_in, "stream_idx": np.searchsorted(all_in, st_in), "eval_idx": np.searchsorted(all_in, in_vo), "raw_all": pr_ai},
        ph_ai, in_st["x"], Hs,
    )
    best_kp = (math.inf, 16.0)
    for kp in (16.0, 4.0):
        du = h6_c18._dual_gate(residual=res_in, eval_origins=in_vo, alpha_pre=alpha_in, d_scale_alpha=d_scale_in, kappa_prior=kp, cycle_frames=cycle_frames, H_step=Hs)
        mv = float(h6_c4._cycle_equal_mse(tgt_in_v, du["pred_blend"][:, s0:s1], in_vc, in_val))
        if mv < best_kp[0] - 1e-12:
            best_kp = (mv, kp)
    kappa_sel = float(best_kp[1])

    # 2) Final fit & PlainEWMA rollout on tst_origins
    fin_st = h6_c17._fit_chart_and_huber(rec_no, fin_fit, cycle_frames)
    u_vec_fin, _ = build_target_pca3_streams(
        n_frames=fin_st["x"].shape[0], stim_targets=stim_targets, stim_starts=stim_starts,
        raw_to_kept=raw_to_kept, chart=fin_st["chart"], H_step=Hs,
    )
    fin_fo, _, fin_fw = h6_c2.enumerate_guarded_origins(edges, fin_fit, future_offset=2 * Hs, min_origin=min_origin)
    fin_co, fin_cc, _ = h6_c2.enumerate_guarded_origins(edges, fin_cal, future_offset=6 * Hs, min_origin=min_origin)
    fin_raw = _fit_target_var2_branch(state_arr=fin_st["x"], u_vec=u_vec_fin, origins=fin_fo, weights=fin_fw, H_step=Hs, eta=eta_raw)
    fin_hub = _fit_target_var2_branch(state_arr=fin_st["s"], u_vec=u_vec_fin, origins=fin_fo, weights=fin_fw, H_step=Hs, eta=eta_hub)

    p_rc = _roll_linear_custom_driver(A=fin_raw["A"], B=fin_raw["B"], G=fin_raw["G"], b=fin_raw["b"], state_arr=fin_st["x"], u_vec=u_vec_fin, origins=fin_co, H_step=Hs, steps=6)
    p_sc = _roll_linear_custom_driver(A=fin_hub["A"], B=fin_hub["B"], G=fin_hub["G"], b=fin_hub["b"], state_arr=fin_st["s"], u_vec=u_vec_fin, origins=fin_co, H_step=Hs, steps=6)
    p_hc = p_sc + h6_c18._huber_anchor_path(s0=fin_st["s"][fin_co], o0=fin_st["o"][fin_co], s_trajectory=p_sc, threshold=fin_st["huber"]["thr"], alpha=float(fin_st["huber"]["alpha"]), H_step=Hs)
    alpha_fin, _ = h6_c17._select_alpha(p_rc, p_hc, fin_st["x"], fin_co, fin_cc, fin_cal, Hs)

    fit_o6_f, _, _ = h6_c2.enumerate_guarded_origins(edges, fin_fit, future_offset=6 * Hs, min_origin=min_origin)
    pr_ff = _roll_linear_custom_driver(A=fin_raw["A"], B=fin_raw["B"], G=fin_raw["G"], b=fin_raw["b"], state_arr=fin_st["x"], u_vec=u_vec_fin, origins=fit_o6_f, H_step=Hs, steps=6)
    ps_ff = _roll_linear_custom_driver(A=fin_hub["A"], B=fin_hub["B"], G=fin_hub["G"], b=fin_hub["b"], state_arr=fin_st["s"], u_vec=u_vec_fin, origins=fit_o6_f, H_step=Hs, steps=6)
    ph_ff = ps_ff + h6_c18._huber_anchor_path(s0=fin_st["s"][fit_o6_f], o0=fin_st["o"][fit_o6_f], s_trajectory=ps_ff, threshold=fin_st["huber"]["thr"], alpha=float(fin_st["huber"]["alpha"]), H_step=Hs)
    d_scale_fin = float(np.mean(np.sum((pr_ff[:, s0:s1] - ph_ff[:, s0:s1]) ** 2, axis=1)))

    st_fin = h6_c18._stream_origins(edges=edges, fit_cycles=fin_fit, eval_origins=tst_origins, n_frames=fin_st["x"].shape[0], H_step=Hs)
    all_fin = np.unique(np.concatenate((st_fin, tst_origins)))
    pr_af = _roll_linear_custom_driver(A=fin_raw["A"], B=fin_raw["B"], G=fin_raw["G"], b=fin_raw["b"], state_arr=fin_st["x"], u_vec=u_vec_fin, origins=all_fin, H_step=Hs, steps=6)
    ps_af = _roll_linear_custom_driver(A=fin_hub["A"], B=fin_hub["B"], G=fin_hub["G"], b=fin_hub["b"], state_arr=fin_st["s"], u_vec=u_vec_fin, origins=all_fin, H_step=Hs, steps=6)
    ph_af = ps_af + h6_c18._huber_anchor_path(s0=fin_st["s"][all_fin], o0=fin_st["o"][all_fin], s_trajectory=ps_af, threshold=fin_st["huber"]["thr"], alpha=float(fin_st["huber"]["alpha"]), H_step=Hs)
    res_fin = h6_c18._residual_cache(
        {"stream_origins": st_fin, "stream_idx": np.searchsorted(all_fin, st_fin), "eval_idx": np.searchsorted(all_fin, tst_origins), "raw_all": pr_af},
        ph_af, fin_st["x"], Hs,
    )
    du_fin = h6_c18._dual_gate(residual=res_fin, eval_origins=tst_origins, alpha_pre=alpha_fin, d_scale_alpha=d_scale_fin, kappa_prior=kappa_sel, cycle_frames=cycle_frames, H_step=Hs)
    return np.asarray(du_fin["pred_blend"], dtype=np.float64)


def _run_iso_kernel_arm(
    *,
    rec_no: Mapping[str, Any],
    t17_no: Mapping[str, Any],
    stim_targets: np.ndarray,
    stim_starts: np.ndarray,
    raw_to_kept: Mapping[int, int],
    fold_spec: Mapping[str, Any],
    H_step: int,
    cycle_frames: int,
    tst_origins: np.ndarray,
    pred_no_tst: np.ndarray,
    shuffle_seed: int | None = None,
    past_only: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit 12-scalar isotropic target-directed kernel strictly on fit_cycles with inner.val lambda selection (or Zero)."""
    Hs = int(H_step)
    edges = np.asarray(rec_no["edges"], dtype=np.int64)
    min_origin = int(cycle_frames) + Hs
    in_fit, in_val = list(fold_spec["inner"]["fit_cycles"]), list(fold_spec["inner"]["validation_cycles"])
    fin_fit = list(fold_spec["final"]["fit_cycles"])
    sel = t17_no["selection"]

    # Inner replay of NoDriver on in_fit (for fitting theta) and in_val (for selecting lambda / NoOp)
    in_st = h6_c17._fit_chart_and_huber(rec_no, in_fit, cycle_frames)
    in_raw, in_hub = h6_c18._inner_fit_models(
        rec=rec_no, state=in_st, fit_cycles=in_fit, H_step=Hs, min_origin=min_origin,
        eta_raw=float(sel["eta_raw"]["selected_eta"]),
        eta_huber=float(sel["eta_huber_reconstructed_x"]["selected_eta"]),
    )
    in_fo6, _, _ = h6_c2.enumerate_guarded_origins(edges, in_fit, future_offset=6 * Hs, min_origin=min_origin)
    in_vo6, in_vc6, _ = h6_c2.enumerate_guarded_origins(edges, in_val, future_offset=6 * Hs, min_origin=min_origin)

    alpha_in = float(sel["alpha_inner_cal"])
    d_scale_in = h6_c17._fit_branch_disagreement_scale(in_raw, in_hub, in_st, rec_no, in_fit, Hs, min_origin, alpha_in)
    pr_if = h6_c18._roll_macro(branch=in_raw, state=in_st["x"], rec=rec_no, origins=in_fo6, H_step=Hs, steps=6)
    ps_if = h6_c18._roll_macro(branch=in_hub, state=in_st["s"], rec=rec_no, origins=in_fo6, H_step=Hs, steps=6)
    ph_if = ps_if + h6_c18._huber_anchor_path(s0=in_st["s"][in_fo6], o0=in_st["o"][in_fo6], s_trajectory=ps_if, threshold=in_st["huber"]["thr"], alpha=float(in_st["huber"]["alpha"]), H_step=Hs)
    pred_no_if = (1.0 - alpha_in) * pr_if + alpha_in * ph_if
    tgt_if = np.concatenate([in_st["x"][in_fo6 + (j + 1) * Hs] for j in range(6)], axis=1)
    res_if = tgt_if - pred_no_if

    cache_iv = h6_c18._prediction_cache(state=in_st, rec=rec_no, raw_branch=in_raw, hub_branch=in_hub, fit_cycles=in_fit, eval_origins=in_vo6, H_step=Hs, steps=6)
    res_iv = h6_c18._residual_cache(cache_iv, cache_iv["hub_all"], in_st["x"], Hs)
    pred_no_iv = np.asarray(h6_c18._dual_gate(
        residual=res_iv, eval_origins=in_vo6, alpha_pre=alpha_in, d_scale_alpha=d_scale_in,
        kappa_prior=float(sel["kappa_prior_plain_ewma"]), cycle_frames=cycle_frames, H_step=Hs,
    )["pred_blend"], dtype=np.float64)
    tgt_iv = np.concatenate([in_st["x"][in_vo6 + (j + 1) * Hs] for j in range(6)], axis=1)

    _, phi_in = build_target_pca3_streams(
        n_frames=in_st["x"].shape[0], stim_targets=stim_targets, stim_starts=stim_starts,
        raw_to_kept=raw_to_kept, chart=in_st["chart"], H_step=Hs, shuffle_seed=shuffle_seed,
    )
    # Select lambda (or None = Zero) minimizing cycle-equal full 6-step (18D) MSE on inner.val
    base_val_mse = float(h6_c4._cycle_equal_mse(tgt_iv, pred_no_iv, in_vc6, in_val))
    best_lam: float | None = None
    best_mse = base_val_mse
    for lam in sorted(ISO_LAMBDA_GRID, reverse=True):
        th = fit_isotropic_pulse_kernel(phi_iso=phi_in, origins=in_fo6, residuals_18d=res_if, H_step=Hs, lam=lam, past_only=past_only)
        adj_v = predict_isotropic_pulse_kernel(phi_iso=phi_in, origins=in_vo6, theta=th, H_step=Hs, past_only=past_only)
        mse = float(h6_c4._cycle_equal_mse(tgt_iv, pred_no_iv + adj_v, in_vc6, in_val))
        if mse < best_mse - 1e-12:
            best_mse = mse
            best_lam = float(lam)

    if best_lam is None:
        return pred_no_tst.copy(), {"selected_lambda": None, "active": False, "past_only": bool(past_only), "theta": [0.0] * (2 * N_ISO_BINS)}

    # Final refit of 12-scalar kernel strictly on final.fit
    fin_st = h6_c17._fit_chart_and_huber(rec_no, fin_fit, cycle_frames)
    fin_fo6, _, _ = h6_c2.enumerate_guarded_origins(edges, fin_fit, future_offset=6 * Hs, min_origin=min_origin)
    alpha_f = float(sel["alpha_final"])
    coeff = t17_no["linear_coefficients"]
    pr_ff = h6_c18._roll_macro(branch=coeff["raw"], state=fin_st["x"], rec=rec_no, origins=fin_fo6, H_step=Hs, steps=6)
    ps_ff = h6_c18._roll_macro(branch=coeff["huber_s"], state=fin_st["s"], rec=rec_no, origins=fin_fo6, H_step=Hs, steps=6)
    ph_ff = ps_ff + h6_c18._huber_anchor_path(s0=fin_st["s"][fin_fo6], o0=fin_st["o"][fin_fo6], s_trajectory=ps_ff, threshold=fin_st["huber"]["thr"], alpha=float(fin_st["huber"]["alpha"]), H_step=Hs)
    pred_no_ff = (1.0 - alpha_f) * pr_ff + alpha_f * ph_ff
    tgt_ff = np.concatenate([fin_st["x"][fin_fo6 + (j + 1) * Hs] for j in range(6)], axis=1)
    res_ff = tgt_ff - pred_no_ff

    _, phi_fin = build_target_pca3_streams(
        n_frames=fin_st["x"].shape[0], stim_targets=stim_targets, stim_starts=stim_starts,
        raw_to_kept=raw_to_kept, chart=fin_st["chart"], H_step=Hs, shuffle_seed=shuffle_seed,
    )
    th_fin = fit_isotropic_pulse_kernel(phi_iso=phi_fin, origins=fin_fo6, residuals_18d=res_ff, H_step=Hs, lam=best_lam, past_only=past_only)
    adj_tst = predict_isotropic_pulse_kernel(phi_iso=phi_fin, origins=tst_origins, theta=th_fin, H_step=Hs, past_only=past_only)
    return pred_no_tst + adj_tst, {"selected_lambda": best_lam, "active": True, "past_only": bool(past_only), "theta": th_fin.tolist()}


def _run_cohort(cohort_name: str) -> dict[str, Any]:
    _, c17_vp, _, _, _ = h6_c18._load_c17_sources("randi_top26_valid_pulse")
    if cohort_name == "randi_clean14":
        _, c17_no, _, _, _ = h6_c18._load_c17_sources("randi_clean14_none")
        record_ids = h6_c17._sort_ids([str(t["record_id"]) for t in c17_no["tasks"].values() if int(t.get("fold", -1)) == 2])
    else:
        c17_no = None
        record_ids = h6_c17._sort_ids([str(t["record_id"]) for t in c17_vp["tasks"].values() if int(t.get("fold", -1)) == 2])

    manifest = h6_c15.RANDI_LADDER_ROOT / "manifest.csv"
    with manifest.open("r", encoding="utf-8", newline="") as f:
        m_rows = {str(r["source_recording_id"]): r for r in csv.DictReader(f)}

    tasks: dict[str, Any] = {}
    for rid in record_ids:
        key = f"{rid}_fold_2"
        row = m_rows[rid]
        gp = Path(row["source_path"])
        if not gp.is_file():
            gp = h6_c15.EXPORTED_RANDI_DIR / f"{rid}_gcamp.txt"
        raw = np.loadtxt(gp, dtype=np.float64)
        st_p, ss_p = gp.with_name(f"{rid}_stim_neurons.txt"), gp.with_name(f"{rid}_stim_volume_i.txt")
        targets = np.atleast_1d(np.loadtxt(st_p, dtype=np.int64)) if st_p.is_file() else np.empty(0, dtype=np.int64)
        starts = np.atleast_1d(np.loadtxt(ss_p, dtype=np.int64)) if ss_p.is_file() else np.empty(0, dtype=np.int64)
        rate_hz = float(row["rate_hz"])

        rec_vp = h6_c15.build_causal_raw_randi_record(raw_gcamp=raw, stim_targets=targets, stim_starts=starts, sample_id=rid, rate_hz=rate_hz, opto_mode="valid_pulse")
        rec_no = h6_c15.build_causal_raw_randi_record(raw_gcamp=raw, stim_targets=targets, stim_starts=starts, sample_id=rid, rate_hz=rate_hz, opto_mode="none")
        Hs, cf, edges = int(rec_vp["H_step"]), int(rec_vp["cycle_frames"]), np.asarray(rec_vp["edges"], dtype=np.int64)

        prefix = raw[: int(edges[6])]
        pvalid = np.isfinite(prefix) & (prefix >= h6_c15.RANDI_VALID_MIN) & (prefix <= h6_c15.RANDI_VALID_MAX)
        kept_mask = pvalid.all(axis=0) & (np.std(np.where(pvalid, prefix, 0.0), axis=0) > 1e-6)
        raw_to_kept = {int(orig_c): idx for idx, orig_c in enumerate(np.flatnonzero(kept_mask).tolist())}

        fs = h6_c15.build_fold_spec(2, int(rec_vp["n_cycles"]))
        fin_fit, fin_tst = list(fs["final"]["fit_cycles"]), list(fs["final"]["test_cycles"])
        tst_o, tst_cids, _ = h6_c11b.enumerate_common_8h_origins_step(edges, fin_tst, Hs)

        # Replay ScalarPulse from C17 top26_valid_pulse
        def _replay_c17(rec_m: Mapping[str, Any], t17_m: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
            st_m = h6_c17._fit_chart_and_huber(rec_m, fin_fit, cf)
            sel_m = t17_m["selection"]
            cache = h6_c18._prediction_cache(
                state=st_m, rec=rec_m, raw_branch=t17_m["linear_coefficients"]["raw"],
                hub_branch=t17_m["linear_coefficients"]["huber_s"], fit_cycles=fin_fit,
                eval_origins=tst_o, H_step=Hs, steps=6,
            )
            res = h6_c18._residual_cache(cache, cache["hub_all"], np.asarray(st_m["x"]), Hs)
            dual = h6_c18._dual_gate(
                residual=res, eval_origins=tst_o, alpha_pre=float(sel_m["alpha_final"]),
                d_scale_alpha=float(sel_m["d_scale_alpha_final"]),
                kappa_prior=float(sel_m["kappa_prior_plain_ewma"]), cycle_frames=cf, H_step=Hs,
            )
            tgt = np.concatenate([np.asarray(st_m["x"])[tst_o + (j + 1) * Hs] for j in range(6)], axis=1)
            return np.asarray(dual["pred_blend"], dtype=np.float64), tgt

        pred_vp, tgt_18 = _replay_c17(rec_vp, c17_vp["tasks"][key])

        # For NoDriver: replay archived clean14_none if present, else fit C17 Linear_PlainEWMA on rec_no cleanly
        if c17_no is not None and key in c17_no["tasks"]:
            t17_no_task = c17_no["tasks"][key]
            pred_no, tgt_no = _replay_c17(rec_no, t17_no_task)
            np.testing.assert_allclose(tgt_18, tgt_no, rtol=1e-10, atol=1e-10)
        else:
            # Fit C17 symmetric linear NoDriver on rec_no (using exact h6_c17 logic)
            in_fit, in_cal, in_val = list(fs["inner"]["fit_cycles"]), list(fs["inner"]["calibration_cycles"]), list(fs["inner"]["validation_cycles"])
            fin_cal = list(fs["final"]["calibration_cycles"])
            min_o = cf + Hs
            in_s = h6_c17._fit_chart_and_huber(rec_no, in_fit, cf)
            in_r, er_s = h6_c17._select_branch_eta(branch_name="raw", state_arr=in_s["x"], state_key="x", state=in_s, rec=rec_no, fit_rng=in_fit, val_rng=in_val, H_step=Hs, cycle_frames=cf, min_origin=min_o)
            in_h, eh_s = h6_c17._select_branch_eta(branch_name="Huber", state_arr=in_s["s"], state_key="s", state=in_s, rec=rec_no, fit_rng=in_fit, val_rng=in_val, H_step=Hs, cycle_frames=cf, min_origin=min_o)
            in_p = h6_c17._select_inner_policies(rec=rec_no, in_state=in_s, in_raw=in_r, in_hub=in_h, in_fit=in_fit, in_cal=in_cal, in_val=in_val, H_step=Hs, cycle_frames=cf, min_origin=min_o)
            fin_s = h6_c17._fit_chart_and_huber(rec_no, fin_fit, cf)
            fo, _, fw = h6_c2.enumerate_guarded_origins(edges, fin_fit, future_offset=2 * Hs, min_origin=min_o)
            fd = h6_c11b.driver_features_step(np.asarray(rec_no["u_nom"]), fo, Hs, float(rec_no["first_frame"]), float(rec_no["half_period"]))
            fr = h6_c17._fit_linear_branch(fin_s["x"], fd, fo, fw, Hs, float(er_s["selected_eta"]))
            fh = h6_c17._fit_linear_branch(fin_s["s"], fd, fo, fw, Hs, float(eh_s["selected_eta"]))
            co, cc, _ = h6_c2.enumerate_guarded_origins(edges, fin_cal, future_offset=6 * Hs, min_origin=min_o)
            rc, hc = h6_c17._roll_pair(fr, fh, fin_s, rec_no, co, Hs, 6)
            af, _ = h6_c17._select_alpha(rc, hc, fin_s["x"], co, cc, fin_cal, Hs)
            dsf = h6_c17._fit_branch_disagreement_scale(fr, fh, fin_s, rec_no, fin_fit, Hs, min_o, af)
            t17_no_task = {
                "selection": {
                    "eta_raw": er_s, "eta_huber_reconstructed_x": eh_s,
                    "alpha_inner_cal": float(in_p["alpha_in_cal"]), "alpha_final": float(af),
                    "d_scale_alpha_final": float(dsf), "kappa_prior_plain_ewma": float(in_p["gate_cfg"]["kappa_prior"]),
                },
                "linear_coefficients": {
                    "raw": {"A_current": fr["A"], "B_lag": fr["B"], "G_driver": fr["G"], "intercept": fr["b"]},
                    "huber_s": {"A_current": fh["A"], "B_lag": fh["B"], "G_driver": fh["G"], "intercept": fh["b"]},
                },
            }
            pred_no, _ = _replay_c17(rec_no, t17_no_task)

        # Arm 3: TargetPCA3_VAR2
        pred_tvar2 = _run_target_var2_pipeline(
            rec_no=rec_no, stim_targets=targets, stim_starts=starts, raw_to_kept=raw_to_kept,
            fold_spec=fs, H_step=Hs, cycle_frames=cf, tst_origins=tst_o,
        )
        # Arm 4: TargetPCA3_IsoKernel (real target identity, schedule-conditioned)
        pred_iso, iso_meta = _run_iso_kernel_arm(
            rec_no=rec_no, t17_no=t17_no_task, stim_targets=targets, stim_starts=starts, raw_to_kept=raw_to_kept,
            fold_spec=fs, H_step=Hs, cycle_frames=cf, tst_origins=tst_o, pred_no_tst=pred_no, shuffle_seed=None, past_only=False,
        )
        # Arm 5: TargetPCA3_IsoKernel_PastOnly (strictly st <= origin, zero future schedule)
        pred_iso_past, iso_past_meta = _run_iso_kernel_arm(
            rec_no=rec_no, t17_no=t17_no_task, stim_targets=targets, stim_starts=starts, raw_to_kept=raw_to_kept,
            fold_spec=fs, H_step=Hs, cycle_frames=cf, tst_origins=tst_o, pred_no_tst=pred_no, shuffle_seed=None, past_only=True,
        )
        # Arm 6: TargetPCA3_ShuffledControl (same timestamps, deterministically shuffled neuron identities)
        shuf_seed = h6_core.derive_seed("C21-SHUF", rid, 2, 0, "iso", "perm") % (2**31 - 1)
        pred_shuf, shuf_meta = _run_iso_kernel_arm(
            rec_no=rec_no, t17_no=t17_no_task, stim_targets=targets, stim_starts=starts, raw_to_kept=raw_to_kept,
            fold_spec=fs, H_step=Hs, cycle_frames=cf, tst_origins=tst_o, pred_no_tst=pred_no, shuffle_seed=int(shuf_seed), past_only=False,
        )

        # Event-locked strata on tst_o
        valid_starts = np.asarray([int(st) for tg, st in zip(targets.tolist(), starts.tolist()) if 0 <= int(tg) < raw.shape[1] and 0 <= int(st) < raw.shape[0]], dtype=np.int64)
        kept_starts = np.asarray([int(st) for tg, st in zip(targets.tolist(), starts.tolist()) if int(tg) in raw_to_kept and 0 <= int(st) < raw.shape[0]], dtype=np.int64)
        u_nom = np.asarray(rec_vp["u_nom"], dtype=np.float64)
        strata_masks = {
            "all": np.ones(tst_o.size, dtype=bool),
            "pulse_onset_1H": np.array([bool(np.any((valid_starts >= o) & (valid_starts < o + Hs))) for o in tst_o], dtype=bool),
            "pulse_onset_1H_kept_target": np.array([bool(np.any((kept_starts >= o) & (kept_starts < o + Hs))) for o in tst_o], dtype=bool),
            "pulse_active_W46": np.array([bool(np.any(u_nom[o + 3 * Hs : o + 6 * Hs] > 0.0)) for o in tst_o], dtype=bool),
            "quiet_1H": np.array([bool(np.all(u_nom[max(0, o - Hs) : o + Hs] == 0.0)) for o in tst_o], dtype=bool),
        }
        arm_preds = {
            "NoDriver": pred_no,
            "ScalarPulse": pred_vp,
            "TargetPCA3_VAR2": pred_tvar2,
            "TargetPCA3_IsoKernel": pred_iso,
            "TargetPCA3_IsoKernel_PastOnly": pred_iso_past,
            "TargetPCA3_ShuffledControl": pred_shuf,
        }

        arm_strata: dict[str, Any] = {}
        for sname, mask in strata_masks.items():
            cnt = int(np.count_nonzero(mask))
            if cnt == 0:
                arm_strata[sname] = {"n_origins": 0}
                continue
            row_s: dict[str, Any] = {"n_origins": cnt, "arms": {}}
            for aname, apred in arm_preds.items():
                step_mse = {f"step_{j}": float(np.mean(np.sum((tgt_18[mask, 3*(j-1):3*j] - apred[mask, 3*(j-1):3*j]) ** 2, axis=1))) for j in range(1, 7)}
                w46_mse = float(np.mean(np.sum((tgt_18[mask, 9:18] - apred[mask, 9:18]) ** 2, axis=1)))
                full6_mse = float(np.mean(np.sum((tgt_18[mask] - apred[mask]) ** 2, axis=1)))
                row_s["arms"][aname] = {"W_46_mse": w46_mse, "full6_mse": full6_mse, "steps": step_mse}
            arm_strata[sname] = row_s

        # Also store exact cycle-equal W_46 score on full test set
        ce_w46 = {
            aname: h6_c8.score_deterministic_windows(pred_24=apred, tgt_24=tgt_18, cids=tst_cids, cycle_range=fin_tst, win_names=("W_46",))["W_46"]["cycle_equal_summary"]
            for aname, apred in arm_preds.items()
        }
        tasks[key] = {
            "record_id": rid,
            "iso_meta": iso_meta,
            "iso_past_meta": iso_past_meta,
            "shuf_meta": shuf_meta,
            "cycle_equal_W46": ce_w46,
            "strata": arm_strata,
        }
        gc.collect()

    # Aggregate contrasts across records
    summary: dict[str, Any] = {"n_records": len(tasks)}
    pairs = (
        ("TargetPCA3_IsoKernel", "NoDriver"),
        ("TargetPCA3_IsoKernel", "ScalarPulse"),
        ("TargetPCA3_IsoKernel", "TargetPCA3_ShuffledControl"),
        ("TargetPCA3_IsoKernel_PastOnly", "NoDriver"),
        ("ScalarPulse", "NoDriver"),
        ("TargetPCA3_VAR2", "NoDriver"),
        ("TargetPCA3_VAR2", "ScalarPulse"),
        ("TargetPCA3_ShuffledControl", "NoDriver"),
    )
    summary["iso_active_count"] = int(sum(1 for t in tasks.values() if t["iso_meta"]["active"]))
    summary["iso_past_active_count"] = int(sum(1 for t in tasks.values() if t["iso_past_meta"]["active"]))
    summary["shuf_active_count"] = int(sum(1 for t in tasks.values() if t["shuf_meta"]["active"]))
    summary["cycle_equal_W46_contrasts"] = {}
    for lhs, rhs in pairs:
        deltas = np.asarray([t["cycle_equal_W46"][lhs]["trace_S_E"] - t["cycle_equal_W46"][rhs]["trace_S_E"] for t in tasks.values()])
        bases = np.asarray([t["cycle_equal_W46"][rhs]["trace_S_E"] for t in tasks.values()])
        dd = np.asarray([t["cycle_equal_W46"][lhs]["trace_D_mean"] - t["cycle_equal_W46"][rhs]["trace_D_mean"] for t in tasks.values()])
        dc = np.asarray([t["cycle_equal_W46"][lhs]["trace_centered"] - t["cycle_equal_W46"][rhs]["trace_centered"] for t in tasks.values()])
        summary["cycle_equal_W46_contrasts"][f"{lhs}__minus__{rhs}"] = {
            "mean_delta": float(np.mean(deltas)), "med_delta": float(np.median(deltas)),
            "mean_rel_pct": float(100.0 * np.mean(deltas / np.maximum(bases, 1e-12))),
            "mean_D": float(np.mean(dd)), "mean_cen": float(np.mean(dc)),
            "wins": int(np.count_nonzero(deltas < -1e-8)),
            "ties": int(np.count_nonzero(np.abs(deltas) <= 1e-8)),
            "losses": int(np.count_nonzero(deltas > 1e-8)),
        }

    summary["strata_contrasts"] = {}
    for sname in ("all", "pulse_onset_1H_kept_target", "pulse_active_W46", "quiet_1H"):
        valid = [t["strata"][sname] for t in tasks.values() if t["strata"][sname]["n_origins"] > 0]
        s_out: dict[str, Any] = {}
        for lhs, rhs in pairs:
            step_c = {}
            for j in range(1, 7):
                sk = f"step_{j}"
                d = np.asarray([v["arms"][lhs]["steps"][sk] - v["arms"][rhs]["steps"][sk] for v in valid])
                b = np.asarray([v["arms"][rhs]["steps"][sk] for v in valid])
                step_c[sk] = {
                    "mean_delta": float(np.mean(d)), "med_delta": float(np.median(d)),
                    "mean_rel_pct": float(100.0 * np.mean(d / np.maximum(b, 1e-12))),
                    "wins": int(np.count_nonzero(d < -1e-8)), "ties": int(np.count_nonzero(np.abs(d) <= 1e-8)), "losses": int(np.count_nonzero(d > 1e-8)),
                }
            dw = np.asarray([v["arms"][lhs]["W_46_mse"] - v["arms"][rhs]["W_46_mse"] for v in valid])
            bw = np.asarray([v["arms"][rhs]["W_46_mse"] for v in valid])
            df = np.asarray([v["arms"][lhs]["full6_mse"] - v["arms"][rhs]["full6_mse"] for v in valid])
            bf = np.asarray([v["arms"][rhs]["full6_mse"] for v in valid])
            s_out[f"{lhs}__minus__{rhs}"] = {
                "W_46": {"mean_delta": float(np.mean(dw)), "med_delta": float(np.median(dw)), "mean_rel_pct": float(100.0 * np.mean(dw / np.maximum(bw, 1e-12))), "wins": int(np.count_nonzero(dw < -1e-8)), "ties": int(np.count_nonzero(np.abs(dw) <= 1e-8)), "losses": int(np.count_nonzero(dw > 1e-8))},
                "full6": {"mean_delta": float(np.mean(df)), "med_delta": float(np.median(df)), "mean_rel_pct": float(100.0 * np.mean(df / np.maximum(bf, 1e-12))), "wins": int(np.count_nonzero(df < -1e-8)), "ties": int(np.count_nonzero(np.abs(df) <= 1e-8)), "losses": int(np.count_nonzero(df > 1e-8))},
                "steps": step_c,
            }
        summary["strata_contrasts"][sname] = s_out
    return {
        "schema": "omp.toyoshima.rollout_h6_c21_target_aware_opto_group.v1",
        "status": "complete",
        "cohort": cohort_name,
        "protocol_lock": frozen_protocol_descriptor(),
        "summary": summary,
        "tasks": tasks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", nargs="+", choices=("all", "randi_clean14", "randi_top26"), default=("all",))
    args = parser.parse_args()
    cohorts = ("randi_clean14", "randi_top26") if "all" in args.cohort else tuple(args.cohort)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    index_groups: dict[str, Any] = {}
    for cid in cohorts:
        t0 = time.time()
        print(f"[C21] running cohort={cid} ...", flush=True)
        payload = _run_cohort(cid)
        out_p = OUTPUT_DIR / f"c21_{cid}.json"
        h6_c18._write_json_atomic(out_p, payload)
        index_groups[cid] = {"status": payload["status"], "output_path": str(out_p.relative_to(ROUND_DIR)), "sha256": h6_core.sha256_file(out_p), "summary": payload["summary"]}
        h6_c18._write_json_atomic(INDEX_PATH, {
            "schema": "omp.toyoshima.rollout_h6_c21_target_aware_opto_index.v1",
            "status": "complete" if set(index_groups) == {"randi_clean14", "randi_top26"} else "partial",
            "protocol_lock": frozen_protocol_descriptor(),
            "cohorts": index_groups,
        })
        print(f"[C21] done cohort={cid} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
