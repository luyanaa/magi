"""H6-C3-EXPLICIT-SLOW-BASELINE-ABLATION: Clean paired ablation of explicit past-cycle baseline state m_t.

Within each RRR supervision level (0 = full 18D path residual R_{1:6}, 1 = late 9D residual R_{4:6}),
fit ONE shared projection W on standardized U_t (from guarded orig_fit6, u >= L_r + H) and compare:
  - Core:      (x_t, q_t),       where q_t = U_t W
  - Augmented: (x_t, q_t, m_t),  where m_t = b_t W, b_t = (1/L_r) sum_{l=1}^{L_r} U_{t-l}

Both arms share the exact same frozen PCA chart, guarded training/calibration/test origins,
D222 residual baseline, RRR encoder W, VAR(2) eta regularization, 1-step & C1 scalar kappa
covariance calibration, and matched/full-Y guarded direct W_{4:6} reference heads.
Complete operators for all 10 tasks are saved to `c3_models/record_{rid}_fold_{fold}_c3_operators.npz`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.toyoshima_rollout_h6_round import (
    h6_c0_driver_basis_card as h6_c0,
    h6_c1_multistep_calibration_card as h6_c1,
    h6_c2_late_target_baseline_card as h6_c2,
    h6_core,
    h6_direct_6h_card as h6_dir,
    h6_late_path_replication_card as h6_late,
    h6_slow_subspace_card as h6_slow,
)


ROUND_DIR = Path(__file__).resolve().parent
C3_MODELS_DIR = ROUND_DIR / "c3_models"
DEFAULT_OUTPUT_PATH = ROUND_DIR / "c3_slow_baseline_ablation_results.json"

WINDOWS = h6_late.WINDOWS
ARM_ORDER = ("C3_0_core", "C3_0_aug", "C3_1_core", "C3_1_aug")
ARM_SPECS: dict[str, dict[str, Any]] = {
    "C3_0_core": {"target_mode": "18D_full", "include_m": False, "pair_tag": "18D_full"},
    "C3_0_aug": {"target_mode": "18D_full", "include_m": True, "pair_tag": "18D_full"},
    "C3_1_core": {"target_mode": "9D_late", "include_m": False, "pair_tag": "9D_late"},
    "C3_1_aug": {"target_mode": "9D_late", "include_m": True, "pair_tag": "9D_late"},
}
DIRECT_GUARDED_Y_HEADS = ("Arm4_fullY_lagY_D222_guarded", "Arm4_fullY_lagY_b_D222")


def _build_u_and_baselines_with_scaler(
    *,
    y: np.ndarray,
    chart: h6_core.b1_core.PCAChart,
    orig_fit6: np.ndarray,
    w_norm6: np.ndarray,
    cycle_frames: int,
) -> dict[str, Any]:
    """Compute x, orthogonal-complement scaler U, strictly past 1-cycle b_U, and b_Y."""
    x_arr = chart.transform(y)
    y_perp = h6_slow.compute_orthogonal_complement(y, chart)
    scaler_u = h6_core.b1_core.WeightedScaler.fit(y_perp[orig_fit6], w_norm6, "variance")
    u_all = scaler_u.transform(y_perp)
    b_u = h6_c2.compute_strictly_past_cycle_baseline(u_all, cycle_frames)
    b_y = h6_c2.compute_strictly_past_cycle_baseline(y, cycle_frames)
    return {
        "x": x_arr,
        "u_all": u_all,
        "b_u": b_u,
        "b_y": b_y,
        "scaler_u_mean": np.asarray(scaler_u.mean, dtype=np.float64),
        "scaler_u_scale": np.asarray(scaler_u.scale, dtype=np.float64),
    }


def _fit_shared_pair_trajectories(
    *,
    bases: Mapping[str, Any],
    orig_fit6: np.ndarray,
    w_norm6: np.ndarray,
    r_tgt: np.ndarray,
    lam_sub: float,
    ds_sel: int,
    cycle_frames: int,
) -> dict[str, Any]:
    """Fit ONE shared projection W on standardized U[orig_fit6] and return (W, q, m, state_core, state_aug)."""
    u_all = bases["u_all"]
    b_u = bases["b_u"]
    u_in = u_all[orig_fit6]
    if not np.isfinite(u_in).all():
        raise h6_core.H6Failure("nonfinite RRR input in C3 pair", "nonfinite_input")
    w_raw, _, _ = h6_slow._weighted_rrr_projection(u_in, r_tgt, w_norm6, float(lam_sub), int(ds_sel))
    sd_proj = np.maximum(np.std(u_in @ w_raw, axis=0, ddof=0), 1e-8)
    w_proj = w_raw / sd_proj[None, :]
    q_arr = u_all @ w_proj
    m_arr = b_u @ w_proj
    if not np.isfinite(m_arr[cycle_frames:]).all():
        raise h6_core.H6Failure("nonfinite m_arr in valid cycle region", "nonfinite_input")

    x_arr = bases["x"]
    return {
        "W": w_proj,
        "q": q_arr,
        "m": m_arr,
        "state_core": np.column_stack((x_arr, q_arr)),
        "state_aug": np.column_stack((x_arr, q_arr, m_arr)),
    }


def _build_c3_direct_stage_features(
    *,
    bases: Mapping[str, Any],
    arm_states: Mapping[str, np.ndarray],
    y: np.ndarray,
    u_nom: np.ndarray,
    edges: np.ndarray,
    first_frame: float,
    half_period: float,
    ranges: Sequence[Sequence[int]],
    min_origin: int,
) -> dict[str, Any]:
    """Build guarded direct W_46 features for Arm4_fullY_lagY_D222_guarded, _b_D222, and matched C3 heads."""
    orig_parts, cid_parts, counts = [], [], []
    for cr in ranges:
        orig_c, cids_c, _ = h6_c2.enumerate_guarded_origins(
            edges, cr, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin
        )
        orig_parts.append(orig_c)
        cid_parts.append(cids_c)
        counts.append(int(orig_c.size))
    orig = np.concatenate(orig_parts)
    cids = np.concatenate(cid_parts)
    offs = np.cumsum([0] + counts)
    sls = [slice(int(offs[i]), int(offs[i + 1])) for i in range(len(counts))]

    d222 = h6_c0.build_driver_step6(u_nom, orig, first_frame, half_period)
    x_arr = bases["x"]
    tgt_w46 = np.concatenate([x_arr[orig + j * h6_core.H] for j in (4, 5, 6)], axis=1)
    b_y = bases["b_y"]

    inputs: dict[str, np.ndarray] = {
        "Arm4_fullY_lagY_D222_guarded": np.column_stack((y[orig], y[orig - h6_core.H], d222)),
        "Arm4_fullY_lagY_b_D222": np.column_stack((y[orig], y[orig - h6_core.H], b_y[orig], b_y[orig - h6_core.H], d222)),
    }
    for arm, st in arm_states.items():
        inputs[f"matched_{arm}_D222"] = np.column_stack((st[orig], st[orig - h6_core.H], d222))

    for name, mat in inputs.items():
        if not np.isfinite(mat).all():
            raise h6_core.H6Failure(f"nonfinite features in C3 direct head {name}", "nonfinite_input")

    return {
        "origins": orig,
        "cycle_ids": cids,
        "slices": sls,
        "target": tgt_w46,
        "inputs": inputs,
    }


def _fit_and_eval_c3_direct_heads(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    edges: np.ndarray,
    first_frame: float,
    half_period: float,
    fold_spec: Mapping[str, Any],
    bases_fin: Mapping[str, Any],
    fin_arm_states: Mapping[str, np.ndarray],
    fin_tst_rng: Sequence[int],
    test_origins: np.ndarray,
    test_cids: np.ndarray,
    tgt_test_w46: np.ndarray,
    d222_test: np.ndarray,
    lam_sub: float,
    ds_sel: int,
    cycle_frames: int,
    min_origin: int,
    record_id: str,
    fold: int,
) -> dict[str, Any]:
    """Fit inner-selected direct W_46 baselines on identical guarded support u >= L_r + H."""
    in_fit_rng = list(fold_spec["inner"]["fit_cycles"])
    in_cal_rng = list(fold_spec["inner"]["calibration_cycles"])
    in_val_rng = list(fold_spec["inner"]["validation_cycles"])
    fin_fit_rng = list(fold_spec["final"]["fit_cycles"])
    fin_cal_rng = list(fold_spec["final"]["calibration_cycles"])

    in_fit_slice = slice(int(edges[0]), int(edges[in_fit_rng[1]]))
    chart_in = h6_core.b1_core.PCAChart.fit(y[in_fit_slice])
    orig_in_fit6, _, w_in_fit6 = h6_c2.enumerate_guarded_origins(
        edges, in_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin
    )
    bases_in = _build_u_and_baselines_with_scaler(
        y=y, chart=chart_in, orig_fit6=orig_in_fit6, w_norm6=w_in_fit6, cycle_frames=cycle_frames
    )
    r18_in, r9_in = h6_c2._fit_d222_residuals(
        x_arr=bases_in["x"],
        u_nom=u_nom,
        orig_fit6=orig_in_fit6,
        w_norm6=w_in_fit6,
        first_frame=first_frame,
        half_period=half_period,
    )
    in_pair0 = _fit_shared_pair_trajectories(
        bases=bases_in, orig_fit6=orig_in_fit6, w_norm6=w_in_fit6, r_tgt=r18_in, lam_sub=lam_sub, ds_sel=ds_sel, cycle_frames=cycle_frames
    )
    in_pair1 = _fit_shared_pair_trajectories(
        bases=bases_in, orig_fit6=orig_in_fit6, w_norm6=w_in_fit6, r_tgt=r9_in, lam_sub=lam_sub, ds_sel=ds_sel, cycle_frames=cycle_frames
    )
    in_arm_states = {
        "C3_0_core": in_pair0["state_core"],
        "C3_0_aug": in_pair0["state_aug"],
        "C3_1_core": in_pair1["state_core"],
        "C3_1_aug": in_pair1["state_aug"],
    }

    in_stage = _build_c3_direct_stage_features(
        bases=bases_in,
        arm_states=in_arm_states,
        y=y,
        u_nom=u_nom,
        edges=edges,
        first_frame=first_frame,
        half_period=half_period,
        ranges=(in_fit_rng, in_cal_rng, in_val_rng),
        min_origin=min_origin,
    )
    fin_stage = _build_c3_direct_stage_features(
        bases=bases_fin,
        arm_states=fin_arm_states,
        y=y,
        u_nom=u_nom,
        edges=edges,
        first_frame=first_frame,
        half_period=half_period,
        ranges=(fin_fit_rng, fin_cal_rng),
        min_origin=min_origin,
    )

    test_inputs: dict[str, np.ndarray] = {
        "Arm4_fullY_lagY_D222_guarded": np.column_stack((y[test_origins], y[test_origins - h6_core.H], d222_test)),
        "Arm4_fullY_lagY_b_D222": np.column_stack(
            (y[test_origins], y[test_origins - h6_core.H], bases_fin["b_y"][test_origins], bases_fin["b_y"][test_origins - h6_core.H], d222_test)
        ),
    }
    for arm, st in fin_arm_states.items():
        test_inputs[f"matched_{arm}_D222"] = np.column_stack((st[test_origins], st[test_origins - h6_core.H], d222_test))

    in_fit_sl, in_cal_sl, in_val_sl = in_stage["slices"]
    w_in = h6_core.b1_pipeline.cycle_balanced_weights(in_stage["cycle_ids"][in_fit_sl], in_fit_rng)
    fin_fit_sl, fin_cal_sl = fin_stage["slices"]
    w_fin = h6_core.b1_pipeline.cycle_balanced_weights(fin_stage["cycle_ids"][fin_fit_sl], fin_fit_rng)

    head_names = list(DIRECT_GUARDED_Y_HEADS) + [f"matched_{arm}_D222" for arm in ARM_ORDER]
    out: dict[str, Any] = {}
    for hname in head_names:
        x_in_mat = in_stage["inputs"][hname]
        best_r: tuple[tuple[float, float], dict[str, Any]] | None = None
        for reg in h6_dir.RIDGE_LAMBDA_GRID:
            try:
                m_in = h6_core.b1_core.fit_gaussian_ridge(x_in_mat[in_fit_sl], in_stage["target"][in_fit_sl], w_in, float(reg))
                t_in, cal_nll_in = h6_slow._select_temp_cov(
                    in_stage["target"][in_cal_sl],
                    m_in.predict(x_in_mat[in_cal_sl]),
                    m_in.covariance,
                    in_stage["cycle_ids"][in_cal_sl],
                    in_cal_rng,
                    f"{hname} inner T",
                )
                val_nll = h6_core.b1_pipeline._cycle_equal_mean(
                    -m_in.logpdf(x_in_mat[in_val_sl], in_stage["target"][in_val_sl], t_in),
                    in_stage["cycle_ids"][in_val_sl],
                    in_val_rng,
                )
                key = (val_nll, -float(reg))
                if best_r is None or key < best_r[0]:
                    best_r = (
                        key,
                        {
                            "lambda": float(reg),
                            "T_inner": float(t_in),
                            "inner_cal_nll": float(cal_nll_in),
                            "inner_val_nll": float(val_nll),
                        },
                    )
            except h6_core.b1_core.NumericalFailure:
                continue
        if best_r is None:
            raise h6_core.H6Failure(f"no valid Ridge candidate for {hname} in {record_id}_fold_{fold}", "no_valid_candidate")
        sel_r = best_r[1]

        x_fin_mat = fin_stage["inputs"][hname]
        m_fin = h6_core.b1_core.fit_gaussian_ridge(x_fin_mat[fin_fit_sl], fin_stage["target"][fin_fit_sl], w_fin, float(sel_r["lambda"]))
        t_fin, cal_nll_fin = h6_slow._select_temp_cov(
            fin_stage["target"][fin_cal_sl],
            m_fin.predict(x_fin_mat[fin_cal_sl]),
            m_fin.covariance,
            fin_stage["cycle_ids"][fin_cal_sl],
            fin_cal_rng,
            f"{hname} final T",
        )
        boundary = bool(t_fin == h6_late.TEMPERATURE_GRID[0] or t_fin == h6_late.TEMPERATURE_GRID[-1])
        tst_pred_9 = m_fin.predict(test_inputs[hname])
        tst_cov_9 = h6_core.b1_core._require_spd(t_fin * m_fin.covariance, f"{hname} final cov9")
        # Use shared seed tag for Arm4_fullY_lagY_b_D222 and matched_C2_* where applicable
        seed_tag = hname.replace("C3_0_aug", "C2_00").replace("C3_1_aug", "C2_10")
        res_w46, _ = h6_late._evaluate_window_gaussian(
            targets=tgt_test_w46,
            means=tst_pred_9,
            cov=tst_cov_9,
            origins=test_origins,
            cycle_ids=test_cids,
            cycle_range=fin_tst_rng,
            record_id=record_id,
            fold=fold,
            model_tag=seed_tag,
            window_tag="W_46",
        )
        out[hname] = {
            "config": {
                **sel_r,
                "input_dim": int(x_fin_mat.shape[1]),
                "T_final": float(t_fin),
                "final_cal_nll": float(cal_nll_fin),
                "temperature_at_boundary": boundary,
            },
            "W_46": res_w46,
        }
    return out


def _evaluate_c3_var2_arm(
    *,
    arm: str,
    spec: Mapping[str, Any],
    state_arr: np.ndarray,
    u_nom: np.ndarray,
    first_frame: float,
    half_period: float,
    orig_fit1: np.ndarray,
    w_norm1: np.ndarray,
    orig_cal1: np.ndarray,
    cids_cal1: np.ndarray,
    orig_cal6: np.ndarray,
    cids_cal6: np.ndarray,
    fin_cal_rng: Sequence[int],
    fin_tst_rng: Sequence[int],
    x_fin: np.ndarray,
    tgt_cal_w46: np.ndarray,
    test_origins: np.ndarray,
    test_cids: np.ndarray,
    targets_by_win: Mapping[str, np.ndarray],
    eta_sel: float,
    record_id: str,
    fold: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit VAR(2) for one C3 arm, run 1-step + C1 calibration, evaluate all windows, and return (summary, operators)."""
    state_dim = int(state_arr.shape[1])
    drv_fit1 = h6_core.b1_pipeline.driver_features(u_nom, orig_fit1, h6_core.H, first_frame, half_period)
    inp_fit1 = np.column_stack((state_arr[orig_fit1], state_arr[orig_fit1 - h6_core.H], drv_fit1))
    tgt_fit1 = state_arr[orig_fit1 + h6_core.H]
    if not np.isfinite(inp_fit1).all() or not np.isfinite(tgt_fit1).all():
        raise h6_core.H6Failure(f"nonfinite VAR(2) training inputs in {record_id}_fold_{fold} {arm}", "nonfinite_input")

    model = h6_core.b1_core.fit_conditional_gmm(inp_fit1, tgt_fit1, w_norm1, components=1, eta=float(eta_sel))
    A_d, B_d, G_d, b_d, Q_unit, rho_d = h6_slow.extract_k1_generic_affine(model, state_dim, 1.0)

    drv_cal1 = h6_core.b1_pipeline.driver_features(u_nom, orig_cal1, h6_core.H, first_frame, half_period)
    mu1_cal_x = (
        b_d[None, :]
        + state_arr[orig_cal1] @ A_d.T
        + state_arr[orig_cal1 - h6_core.H] @ B_d.T
        + drv_cal1 @ G_d.T
    )[:, :3]
    t_1step, cal_1step_nll = h6_slow._select_temp_cov(
        x_fin[orig_cal1 + h6_core.H],
        mu1_cal_x,
        Q_unit[:3, :3],
        cids_cal1,
        fin_cal_rng,
        f"{arm}_1step",
    )
    q_1step = h6_core.b1_core._require_spd(float(t_1step) * Q_unit, f"{arm} Q_1step")

    idx_24 = h6_late._x_idx_steps(state_dim, h6_late.STRESS_STEPS)
    _, cov_full8_1step = h6_late.propagate_var2_k_step_generic(
        A_d,
        B_d,
        q_1step,
        np.zeros(state_dim, dtype=np.float64),
        np.zeros(state_dim, dtype=np.float64),
        np.zeros((h6_late.STRESS_STEPS, state_dim), dtype=np.float64),
        h6_late.STRESS_STEPS,
    )
    cov24_1step = h6_core.b1_core._require_spd(cov_full8_1step[np.ix_(idx_24, idx_24)], f"{arm} cov24_1step")

    mu_cal18 = h6_c1._propagate_k_step_x_means(
        A_d=A_d,
        B_d=B_d,
        G_d=G_d,
        b_d=b_d,
        state_all=state_arr,
        u_nom=u_nom,
        origins=orig_cal6,
        first_frame=first_frame,
        half_period=half_period,
        steps=h6_core.MACRO_STEPS,
    )
    mu_cal_w46 = mu_cal18[:, 9:18]
    cov9_cal_1step = cov24_1step[9:18, 9:18]
    nll_cal_k1 = h6_c1._eval_cal_nll(tgt_cal_w46, mu_cal_w46, cov9_cal_1step, cids_cal6, fin_cal_rng)
    kappa, nll_cal_c1 = h6_slow._select_temp_cov(
        tgt_cal_w46, mu_cal_w46, cov9_cal_1step, cids_cal6, fin_cal_rng, f"{arm}_C1_kappa"
    )
    q_c1 = h6_core.b1_core._require_spd(float(kappa) * q_1step, f"{arm} Q_c1")
    _, cov_full8_c1 = h6_late.propagate_var2_k_step_generic(
        A_d,
        B_d,
        q_c1,
        np.zeros(state_dim, dtype=np.float64),
        np.zeros(state_dim, dtype=np.float64),
        np.zeros((h6_late.STRESS_STEPS, state_dim), dtype=np.float64),
        h6_late.STRESS_STEPS,
    )
    cov24_c1 = h6_core.b1_core._require_spd(cov_full8_c1[np.ix_(idx_24, idx_24)], f"{arm} cov24_c1")
    scale_diff = float(np.max(np.abs(cov24_c1 - float(kappa) * cov24_1step)))
    if scale_diff > 1e-11:
        raise h6_core.H6Failure(f"C3 covariance scale mismatch {scale_diff} in {arm}", "cov_scale_error")

    mu_tst24 = h6_c1._propagate_k_step_x_means(
        A_d=A_d,
        B_d=B_d,
        G_d=G_d,
        b_d=b_d,
        state_all=state_arr,
        u_nom=u_nom,
        origins=test_origins,
        first_frame=first_frame,
        half_period=half_period,
        steps=h6_late.STRESS_STEPS,
    )

    # Match C2_00 / C2_10 RNG tags on augmented arms so replay & comparison align identically
    seed_tag = "C2_00" if arm == "C3_0_aug" else ("C2_10" if arm == "C3_1_aug" else arm)
    windows_c1: dict[str, Any] = {}
    windows_1step: dict[str, Any] = {}
    for w, (s0, s1) in WINDOWS.items():
        res_c1, _ = h6_late._evaluate_window_gaussian(
            targets=targets_by_win[w],
            means=mu_tst24[:, s0:s1],
            cov=h6_core.b1_core._require_spd(cov24_c1[s0:s1, s0:s1], f"{arm} c1 {w}"),
            origins=test_origins,
            cycle_ids=test_cids,
            cycle_range=fin_tst_rng,
            record_id=record_id,
            fold=fold,
            model_tag=seed_tag,
            window_tag=w,
        )
        res_1s, _ = h6_late._evaluate_window_gaussian(
            targets=targets_by_win[w],
            means=mu_tst24[:, s0:s1],
            cov=h6_core.b1_core._require_spd(cov24_1step[s0:s1, s0:s1], f"{arm} 1step {w}"),
            origins=test_origins,
            cycle_ids=test_cids,
            cycle_range=fin_tst_rng,
            record_id=record_id,
            fold=fold,
            model_tag=seed_tag,
            window_tag=w,
        )
        windows_c1[w] = res_c1
        windows_1step[w] = res_1s

    arm_summary = {
        "config": {
            "target_mode": spec["target_mode"],
            "include_m": bool(spec["include_m"]),
            "state_form": "(x, q, m)" if spec["include_m"] else "(x, q)",
            "state_dim": state_dim,
            "spectral_radius_final": float(rho_d),
            "T_1step": float(t_1step),
            "cal_1step_nll": float(cal_1step_nll),
            "kappa": float(kappa),
            "T_effective": float(kappa) * float(t_1step),
            "cal_w46_nll_kappa1": float(nll_cal_k1),
            "cal_w46_nll_c1": float(nll_cal_c1),
            "kappa_at_boundary": bool(kappa == h6_late.TEMPERATURE_GRID[0] or kappa == h6_late.TEMPERATURE_GRID[-1]),
            "max_cov_scale_diff": scale_diff,
        },
        "windows_c1": windows_c1,
        "windows_1step": windows_1step,
    }
    arm_ops = {
        f"{arm}_A": np.asarray(A_d, dtype=np.float64),
        f"{arm}_B": np.asarray(B_d, dtype=np.float64),
        f"{arm}_G": np.asarray(G_d, dtype=np.float64),
        f"{arm}_b": np.asarray(b_d, dtype=np.float64),
        f"{arm}_Q_unit": np.asarray(Q_unit, dtype=np.float64),
        f"{arm}_Q_1step": np.asarray(q_1step, dtype=np.float64),
        f"{arm}_Q_c1": np.asarray(q_c1, dtype=np.float64),
        f"{arm}_T_1step": np.array([float(t_1step)], dtype=np.float64),
        f"{arm}_kappa": np.array([float(kappa)], dtype=np.float64),
        f"{arm}_rho": np.array([float(rho_d)], dtype=np.float64),
    }
    return arm_summary, arm_ops


def evaluate_c3_task(
    *,
    rec: Mapping[str, Any],
    b1_proto: Mapping[str, Any],
    prev_task: Mapping[str, Any],
    c0_task: Mapping[str, Any],
    c1_task: Mapping[str, Any],
    c2_task: Mapping[str, Any],
    fold: int,
    models_dir: Path = C3_MODELS_DIR,
) -> dict[str, Any]:
    """Run paired (x, q) vs (x, q, m) ablation and save complete operator archive for one task."""
    record_id = rec["record_id"]
    y, u_nom, edges = rec["y"], rec["u_nom"], rec["edges"]
    first_frame, half_period = rec["first_frame"], rec["half_period"]
    cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
    min_origin = cycle_frames + h6_core.H

    archive_meta = prev_task["operator_archive"]
    npz_path = h6_core.ROOT / archive_meta["path"]
    actual_sha = h6_core.sha256_file(npz_path)
    if actual_sha != archive_meta["sha256"]:
        raise h6_core.H6Failure(f"frozen archive sha mismatch in {record_id}_fold_{fold}", "archive_sha_mismatch")
    with np.load(npz_path, allow_pickle=False) as z_file:
        z_arc = {k: z_file[k] for k in z_file.files}

    fold_spec = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
    fin_fit_rng = list(fold_spec["final"]["fit_cycles"])
    fin_cal_rng = list(fold_spec["final"]["calibration_cycles"])
    fin_tst_rng = list(prev_task["test_cycles"])

    chart_fin = h6_core.b1_core.PCAChart(
        z_arc["pca_mean"],
        z_arc["pca_scale"],
        z_arc["pca_components"],
        z_arc["pca_eigenvalues"],
        int(rec["channels"]),
    )

    arm3_cfg = prev_task["arms"]["Arm3_rrr_var2"]["config"]
    ds_sel = int(arm3_cfg["ds"])
    lam_sub = float(arm3_cfg["lambda_sub"])
    eta_sel = float(arm3_cfg["eta"])

    orig_fit6, _, w_norm6 = h6_c2.enumerate_guarded_origins(
        edges, fin_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin
    )
    orig_fit1, _, w_norm1 = h6_c2.enumerate_guarded_origins(
        edges, fin_fit_rng, future_offset=2 * h6_core.H, min_origin=min_origin
    )
    orig_cal1, cids_cal1, _ = h6_c2.enumerate_guarded_origins(
        edges, fin_cal_rng, future_offset=2 * h6_core.H, min_origin=min_origin
    )
    orig_cal6, cids_cal6, _ = h6_c2.enumerate_guarded_origins(
        edges, fin_cal_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin
    )
    test_origins, test_cids, _ = h6_c2.enumerate_guarded_origins(
        edges, fin_tst_rng, future_offset=h6_late.STRESS_STEPS * h6_core.H, min_origin=min_origin
    )
    if not np.array_equal(test_origins, z_arc["common_test_origins"]) or not np.array_equal(test_cids, z_arc["common_test_cycle_ids"]):
        raise h6_core.H6Failure(f"guarded test origins mismatch frozen archive in {record_id}_fold_{fold}", "support_failure")

    bases_fin = _build_u_and_baselines_with_scaler(
        y=y, chart=chart_fin, orig_fit6=orig_fit6, w_norm6=w_norm6, cycle_frames=cycle_frames
    )
    x_fin = bases_fin["x"]
    r18_fit, r9_fit = h6_c2._fit_d222_residuals(
        x_arr=x_fin,
        u_nom=u_nom,
        orig_fit6=orig_fit6,
        w_norm6=w_norm6,
        first_frame=first_frame,
        half_period=half_period,
    )

    pair0 = _fit_shared_pair_trajectories(
        bases=bases_fin, orig_fit6=orig_fit6, w_norm6=w_norm6, r_tgt=r18_fit, lam_sub=lam_sub, ds_sel=ds_sel, cycle_frames=cycle_frames
    )
    pair1 = _fit_shared_pair_trajectories(
        bases=bases_fin, orig_fit6=orig_fit6, w_norm6=w_norm6, r_tgt=r9_fit, lam_sub=lam_sub, ds_sel=ds_sel, cycle_frames=cycle_frames
    )
    fin_arm_states = {
        "C3_0_core": pair0["state_core"],
        "C3_0_aug": pair0["state_aug"],
        "C3_1_core": pair1["state_core"],
        "C3_1_aug": pair1["state_aug"],
    }

    tgt_cal_w46 = np.concatenate([x_fin[orig_cal6 + j * h6_core.H] for j in (4, 5, 6)], axis=1)
    tgt_24 = np.concatenate([x_fin[test_origins + (j + 1) * h6_core.H] for j in range(h6_late.STRESS_STEPS)], axis=1)
    targets_by_win = {w: tgt_24[:, s0:s1] for w, (s0, s1) in WINDOWS.items()}
    d222_test = h6_c0.build_driver_step6(u_nom, test_origins, first_frame, half_period)

    arms_out: dict[str, Any] = {}
    npz_payload: dict[str, Any] = {
        "pca_mean": np.asarray(z_arc["pca_mean"], dtype=np.float64),
        "pca_scale": np.asarray(z_arc["pca_scale"], dtype=np.float64),
        "pca_components": np.asarray(z_arc["pca_components"], dtype=np.float64),
        "pca_eigenvalues": np.asarray(z_arc["pca_eigenvalues"], dtype=np.float64),
        "scaler_u_mean": bases_fin["scaler_u_mean"],
        "scaler_u_scale": bases_fin["scaler_u_scale"],
        "W_0": pair0["W"],
        "W_1": pair1["W"],
        "cycle_frames_L_r": np.array([int(cycle_frames)], dtype=np.int64),
        "orig_fit6": orig_fit6,
        "orig_fit1": orig_fit1,
        "orig_cal1": orig_cal1,
        "orig_cal6": orig_cal6,
        "common_test_origins": test_origins,
        "common_test_cycle_ids": test_cids,
    }

    for arm in ARM_ORDER:
        arm_sum, arm_ops = _evaluate_c3_var2_arm(
            arm=arm,
            spec=ARM_SPECS[arm],
            state_arr=fin_arm_states[arm],
            u_nom=u_nom,
            first_frame=first_frame,
            half_period=half_period,
            orig_fit1=orig_fit1,
            w_norm1=w_norm1,
            orig_cal1=orig_cal1,
            cids_cal1=cids_cal1,
            orig_cal6=orig_cal6,
            cids_cal6=cids_cal6,
            fin_cal_rng=fin_cal_rng,
            fin_tst_rng=fin_tst_rng,
            x_fin=x_fin,
            tgt_cal_w46=tgt_cal_w46,
            test_origins=test_origins,
            test_cids=test_cids,
            targets_by_win=targets_by_win,
            eta_sel=eta_sel,
            record_id=record_id,
            fold=fold,
        )
        arms_out[arm] = arm_sum
        npz_payload.update(arm_ops)

    models_dir.mkdir(parents=True, exist_ok=True)
    out_npz = models_dir / f"record_{record_id}_fold_{fold}_c3_operators.npz"
    np.savez_compressed(out_npz, **npz_payload)
    out_npz_sha = h6_core.sha256_file(out_npz)
    out_npz_size = int(out_npz.stat().st_size)

    # Verify fresh Augmented arms reproduce C2_00 / C2_10 numerically
    aug_c2_diff: dict[str, float] = {}
    for c3_arm, c2_cell in (("C3_0_aug", "C2_00"), ("C3_1_aug", "C2_10")):
        s3 = arms_out[c3_arm]["windows_c1"]["W_46"]["cycle_equal_summary"]
        s2 = c2_task["cells"][c2_cell]["windows_c1"]["W_46"]["cycle_equal_summary"]
        aug_c2_diff[f"{c3_arm}__vs__{c2_cell}_max_diff"] = max(
            abs(float(s3["mean_error"]["trace_S_E"]) - float(s2["mean_error"]["trace_S_E"])),
            abs(float(s3["es_mean"]) - float(s2["es_mean"])),
            abs(float(s3["calibration"]["nll_mean"]) - float(s2["calibration"]["nll_mean"])),
        )
        if aug_c2_diff[f"{c3_arm}__vs__{c2_cell}_max_diff"] > 1e-12:
            raise h6_core.H6Failure(
                f"C3 augmented arm {c3_arm} diverged from {c2_cell} in {record_id}_fold_{fold}",
                "consistency_error",
            )

    direct_heads = _fit_and_eval_c3_direct_heads(
        y=y,
        u_nom=u_nom,
        edges=edges,
        first_frame=first_frame,
        half_period=half_period,
        fold_spec=fold_spec,
        bases_fin=bases_fin,
        fin_arm_states=fin_arm_states,
        fin_tst_rng=fin_tst_rng,
        test_origins=test_origins,
        test_cids=test_cids,
        tgt_test_w46=targets_by_win["W_46"],
        d222_test=d222_test,
        lam_sub=lam_sub,
        ds_sel=ds_sel,
        cycle_frames=cycle_frames,
        min_origin=min_origin,
        record_id=record_id,
        fold=fold,
    )

    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    arm1_c1 = c1_task["arms_C1"]["Arm1_state_h"]["windows"]
    arm3_c1 = c1_task["arms_C1"]["Arm3_rrr_var2"]["windows"]
    arm1_orig = prev_task["arms"]["Arm1_state_h"]["windows"]
    arm3_orig = prev_task["arms"]["Arm3_rrr_var2"]["windows"]
    arm4_y_c0 = c0_task["arms_D222"]["Arm4_fullY_lagY_D222"]["W_46"]
    arm4_y_guarded = direct_heads["Arm4_fullY_lagY_D222_guarded"]["W_46"]
    arm4_yb_guarded = direct_heads["Arm4_fullY_lagY_b_D222"]["W_46"]

    contrasts: dict[str, Any] = {}
    for win in ("W_46", "W_68"):
        c_win: dict[str, Any] = {
            # Core ablation contrasts: Augmented (x, q, m) minus Core (x, q)
            "C3_0_aug__minus__C3_0_core": h6_late._paired_diff(arms_out["C3_0_aug"]["windows_c1"][win], arms_out["C3_0_core"]["windows_c1"][win], cycle_keys),
            "C3_1_aug__minus__C3_1_core": h6_late._paired_diff(arms_out["C3_1_aug"]["windows_c1"][win], arms_out["C3_1_core"]["windows_c1"][win], cycle_keys),
            "C3_0_aug_1s__minus__C3_0_core_1s": h6_late._paired_diff(arms_out["C3_0_aug"]["windows_1step"][win], arms_out["C3_0_core"]["windows_1step"][win], cycle_keys),
            "C3_1_aug_1s__minus__C3_1_core_1s": h6_late._paired_diff(arms_out["C3_1_aug"]["windows_1step"][win], arms_out["C3_1_core"]["windows_1step"][win], cycle_keys),
            # Target effect without m_t and with m_t
            "C3_1_core__minus__C3_0_core": h6_late._paired_diff(arms_out["C3_1_core"]["windows_c1"][win], arms_out["C3_0_core"]["windows_c1"][win], cycle_keys),
            "C3_1_aug__minus__C3_0_aug": h6_late._paired_diff(arms_out["C3_1_aug"]["windows_c1"][win], arms_out["C3_0_aug"]["windows_c1"][win], cycle_keys),
        }
        for arm in ARM_ORDER:
            c_win[f"{arm}_C1__minus__Arm1_C1"] = h6_late._paired_diff(arms_out[arm]["windows_c1"][win], arm1_c1[win], cycle_keys)
            c_win[f"{arm}_C1__minus__Arm3_C1"] = h6_late._paired_diff(arms_out[arm]["windows_c1"][win], arm3_c1[win], cycle_keys)
        if win == "W_46":
            for arm in ARM_ORDER:
                c_win[f"{arm}_C1__minus__matched_{arm}_D222"] = h6_late._paired_diff(
                    arms_out[arm]["windows_c1"]["W_46"], direct_heads[f"matched_{arm}_D222"]["W_46"], cycle_keys
                )
                c_win[f"{arm}_C1__minus__Arm4_fullY_lagY_D222_guarded"] = h6_late._paired_diff(
                    arms_out[arm]["windows_c1"]["W_46"], arm4_y_guarded, cycle_keys
                )
                c_win[f"{arm}_C1__minus__Arm4_fullY_lagY_b_D222"] = h6_late._paired_diff(
                    arms_out[arm]["windows_c1"]["W_46"], arm4_yb_guarded, cycle_keys
                )
                c_win[f"{arm}_C1__minus__Arm4_fullY_lagY_D222"] = h6_late._paired_diff(
                    arms_out[arm]["windows_c1"]["W_46"], arm4_y_c0, cycle_keys
                )
            c_win["matched_C3_0_aug__minus__matched_C3_0_core"] = h6_late._paired_diff(
                direct_heads["matched_C3_0_aug_D222"]["W_46"], direct_heads["matched_C3_0_core_D222"]["W_46"], cycle_keys
            )
            c_win["matched_C3_1_aug__minus__matched_C3_1_core"] = h6_late._paired_diff(
                direct_heads["matched_C3_1_aug_D222"]["W_46"], direct_heads["matched_C3_1_core_D222"]["W_46"], cycle_keys
            )
            c_win["Arm4_fullY_lagY_b__minus__Arm4_fullY_lagY_guarded"] = h6_late._paired_diff(
                arm4_yb_guarded, arm4_y_guarded, cycle_keys
            )
        contrasts[win] = c_win

    return {
        "record_id": str(record_id),
        "cohort_role": prev_task["cohort_role"],
        "outer_fold": int(fold),
        "test_cycles": fin_tst_rng,
        "operator_archive": {
            "path": out_npz.relative_to(h6_core.ROOT).as_posix(),
            "bytes": out_npz_size,
            "sha256": out_npz_sha,
            "note": "Freshly fitted shared-W C3 operators (does not reuse unarchived C2 models).",
        },
        "support_counts": {
            "cycle_frames_L_r": int(cycle_frames),
            "min_origin_L_r_plus_H": int(min_origin),
            "n_orig_fit6": int(orig_fit6.size),
            "n_orig_fit1": int(orig_fit1.size),
            "n_orig_cal1": int(orig_cal1.size),
            "n_orig_cal6": int(orig_cal6.size),
            "n_test_origins": int(test_origins.size),
        },
        "hyperparams_fixed_from_arm3": {
            "ds": ds_sel,
            "lambda_sub": lam_sub,
            "eta": eta_sel,
            "core_state_dim": 3 + ds_sel,
            "aug_state_dim": 3 + 2 * ds_sel,
        },
        "c2_aug_replay_check": aug_c2_diff,
        "arms": arms_out,
        "direct_W46_heads": direct_heads,
        "references": {
            "Arm1_orig": {w: arm1_orig[w]["cycle_equal_summary"] for w in ("W_46", "W_68")},
            "Arm3_orig": {w: arm3_orig[w]["cycle_equal_summary"] for w in ("W_46", "W_68")},
            "Arm1_C1": {w: arm1_c1[w]["cycle_equal_summary"] for w in ("W_46", "W_68")},
            "Arm3_C1": {w: arm3_c1[w]["cycle_equal_summary"] for w in ("W_46", "W_68")},
            "Arm4_fullY_lagY_D222_C0": arm4_y_c0["cycle_equal_summary"],
        },
        "contrasts": contrasts,
    }


def _summarize_c3_cohort(tasks: Mapping[str, Any], role: str) -> dict[str, Any]:
    """Summarize C3 arms, direct heads, and Core vs Augmented contrasts within one cohort."""
    keys = [k for k, v in tasks.items() if v["cohort_role"] == role]
    n_t = len(keys)

    arm_summary: dict[str, Any] = {}
    for arm in ARM_ORDER:
        win_sum: dict[str, Any] = {}
        for win in ("W_13", "W_16", "W_46", "W_68"):
            se = [float(tasks[k]["arms"][arm]["windows_c1"][win]["cycle_equal_summary"]["mean_error"]["trace_S_E"]) for k in keys]
            dm = [float(tasks[k]["arms"][arm]["windows_c1"][win]["cycle_equal_summary"]["mean_error"]["trace_D_mean"]) for k in keys]
            ctr = [float(tasks[k]["arms"][arm]["windows_c1"][win]["cycle_equal_summary"]["mean_error"]["trace_centered"]) for k in keys]
            es_c1 = [float(tasks[k]["arms"][arm]["windows_c1"][win]["cycle_equal_summary"]["es_mean"]) for k in keys]
            nll_c1 = [float(tasks[k]["arms"][arm]["windows_c1"][win]["cycle_equal_summary"]["calibration"]["nll_mean"]) for k in keys]
            es_1s = [float(tasks[k]["arms"][arm]["windows_1step"][win]["cycle_equal_summary"]["es_mean"]) for k in keys]
            nll_1s = [float(tasks[k]["arms"][arm]["windows_1step"][win]["cycle_equal_summary"]["calibration"]["nll_mean"]) for k in keys]
            win_sum[win] = {
                "mean_trace_S_E": float(np.mean(se)),
                "mean_trace_D_mean": float(np.mean(dm)),
                "mean_trace_centered": float(np.mean(ctr)),
                "mean_es_c1": float(np.mean(es_c1)),
                "mean_nll_c1": float(np.mean(nll_c1)),
                "mean_es_1step": float(np.mean(es_1s)),
                "mean_nll_1step": float(np.mean(nll_1s)),
            }
        rhos = [float(tasks[k]["arms"][arm]["config"]["spectral_radius_final"]) for k in keys]
        kappas = [float(tasks[k]["arms"][arm]["config"]["kappa"]) for k in keys]
        arm_summary[arm] = {
            "mean_spectral_radius": float(np.mean(rhos)),
            "mean_kappa": float(np.mean(kappas)),
            "windows": win_sum,
        }

    direct_summary: dict[str, Any] = {}
    for hname in list(DIRECT_GUARDED_Y_HEADS) + [f"matched_{arm}_D222" for arm in ARM_ORDER]:
        se = [float(tasks[k]["direct_W46_heads"][hname]["W_46"]["cycle_equal_summary"]["mean_error"]["trace_S_E"]) for k in keys]
        dm = [float(tasks[k]["direct_W46_heads"][hname]["W_46"]["cycle_equal_summary"]["mean_error"]["trace_D_mean"]) for k in keys]
        ctr = [float(tasks[k]["direct_W46_heads"][hname]["W_46"]["cycle_equal_summary"]["mean_error"]["trace_centered"]) for k in keys]
        es = [float(tasks[k]["direct_W46_heads"][hname]["W_46"]["cycle_equal_summary"]["es_mean"]) for k in keys]
        nll = [float(tasks[k]["direct_W46_heads"][hname]["W_46"]["cycle_equal_summary"]["calibration"]["nll_mean"]) for k in keys]
        direct_summary[hname] = {
            "mean_trace_S_E": float(np.mean(se)),
            "mean_trace_D_mean": float(np.mean(dm)),
            "mean_trace_centered": float(np.mean(ctr)),
            "mean_es": float(np.mean(es)),
            "mean_nll": float(np.mean(nll)),
        }

    contrasts_summary: dict[str, Any] = {}
    for win in ("W_46", "W_68"):
        contrasts_summary[win] = {}
        for cname in tasks[keys[0]]["contrasts"][win].keys():
            rows = [tasks[k]["contrasts"][win][cname] for k in keys]
            dse = [float(r["cycle_equal_delta_trace_S_E"]) for r in rows]
            ddm = [float(r["cycle_equal_delta_trace_D_mean"]) for r in rows]
            dctr = [se_i - dm_i for se_i, dm_i in zip(dse, ddm)]
            des = [float(r["cycle_equal_delta_es_mean"]) for r in rows]
            dnll = [float(r["cycle_equal_delta_nll_mean"]) for r in rows]
            contrasts_summary[win][cname] = {
                "se_neg_tasks": int(sum(v < 0.0 for v in dse)),
                "dm_neg_tasks": int(sum(v < 0.0 for v in ddm)),
                "ctr_neg_tasks": int(sum(v < 0.0 for v in dctr)),
                "es_neg_tasks": int(sum(v < 0.0 for v in des)),
                "nll_neg_tasks": int(sum(v < 0.0 for v in dnll)),
                "mean_delta_trace_S_E": float(np.mean(dse)),
                "mean_delta_trace_D_mean": float(np.mean(ddm)),
                "mean_delta_trace_centered": float(np.mean(dctr)),
                "mean_delta_es": float(np.mean(des)),
                "mean_delta_nll": float(np.mean(dnll)),
                "per_task_delta_trace_S_E": {k: float(tasks[k]["contrasts"][win][cname]["cycle_equal_delta_trace_S_E"]) for k in keys},
                "per_task_delta_es": {k: float(tasks[k]["contrasts"][win][cname]["cycle_equal_delta_es_mean"]) for k in keys},
            }

    return {
        "task_keys": keys,
        "n_tasks": n_t,
        "arms": arm_summary,
        "direct_W46_heads": direct_summary,
        "contrasts": contrasts_summary,
    }


def run_c3_slow_baseline_ablation(
    replication_path: Path = h6_c2.DEFAULT_REPLICATION_RESULTS,
    c0_path: Path = h6_c2.DEFAULT_C0_RESULTS,
    c1_path: Path = h6_c2.DEFAULT_C1_RESULTS,
    c2_path: Path = h6_c2.DEFAULT_OUTPUT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    models_dir: Path = C3_MODELS_DIR,
) -> dict[str, Any]:
    """Execute paired m_t ablation across all 10 tasks and save c3_models/*.npz archives."""
    prev_results = h6_core.strict_json_load(replication_path)
    c0_results = h6_core.strict_json_load(c0_path)
    c1_results = h6_core.strict_json_load(c1_path)
    c2_results = h6_core.strict_json_load(c2_path)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()

    records_loaded = {
        rid: h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto)
        for rid in h6_late.ALL_RECORDS
    }

    tasks: dict[str, Any] = {}
    for rid in h6_late.ALL_RECORDS:
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C3] Running {key}...", flush=True)
            tasks[key] = evaluate_c3_task(
                rec=records_loaded[rid],
                b1_proto=b1_proto,
                prev_task=prev_results["tasks"][key],
                c0_task=c0_results["tasks"][key],
                c1_task=c1_results["tasks"][key],
                c2_task=c2_results["tasks"][key],
                fold=fold,
                models_dir=models_dir,
            )

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c3_slow_baseline_ablation.v1",
        "status": "ok",
        "primary_mean_criterion": "W_46 total MSE tr(S_E) in original frozen PCA coordinates",
        "stress_test_window": "W_68 (H8 extrapolation)",
        "pairing_contract": "Within each target level (18D_full, 9D_late), Core (x, q) and Augmented (x, q, m) share identical PCA, U scaler, guarded origins (u >= L_r + H), D222 residual ridge, RRR projection W, and VAR(2)/C1 calibration rules.",
        "operator_archives_dir": models_dir.relative_to(h6_core.ROOT).as_posix(),
        "exploratory_replication_records": list(h6_late.REPLICATION_RECORDS),
        "reference_records": list(h6_late.REFERENCE_RECORDS),
        "cohort_summaries": {
            "exploratory_replication": _summarize_c3_cohort(tasks, "exploratory_replication"),
            "reference_baseline": _summarize_c3_cohort(tasks, "reference_baseline"),
        },
        "tasks": tasks,
    }
    output_path.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> None:
    payload = run_c3_slow_baseline_ablation()
    for role in ("exploratory_replication", "reference_baseline"):
        cs = payload["cohort_summaries"][role]
        print(f"=== C3 {role} (n={cs['n_tasks']}) ===")
        for arm in ARM_ORDER:
            w46 = cs["arms"][arm]["windows"]["W_46"]
            w68 = cs["arms"][arm]["windows"]["W_68"]
            print(
                f"  {arm:10s}: W46 tr(SE)={w46['mean_trace_S_E']:.4f} (Dm={w46['mean_trace_D_mean']:.4f}, "
                f"Ctr={w46['mean_trace_centered']:.4f}), ES_C1={w46['mean_es_c1']:.4f}, NLL_C1={w46['mean_nll_c1']:.4f} | "
                f"W68 tr(SE)={w68['mean_trace_S_E']:.4f}, ES_C1={w68['mean_es_c1']:.4f}"
            )
        for cname in ("C3_0_aug__minus__C3_0_core", "C3_1_aug__minus__C3_1_core"):
            c = cs["contrasts"]["W_46"][cname]
            print(
                f"  {cname:28s}: W46 dSE={c['mean_delta_trace_S_E']:+.4f} ({c['se_neg_tasks']}/{cs['n_tasks']}), "
                f"dES={c['mean_delta_es']:+.4f} ({c['es_neg_tasks']}/{cs['n_tasks']}), per_task={c['per_task_delta_trace_S_E']}"
            )


if __name__ == "__main__":
    main()
