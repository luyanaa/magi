"""H6-C2-LATE-TARGET-BASELINE: 2x2 factorial evaluation of late-path RRR supervision vs. past 1-cycle baseline separation.

Factor 1 (RRR supervision target):
  0 = full 18D path residual R_{1:6} (steps 1..6)
  1 = late 9D path residual R_{4:6} (steps 4..6)

Factor 2 (state / subspace representation — without vs. with baseline subtraction):
  0 = raw representation (x_t, z_t^raw, m_t), where W is learned on U_t
  1 = separated representation (x_t, z_t^fast, m_t), where W is learned on U_t - b_t

All four cells share the exact same state dimension 3 + 2 * d_s, common D222 residual
baseline, common strictly past 1-cycle baseline b_t (u >= L_r + H), model-propagated
future baseline rollout, and C1 late-path covariance scaling.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.toyoshima_rollout_h6_round import (
    h6_c0_driver_basis_card as h6_c0,
    h6_c1_multistep_calibration_card as h6_c1,
    h6_core,
    h6_direct_6h_card as h6_dir,
    h6_late_path_replication_card as h6_late,
    h6_slow_subspace_card as h6_slow,
)


ROUND_DIR = Path(__file__).resolve().parent
DEFAULT_REPLICATION_RESULTS = ROUND_DIR / "late_path_replication_results.json"
DEFAULT_C0_RESULTS = ROUND_DIR / "c0_driver_basis_results.json"
DEFAULT_C1_RESULTS = ROUND_DIR / "c1_multistep_calibration_results.json"
DEFAULT_OUTPUT_PATH = ROUND_DIR / "c2_late_target_baseline_results.json"

WINDOWS = h6_late.WINDOWS
C2_CELL_SPECS: dict[str, dict[str, Any]] = {
    "C2_00": {"target_mode": "18D_full", "baseline_subtracted": False},
    "C2_01": {"target_mode": "18D_full", "baseline_subtracted": True},
    "C2_10": {"target_mode": "9D_late", "baseline_subtracted": False},
    "C2_11": {"target_mode": "9D_late", "baseline_subtracted": True},
}
CELL_ORDER = ("C2_00", "C2_01", "C2_10", "C2_11")
DIRECT_Y_BASELINE_HEADS = ("Arm4_fullY_lagY_b_D222", "Arm4_fullY_lagY_ub_D222")


def compute_nominal_cycle_frames(rate_hz: float) -> int:
    """Nominal 60 s stimulation cycle length L_r in frames."""
    return int(np.floor(60.0 * float(rate_hz) + 0.5))


def compute_strictly_past_cycle_baseline(arr: np.ndarray, cycle_frames: int) -> np.ndarray:
    """Compute b_t = (1 / L_r) * sum_{l=1}^{L_r} arr_{t-l} for t >= L_r; NaN for t < L_r."""
    if cycle_frames <= 0:
        raise h6_core.H6Failure(f"invalid cycle_frames={cycle_frames}", "invalid_configuration")
    x = np.asarray(arr, dtype=np.float64)
    if x.shape[0] <= cycle_frames:
        raise h6_core.H6Failure("time series shorter than one nominal cycle", "support_failure")
    out = np.full_like(x, np.nan, dtype=np.float64)
    cs = np.vstack((np.zeros((1, x.shape[1]), dtype=np.float64), np.cumsum(x, axis=0)))
    # cs[t] - cs[t - L_r] sums x[t - L_r : t], strictly excluding frame t and future frames.
    out[cycle_frames:] = (cs[cycle_frames:-1] - cs[:-cycle_frames - 1]) / float(cycle_frames)
    return out


def enumerate_guarded_origins(
    edges: Sequence[int],
    cycle_range: Sequence[int],
    *,
    future_offset: int,
    min_origin: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate origins u in [max(a, min_origin), b - future_offset) with cycle-balanced weights."""
    edge_arr = np.asarray(edges, dtype=np.int64)
    c_start, c_stop = int(cycle_range[0]), int(cycle_range[1])
    if c_start < 0 or c_stop > edge_arr.size - 1 or c_stop <= c_start:
        raise h6_core.H6Failure(f"invalid cycle range [{c_start}, {c_stop})", "support_failure")
    a = int(edge_arr[c_start])
    b = int(edge_arr[c_stop])
    u_start = max(a, int(min_origin))
    u_stop = b - int(future_offset)
    if u_stop <= u_start:
        raise h6_core.H6Failure(
            f"empty guarded origins for [{c_start}, {c_stop}) with u_start={u_start}, u_stop={u_stop}",
            "support_failure",
        )
    origins = np.arange(u_start, u_stop, dtype=np.int64)
    cids = np.searchsorted(edge_arr, origins, side="right").astype(np.int64) - 1
    if np.any(cids < c_start) or np.any(cids >= c_stop):
        raise h6_core.H6Failure("guarded origin fell outside planned cycle range", "support_failure")
    w_raw = h6_core.b1_pipeline.cycle_balanced_weights(cids, (c_start, c_stop))
    w_norm = h6_core.b1_core._weights(w_raw, origins.size)
    return origins, cids, w_norm


def _build_u_and_baselines(
    *,
    y: np.ndarray,
    chart: h6_core.b1_core.PCAChart,
    orig_fit6: np.ndarray,
    w_norm6: np.ndarray,
    cycle_frames: int,
) -> dict[str, np.ndarray]:
    """Compute frozen/inner PCA coordinates x, standardized U, b_U, U_fast, and b_Y."""
    x_arr = chart.transform(y)
    y_perp = h6_slow.compute_orthogonal_complement(y, chart)
    scaler_u = h6_core.b1_core.WeightedScaler.fit(y_perp[orig_fit6], w_norm6, "variance")
    u_all = scaler_u.transform(y_perp)
    b_u = compute_strictly_past_cycle_baseline(u_all, cycle_frames)
    u_fast = u_all - b_u
    b_y = compute_strictly_past_cycle_baseline(y, cycle_frames)
    return {
        "x": x_arr,
        "u_all": u_all,
        "b_u": b_u,
        "u_fast": u_fast,
        "b_y": b_y,
    }


def _fit_d222_residuals(
    *,
    x_arr: np.ndarray,
    u_nom: np.ndarray,
    orig_fit6: np.ndarray,
    w_norm6: np.ndarray,
    first_frame: float,
    half_period: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the shared D222 GaussianRidge baseline on orig_fit6 and return (r18_fit, r9_fit)."""
    d222_fit = h6_c0.build_driver_step6(u_nom, orig_fit6, first_frame, half_period)
    c_fit = np.column_stack((x_arr[orig_fit6], x_arr[orig_fit6 - h6_core.H], d222_fit))
    tgt18_fit = np.concatenate(
        [x_arr[orig_fit6 + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)],
        axis=1,
    )
    base_ridge = h6_core.b1_core.fit_gaussian_ridge(c_fit, tgt18_fit, w_norm6, 10.0)
    r18_fit = tgt18_fit - base_ridge.predict(c_fit)
    r9_fit = r18_fit[:, 9:18]
    return r18_fit, r9_fit


def build_c2_cell_trajectories(
    *,
    bases: Mapping[str, np.ndarray],
    orig_fit6: np.ndarray,
    w_norm6: np.ndarray,
    r18_fit: np.ndarray,
    r9_fit: np.ndarray,
    lam_sub: float,
    ds_sel: int,
    cycle_frames: int,
    baseline_subtracted: bool,
    target_mode: str,
) -> dict[str, Any]:
    """Fit RRR projection W for one C2 cell and return (state_c2, W, z_raw, z_fast, m, inv_err)."""
    u_all = bases["u_all"]
    b_u = bases["b_u"]
    u_fast = bases["u_fast"]
    u_in = u_fast[orig_fit6] if baseline_subtracted else u_all[orig_fit6]
    if not np.isfinite(u_in).all():
        raise h6_core.H6Failure("nonfinite RRR input matrix in C2 cell", "nonfinite_input")

    r_tgt = r9_fit if target_mode == "9D_late" else r18_fit
    w_raw, _, _ = h6_slow._weighted_rrr_projection(u_in, r_tgt, w_norm6, float(lam_sub), int(ds_sel))
    sd_proj = np.maximum(np.std(u_in @ w_raw, axis=0, ddof=0), 1e-8)
    w_proj = w_raw / sd_proj[None, :]

    z_raw = u_all @ w_proj
    m_arr = b_u @ w_proj
    z_fast = u_fast @ w_proj

    max_inv_err = float(np.max(np.abs(z_raw[cycle_frames:] - (z_fast[cycle_frames:] + m_arr[cycle_frames:]))))
    if max_inv_err > 1e-12:
        raise h6_core.H6Failure(f"C2 invertibility check failed: max_err={max_inv_err}", "invertibility_error")

    x_arr = bases["x"]
    if baseline_subtracted:
        state_c2 = np.column_stack((x_arr, z_fast, m_arr))
    else:
        state_c2 = np.column_stack((x_arr, z_raw, m_arr))
    return {
        "state_c2": state_c2,
        "W": w_proj,
        "z_raw": z_raw,
        "z_fast": z_fast,
        "m": m_arr,
        "max_invertibility_err": max_inv_err,
    }


def _build_direct_stage_features(
    *,
    bases: Mapping[str, np.ndarray],
    cell_states: Mapping[str, np.ndarray],
    y: np.ndarray,
    u_nom: np.ndarray,
    edges: np.ndarray,
    first_frame: float,
    half_period: float,
    ranges: Sequence[Sequence[int]],
    min_origin: int,
) -> dict[str, Any]:
    """Build guarded direct W_46 design matrices and targets across (fit, cal, val/test) splits."""
    orig_parts, cid_parts, counts = [], [], []
    for cr in ranges:
        orig_c, cids_c, _ = enumerate_guarded_origins(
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
    b_u = bases["b_u"]
    inputs: dict[str, np.ndarray] = {
        "Arm4_fullY_lagY_b_D222": np.column_stack((y[orig], y[orig - h6_core.H], b_y[orig], b_y[orig - h6_core.H], d222)),
        "Arm4_fullY_lagY_ub_D222": np.column_stack((y[orig], y[orig - h6_core.H], b_u[orig], b_u[orig - h6_core.H], d222)),
    }
    for cell, st in cell_states.items():
        inputs[f"matched_{cell}_D222"] = np.column_stack((st[orig], st[orig - h6_core.H], d222))

    for name, mat in inputs.items():
        if not np.isfinite(mat).all():
            raise h6_core.H6Failure(f"nonfinite features in direct head {name}", "nonfinite_input")

    return {
        "origins": orig,
        "cycle_ids": cids,
        "slices": sls,
        "target": tgt_w46,
        "inputs": inputs,
    }


def _fit_and_eval_direct_heads(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    edges: np.ndarray,
    first_frame: float,
    half_period: float,
    fold_spec: Mapping[str, Any],
    chart_fin: h6_core.b1_core.PCAChart,
    bases_fin: Mapping[str, np.ndarray],
    fin_cell_states: Mapping[str, np.ndarray],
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
    """Fit inner-selected Ridge W_46 baselines (Arm4_fullY_lagY_b/ub_D222 and matched_C2_ab_D222)."""
    in_fit_rng = list(fold_spec["inner"]["fit_cycles"])
    in_cal_rng = list(fold_spec["inner"]["calibration_cycles"])
    in_val_rng = list(fold_spec["inner"]["validation_cycles"])
    fin_fit_rng = list(fold_spec["final"]["fit_cycles"])
    fin_cal_rng = list(fold_spec["final"]["calibration_cycles"])

    in_fit_slice = slice(int(edges[0]), int(edges[in_fit_rng[1]]))
    chart_in = h6_core.b1_core.PCAChart.fit(y[in_fit_slice])
    orig_in_fit6, _, w_in_fit6 = enumerate_guarded_origins(
        edges, in_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin
    )
    bases_in = _build_u_and_baselines(
        y=y, chart=chart_in, orig_fit6=orig_in_fit6, w_norm6=w_in_fit6, cycle_frames=cycle_frames
    )
    r18_in, r9_in = _fit_d222_residuals(
        x_arr=bases_in["x"],
        u_nom=u_nom,
        orig_fit6=orig_in_fit6,
        w_norm6=w_in_fit6,
        first_frame=first_frame,
        half_period=half_period,
    )
    in_cell_states: dict[str, np.ndarray] = {}
    for cell, spec in C2_CELL_SPECS.items():
        c_traj = build_c2_cell_trajectories(
            bases=bases_in,
            orig_fit6=orig_in_fit6,
            w_norm6=w_in_fit6,
            r18_fit=r18_in,
            r9_fit=r9_in,
            lam_sub=lam_sub,
            ds_sel=ds_sel,
            cycle_frames=cycle_frames,
            baseline_subtracted=bool(spec["baseline_subtracted"]),
            target_mode=str(spec["target_mode"]),
        )
        in_cell_states[cell] = c_traj["state_c2"]

    in_stage = _build_direct_stage_features(
        bases=bases_in,
        cell_states=in_cell_states,
        y=y,
        u_nom=u_nom,
        edges=edges,
        first_frame=first_frame,
        half_period=half_period,
        ranges=(in_fit_rng, in_cal_rng, in_val_rng),
        min_origin=min_origin,
    )
    fin_stage = _build_direct_stage_features(
        bases=bases_fin,
        cell_states=fin_cell_states,
        y=y,
        u_nom=u_nom,
        edges=edges,
        first_frame=first_frame,
        half_period=half_period,
        ranges=(fin_fit_rng, fin_cal_rng),
        min_origin=min_origin,
    )

    test_inputs: dict[str, np.ndarray] = {
        "Arm4_fullY_lagY_b_D222": np.column_stack(
            (y[test_origins], y[test_origins - h6_core.H], bases_fin["b_y"][test_origins], bases_fin["b_y"][test_origins - h6_core.H], d222_test)
        ),
        "Arm4_fullY_lagY_ub_D222": np.column_stack(
            (y[test_origins], y[test_origins - h6_core.H], bases_fin["b_u"][test_origins], bases_fin["b_u"][test_origins - h6_core.H], d222_test)
        ),
    }
    for cell, st in fin_cell_states.items():
        test_inputs[f"matched_{cell}_D222"] = np.column_stack((st[test_origins], st[test_origins - h6_core.H], d222_test))

    in_fit_sl, in_cal_sl, in_val_sl = in_stage["slices"]
    w_in = h6_core.b1_pipeline.cycle_balanced_weights(in_stage["cycle_ids"][in_fit_sl], in_fit_rng)
    fin_fit_sl, fin_cal_sl = fin_stage["slices"]
    w_fin = h6_core.b1_pipeline.cycle_balanced_weights(fin_stage["cycle_ids"][fin_fit_sl], fin_fit_rng)

    head_names = list(DIRECT_Y_BASELINE_HEADS) + [f"matched_{cell}_D222" for cell in CELL_ORDER]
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
        res_w46, _ = h6_late._evaluate_window_gaussian(
            targets=tgt_test_w46,
            means=tst_pred_9,
            cov=tst_cov_9,
            origins=test_origins,
            cycle_ids=test_cids,
            cycle_range=fin_tst_rng,
            record_id=record_id,
            fold=fold,
            model_tag=hname,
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


def _evaluate_cell_var2(
    *,
    cell: str,
    spec: Mapping[str, Any],
    traj: Mapping[str, Any],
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
) -> dict[str, Any]:
    """Fit (3 + 2*d_s)-D VAR(2) for one C2 cell, run 1-step & C1 calibrations, and score all windows."""
    state_c2 = traj["state_c2"]
    state_dim = int(state_c2.shape[1])

    drv_fit1 = h6_core.b1_pipeline.driver_features(u_nom, orig_fit1, h6_core.H, first_frame, half_period)
    inp_fit1 = np.column_stack((state_c2[orig_fit1], state_c2[orig_fit1 - h6_core.H], drv_fit1))
    tgt_fit1 = state_c2[orig_fit1 + h6_core.H]
    if not np.isfinite(inp_fit1).all() or not np.isfinite(tgt_fit1).all():
        raise h6_core.H6Failure(f"nonfinite VAR(2) training inputs in {record_id}_fold_{fold} {cell}", "nonfinite_input")

    model = h6_core.b1_core.fit_conditional_gmm(inp_fit1, tgt_fit1, w_norm1, components=1, eta=float(eta_sel))
    A_d, B_d, G_d, b_d, Q_unit, rho_d = h6_slow.extract_k1_generic_affine(model, state_dim, 1.0)

    # 1-step temperature selection on guarded orig_cal1 using 3D x-marginal NLL
    drv_cal1 = h6_core.b1_pipeline.driver_features(u_nom, orig_cal1, h6_core.H, first_frame, half_period)
    mu1_cal_x = (
        b_d[None, :]
        + state_c2[orig_cal1] @ A_d.T
        + state_c2[orig_cal1 - h6_core.H] @ B_d.T
        + drv_cal1 @ G_d.T
    )[:, :3]
    t_1step, cal_1step_nll = h6_slow._select_temp_cov(
        x_fin[orig_cal1 + h6_core.H],
        mu1_cal_x,
        Q_unit[:3, :3],
        cids_cal1,
        fin_cal_rng,
        f"{cell}_1step",
    )
    q_1step = h6_core.b1_core._require_spd(float(t_1step) * Q_unit, f"{cell} Q_1step")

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
    cov24_1step = h6_core.b1_core._require_spd(cov_full8_1step[np.ix_(idx_24, idx_24)], f"{cell} cov24_1step")

    # C1 late-path scalar kappa on guarded orig_cal6 raw W_46 9D joint NLL
    mu_cal18 = h6_c1._propagate_k_step_x_means(
        A_d=A_d,
        B_d=B_d,
        G_d=G_d,
        b_d=b_d,
        state_all=state_c2,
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
        tgt_cal_w46, mu_cal_w46, cov9_cal_1step, cids_cal6, fin_cal_rng, f"{cell}_C1_kappa"
    )
    q_c1 = float(kappa) * q_1step
    _, cov_full8_c1 = h6_late.propagate_var2_k_step_generic(
        A_d,
        B_d,
        q_c1,
        np.zeros(state_dim, dtype=np.float64),
        np.zeros(state_dim, dtype=np.float64),
        np.zeros((h6_late.STRESS_STEPS, state_dim), dtype=np.float64),
        h6_late.STRESS_STEPS,
    )
    cov24_c1 = h6_core.b1_core._require_spd(cov_full8_c1[np.ix_(idx_24, idx_24)], f"{cell} cov24_c1")
    scale_diff = float(np.max(np.abs(cov24_c1 - float(kappa) * cov24_1step)))
    if scale_diff > 1e-11:
        raise h6_core.H6Failure(f"C2 covariance scale mismatch {scale_diff} in {cell}", "cov_scale_error")

    # Free rollout on common test_origins (Locked Rule 1: only initial m_u, m_{u-h}; model propagates m_t)
    mu_tst24 = h6_c1._propagate_k_step_x_means(
        A_d=A_d,
        B_d=B_d,
        G_d=G_d,
        b_d=b_d,
        state_all=state_c2,
        u_nom=u_nom,
        origins=test_origins,
        first_frame=first_frame,
        half_period=half_period,
        steps=h6_late.STRESS_STEPS,
    )

    windows_c1: dict[str, Any] = {}
    windows_1step: dict[str, Any] = {}
    for w, (s0, s1) in WINDOWS.items():
        res_c1, _ = h6_late._evaluate_window_gaussian(
            targets=targets_by_win[w],
            means=mu_tst24[:, s0:s1],
            cov=h6_core.b1_core._require_spd(cov24_c1[s0:s1, s0:s1], f"{cell} c1 {w}"),
            origins=test_origins,
            cycle_ids=test_cids,
            cycle_range=fin_tst_rng,
            record_id=record_id,
            fold=fold,
            model_tag=cell,
            window_tag=w,
        )
        res_1s, _ = h6_late._evaluate_window_gaussian(
            targets=targets_by_win[w],
            means=mu_tst24[:, s0:s1],
            cov=h6_core.b1_core._require_spd(cov24_1step[s0:s1, s0:s1], f"{cell} 1step {w}"),
            origins=test_origins,
            cycle_ids=test_cids,
            cycle_range=fin_tst_rng,
            record_id=record_id,
            fold=fold,
            model_tag=cell,
            window_tag=w,
        )
        windows_c1[w] = res_c1
        windows_1step[w] = res_1s

    return {
        "config": {
            "target_mode": spec["target_mode"],
            "baseline_subtracted": bool(spec["baseline_subtracted"]),
            "representation": "separated_(x,z_fast,m)" if spec["baseline_subtracted"] else "raw_(x,z_raw,m)",
            "state_dim": state_dim,
            "spectral_radius_final": float(rho_d),
            "T_1step": float(t_1step),
            "cal_1step_nll": float(cal_1step_nll),
            "kappa": float(kappa),
            "T_effective": float(kappa) * float(t_1step),
            "cal_w46_nll_kappa1": float(nll_cal_k1),
            "cal_w46_nll_c1": float(nll_cal_c1),
            "kappa_at_boundary": bool(kappa == h6_late.TEMPERATURE_GRID[0] or kappa == h6_late.TEMPERATURE_GRID[-1]),
            "max_invertibility_err": float(traj["max_invertibility_err"]),
            "max_cov_scale_diff": scale_diff,
        },
        "windows_c1": windows_c1,
        "windows_1step": windows_1step,
    }


def evaluate_c2_task(
    *,
    rec: Mapping[str, Any],
    b1_proto: Mapping[str, Any],
    prev_task: Mapping[str, Any],
    c0_task: Mapping[str, Any],
    c1_task: Mapping[str, Any],
    fold: int,
) -> dict[str, Any]:
    """Run all 4 C2 factorial cells and matched/baseline direct W_46 heads for one (record, fold)."""
    record_id = rec["record_id"]
    y, u_nom, edges = rec["y"], rec["u_nom"], rec["edges"]
    first_frame, half_period = rec["first_frame"], rec["half_period"]
    cycle_frames = compute_nominal_cycle_frames(float(rec["rate_hz"]))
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

    # Guarded common support across all 4 cells (u >= L_r + H and full future window)
    orig_fit6, cids_fit6, w_norm6 = enumerate_guarded_origins(
        edges, fin_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin
    )
    orig_fit1, _, w_norm1 = enumerate_guarded_origins(
        edges, fin_fit_rng, future_offset=2 * h6_core.H, min_origin=min_origin
    )
    orig_cal1, cids_cal1, _ = enumerate_guarded_origins(
        edges, fin_cal_rng, future_offset=2 * h6_core.H, min_origin=min_origin
    )
    orig_cal6, cids_cal6, _ = enumerate_guarded_origins(
        edges, fin_cal_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin
    )
    test_origins, test_cids, _ = enumerate_guarded_origins(
        edges, fin_tst_rng, future_offset=h6_late.STRESS_STEPS * h6_core.H, min_origin=min_origin
    )
    if not np.array_equal(test_origins, z_arc["common_test_origins"]) or not np.array_equal(test_cids, z_arc["common_test_cycle_ids"]):
        raise h6_core.H6Failure(f"guarded test origins mismatch frozen archive in {record_id}_fold_{fold}", "support_failure")

    bases_fin = _build_u_and_baselines(
        y=y, chart=chart_fin, orig_fit6=orig_fit6, w_norm6=w_norm6, cycle_frames=cycle_frames
    )
    x_fin = bases_fin["x"]
    r18_fit, r9_fit = _fit_d222_residuals(
        x_arr=x_fin,
        u_nom=u_nom,
        orig_fit6=orig_fit6,
        w_norm6=w_norm6,
        first_frame=first_frame,
        half_period=half_period,
    )

    tgt_cal_w46 = np.concatenate([x_fin[orig_cal6 + j * h6_core.H] for j in (4, 5, 6)], axis=1)
    tgt_24 = np.concatenate([x_fin[test_origins + (j + 1) * h6_core.H] for j in range(h6_late.STRESS_STEPS)], axis=1)
    targets_by_win = {w: tgt_24[:, s0:s1] for w, (s0, s1) in WINDOWS.items()}
    d222_test = h6_c0.build_driver_step6(u_nom, test_origins, first_frame, half_period)

    cells_out: dict[str, Any] = {}
    fin_cell_states: dict[str, np.ndarray] = {}
    for cell in CELL_ORDER:
        spec = C2_CELL_SPECS[cell]
        traj = build_c2_cell_trajectories(
            bases=bases_fin,
            orig_fit6=orig_fit6,
            w_norm6=w_norm6,
            r18_fit=r18_fit,
            r9_fit=r9_fit,
            lam_sub=lam_sub,
            ds_sel=ds_sel,
            cycle_frames=cycle_frames,
            baseline_subtracted=bool(spec["baseline_subtracted"]),
            target_mode=str(spec["target_mode"]),
        )
        fin_cell_states[cell] = traj["state_c2"]
        cells_out[cell] = _evaluate_cell_var2(
            cell=cell,
            spec=spec,
            traj=traj,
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

    direct_heads = _fit_and_eval_direct_heads(
        y=y,
        u_nom=u_nom,
        edges=edges,
        first_frame=first_frame,
        half_period=half_period,
        fold_spec=fold_spec,
        chart_fin=chart_fin,
        bases_fin=bases_fin,
        fin_cell_states=fin_cell_states,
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

    # Factorial contrasts and reference comparisons on W_46 and W_68 (C1-calibrated & 1-step)
    arm1_orig = prev_task["arms"]["Arm1_state_h"]["windows"]
    arm3_orig = prev_task["arms"]["Arm3_rrr_var2"]["windows"]
    arm1_c1 = c1_task["arms_C1"]["Arm1_state_h"]["windows"]
    arm3_c1 = c1_task["arms_C1"]["Arm3_rrr_var2"]["windows"]
    arm4_fully = c0_task["arms_D222"]["Arm4_fullY_lagY_D222"]["W_46"]
    arm4_fully_b = direct_heads["Arm4_fullY_lagY_b_D222"]["W_46"]
    arm4_fully_ub = direct_heads["Arm4_fullY_lagY_ub_D222"]["W_46"]

    contrasts: dict[str, Any] = {}
    for win in ("W_46", "W_68"):
        c_win: dict[str, Any] = {
            "C2_10__minus__C2_00": h6_late._paired_diff(cells_out["C2_10"]["windows_c1"][win], cells_out["C2_00"]["windows_c1"][win], cycle_keys),
            "C2_11__minus__C2_01": h6_late._paired_diff(cells_out["C2_11"]["windows_c1"][win], cells_out["C2_01"]["windows_c1"][win], cycle_keys),
            "C2_01__minus__C2_00": h6_late._paired_diff(cells_out["C2_01"]["windows_c1"][win], cells_out["C2_00"]["windows_c1"][win], cycle_keys),
            "C2_11__minus__C2_10": h6_late._paired_diff(cells_out["C2_11"]["windows_c1"][win], cells_out["C2_10"]["windows_c1"][win], cycle_keys),
        }
        for cell in CELL_ORDER:
            c_win[f"{cell}_C1__minus__Arm1_C1"] = h6_late._paired_diff(cells_out[cell]["windows_c1"][win], arm1_c1[win], cycle_keys)
            c_win[f"{cell}_C1__minus__Arm3_C1"] = h6_late._paired_diff(cells_out[cell]["windows_c1"][win], arm3_c1[win], cycle_keys)
            c_win[f"{cell}_1step__minus__Arm1_orig"] = h6_late._paired_diff(cells_out[cell]["windows_1step"][win], arm1_orig[win], cycle_keys)
            c_win[f"{cell}_1step__minus__Arm3_orig"] = h6_late._paired_diff(cells_out[cell]["windows_1step"][win], arm3_orig[win], cycle_keys)
        if win == "W_46":
            for cell in CELL_ORDER:
                matched_head = direct_heads[f"matched_{cell}_D222"]["W_46"]
                c_win[f"{cell}_C1__minus__matched_{cell}_D222"] = h6_late._paired_diff(cells_out[cell]["windows_c1"]["W_46"], matched_head, cycle_keys)
                c_win[f"{cell}_C1__minus__Arm4_fullY_lagY_D222"] = h6_late._paired_diff(cells_out[cell]["windows_c1"]["W_46"], arm4_fully, cycle_keys)
                c_win[f"{cell}_C1__minus__Arm4_fullY_lagY_b_D222"] = h6_late._paired_diff(cells_out[cell]["windows_c1"]["W_46"], arm4_fully_b, cycle_keys)
                c_win[f"{cell}_C1__minus__Arm4_fullY_lagY_ub_D222"] = h6_late._paired_diff(cells_out[cell]["windows_c1"]["W_46"], arm4_fully_ub, cycle_keys)
            c_win["matched_C2_01_D222__minus__matched_C2_00_D222"] = h6_late._paired_diff(
                direct_heads["matched_C2_01_D222"]["W_46"], direct_heads["matched_C2_00_D222"]["W_46"], cycle_keys
            )
            c_win["matched_C2_11_D222__minus__matched_C2_10_D222"] = h6_late._paired_diff(
                direct_heads["matched_C2_11_D222"]["W_46"], direct_heads["matched_C2_10_D222"]["W_46"], cycle_keys
            )
            c_win["Arm4_fullY_lagY_b_D222__minus__Arm4_fullY_lagY_D222"] = h6_late._paired_diff(arm4_fully_b, arm4_fully, cycle_keys)
            c_win["Arm4_fullY_lagY_ub_D222__minus__Arm4_fullY_lagY_D222"] = h6_late._paired_diff(arm4_fully_ub, arm4_fully, cycle_keys)
        contrasts[win] = c_win

    return {
        "record_id": str(record_id),
        "cohort_role": prev_task["cohort_role"],
        "outer_fold": int(fold),
        "test_cycles": fin_tst_rng,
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
            "state_dim": 3 + 2 * ds_sel,
        },
        "cells": cells_out,
        "direct_W46_heads": direct_heads,
        "references": {
            "Arm1_orig": {w: arm1_orig[w]["cycle_equal_summary"] for w in ("W_46", "W_68")},
            "Arm3_orig": {w: arm3_orig[w]["cycle_equal_summary"] for w in ("W_46", "W_68")},
            "Arm1_C1": {w: arm1_c1[w]["cycle_equal_summary"] for w in ("W_46", "W_68")},
            "Arm3_C1": {w: arm3_c1[w]["cycle_equal_summary"] for w in ("W_46", "W_68")},
            "Arm4_fullY_lagY_D222_W46": arm4_fully["cycle_equal_summary"],
        },
        "contrasts": contrasts,
    }


def _summarize_c2_cohort(tasks: Mapping[str, Any], role: str) -> dict[str, Any]:
    """Summarize C2 cells, factorial contrasts, and reference comparisons within one cohort."""
    keys = [k for k, v in tasks.items() if v["cohort_role"] == role]
    n_t = len(keys)

    cell_summary: dict[str, Any] = {}
    for cell in CELL_ORDER:
        c_win_sum: dict[str, Any] = {}
        for win in ("W_13", "W_16", "W_46", "W_68"):
            se = [float(tasks[k]["cells"][cell]["windows_c1"][win]["cycle_equal_summary"]["mean_error"]["trace_S_E"]) for k in keys]
            dm = [float(tasks[k]["cells"][cell]["windows_c1"][win]["cycle_equal_summary"]["mean_error"]["trace_D_mean"]) for k in keys]
            ctr = [float(tasks[k]["cells"][cell]["windows_c1"][win]["cycle_equal_summary"]["mean_error"]["trace_centered"]) for k in keys]
            es_c1 = [float(tasks[k]["cells"][cell]["windows_c1"][win]["cycle_equal_summary"]["es_mean"]) for k in keys]
            nll_c1 = [float(tasks[k]["cells"][cell]["windows_c1"][win]["cycle_equal_summary"]["calibration"]["nll_mean"]) for k in keys]
            es_1s = [float(tasks[k]["cells"][cell]["windows_1step"][win]["cycle_equal_summary"]["es_mean"]) for k in keys]
            nll_1s = [float(tasks[k]["cells"][cell]["windows_1step"][win]["cycle_equal_summary"]["calibration"]["nll_mean"]) for k in keys]
            c_win_sum[win] = {
                "mean_trace_S_E": float(np.mean(se)),
                "mean_trace_D_mean": float(np.mean(dm)),
                "mean_trace_centered": float(np.mean(ctr)),
                "mean_es_c1": float(np.mean(es_c1)),
                "mean_nll_c1": float(np.mean(nll_c1)),
                "mean_es_1step": float(np.mean(es_1s)),
                "mean_nll_1step": float(np.mean(nll_1s)),
            }
        rhos = [float(tasks[k]["cells"][cell]["config"]["spectral_radius_final"]) for k in keys]
        kappas = [float(tasks[k]["cells"][cell]["config"]["kappa"]) for k in keys]
        cell_summary[cell] = {
            "mean_spectral_radius": float(np.mean(rhos)),
            "mean_kappa": float(np.mean(kappas)),
            "windows": c_win_sum,
        }

    direct_summary: dict[str, Any] = {}
    for hname in list(DIRECT_Y_BASELINE_HEADS) + [f"matched_{cell}_D222" for cell in CELL_ORDER]:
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
        "cells": cell_summary,
        "direct_W46_heads": direct_summary,
        "contrasts": contrasts_summary,
    }


def run_c2_late_target_baseline(
    replication_path: Path = DEFAULT_REPLICATION_RESULTS,
    c0_path: Path = DEFAULT_C0_RESULTS,
    c1_path: Path = DEFAULT_C1_RESULTS,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Execute full C2 2x2 factorial experiment across all 10 (record, fold) tasks."""
    prev_results = h6_core.strict_json_load(replication_path)
    c0_results = h6_core.strict_json_load(c0_path)
    c1_results = h6_core.strict_json_load(c1_path)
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
            print(f"[H6-C2] Running {key}...", flush=True)
            tasks[key] = evaluate_c2_task(
                rec=records_loaded[rid],
                b1_proto=b1_proto,
                prev_task=prev_results["tasks"][key],
                c0_task=c0_results["tasks"][key],
                c1_task=c1_results["tasks"][key],
                fold=fold,
            )

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c2_late_target_baseline.v1",
        "status": "ok",
        "primary_mean_criterion": "W_46 total MSE tr(S_E) in original frozen PCA coordinates",
        "distributional_calibration_rule": "1-step Q_x temperature T_1step on orig_cal1 followed by C1 scalar kappa on orig_cal6 raw W_46 9D joint NLL, propagated to all windows including H8 stress test (W_68)",
        "shared_setting_note": "Common RRR residual baseline uses D222 (D_step6) on orig_fit6, replacing older Arm3 D6h residual baseline.",
        "exploratory_replication_records": list(h6_late.REPLICATION_RECORDS),
        "reference_records": list(h6_late.REFERENCE_RECORDS),
        "cohort_summaries": {
            "exploratory_replication": _summarize_c2_cohort(tasks, "exploratory_replication"),
            "reference_baseline": _summarize_c2_cohort(tasks, "reference_baseline"),
        },
        "tasks": tasks,
    }
    output_path.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> None:
    payload = run_c2_late_target_baseline()
    for role in ("exploratory_replication", "reference_baseline"):
        cs = payload["cohort_summaries"][role]
        print(f"=== C2 {role} (n={cs['n_tasks']}) ===")
        for cell in CELL_ORDER:
            w46 = cs["cells"][cell]["windows"]["W_46"]
            w68 = cs["cells"][cell]["windows"]["W_68"]
            print(
                f"  {cell}: W46 tr(SE)={w46['mean_trace_S_E']:.4f} (Dm={w46['mean_trace_D_mean']:.4f}, "
                f"Ctr={w46['mean_trace_centered']:.4f}), ES_C1={w46['mean_es_c1']:.4f}, NLL_C1={w46['mean_nll_c1']:.4f} | "
                f"W68 tr(SE)={w68['mean_trace_S_E']:.4f}, ES_C1={w68['mean_es_c1']:.4f}"
            )


if __name__ == "__main__":
    main()
