"""C1 Frozen-Mean Multistep Calibration Card (H6-C1-MULTISTEP-CALIBRATION): fit single scalar kappa (Q' = kappa * Q) on raw calibration W_{4:6} NLL and propagate unchanged across all windows."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import types
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_c0_driver_basis_card as h6_c0
import h6_core
import h6_damped_debias_card as h6_damp
import h6_error_decomposition as h6_dec
import h6_late_path_replication_card as h6_late
import h6_slow_subspace_card as h6_slow

DEFAULT_LATE_PATH_RESULTS = h6_late.DEFAULT_OUTPUT_PATH
DEFAULT_C0_RESULTS = h6_c0.DEFAULT_OUTPUT_PATH
DEFAULT_OUTPUT_PATH = ROUND_DIR / "c1_multistep_calibration_results.json"

RECURSIVE_ARMS = ("Arm1_state_h", "Arm2_state_h_M29", "Arm3_rrr_var2")
WINDOWS = h6_late.WINDOWS


def _propagate_k_step_x_means(
    *,
    A_d: np.ndarray,
    B_d: np.ndarray,
    G_d: np.ndarray,
    b_d: np.ndarray,
    state_all: np.ndarray,
    u_nom: np.ndarray,
    origins: np.ndarray,
    first_frame: float,
    half_period: float,
    steps: int,
) -> np.ndarray:
    """Roll forward deterministic K-step x-marginal means for generic d-D VAR(2)."""
    d = A_d.shape[0]
    idx_x = h6_late._x_idx_steps(d, steps)
    dummy_q = np.eye(d, dtype=np.float64) * 1e-6
    means = np.empty((int(origins.size), 3 * steps), dtype=np.float64)
    for i, u_val in enumerate(origins):
        u = int(u_val)
        step_orig = np.asarray([u + j * h6_core.H for j in range(steps)], dtype=np.int64)
        drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, h6_core.H, first_frame, half_period)
        offs = b_d[None, :] + drv @ G_d.T
        mu_full, _ = h6_late.propagate_var2_k_step_generic(A_d, B_d, dummy_q, state_all[u], state_all[u - h6_core.H], offs, steps)
        means[i] = mu_full[idx_x]
    return means


def _apply_m29_debias_shift(
    *,
    arm1_means: np.ndarray,
    x_fin: np.ndarray,
    u_nom: np.ndarray,
    z_arc: Mapping[str, np.ndarray],
    e_past: np.ndarray,
    origins: np.ndarray,
    first_frame: float,
    half_period: float,
    steps: int,
) -> np.ndarray:
    aff_ns = types.SimpleNamespace(A=z_arc["state_h_A"], B=z_arc["state_h_B"], G=z_arc["state_h_G"], b=z_arc["state_h_b"])
    b29 = h6_damp.causal_past_innovation_bias_general(x_fin, u_nom, aff_ns, first_frame, half_period, origins, "flat_29", e_past)
    linv = h6_dec.build_impulse_response_matrix(z_arc["state_h_A"], z_arc["state_h_B"], steps)
    gamma = float(z_arc["m29_gamma"][0])
    alpha = float(z_arc["m29_alpha"][0])
    gammas = np.asarray([gamma ** j for j in range(steps)], dtype=np.float64)
    op = linv @ np.kron(gammas[:, None], np.eye(3, dtype=np.float64))
    return arm1_means + alpha * (b29 @ op.T)


def _eval_cal_nll(targets: np.ndarray, means: np.ndarray, cov: np.ndarray, cids: np.ndarray, cycle_range: Sequence[int]) -> float:
    chol = np.linalg.cholesky(h6_core.b1_core._require_spd(cov, "C1 cal W_46 cov"))
    nll = -h6_core.b1_core._logpdf_cholesky(targets, means, chol)
    return h6_core.b1_pipeline._cycle_equal_mean(nll, cids, cycle_range)


def _mean_error_max_diff(new_win: Mapping[str, Any], old_win: Mapping[str, Any]) -> float:
    n_me = new_win["cycle_equal_summary"]["mean_error"]
    o_me = old_win["cycle_equal_summary"]["mean_error"]
    return max(abs(float(n_me[k]) - float(o_me[k])) for k in ("trace_S_E", "trace_D_mean", "trace_centered"))


def evaluate_c1_task(
    *,
    rec: Mapping[str, Any],
    b1_proto: Mapping[str, Any],
    prev_task: Mapping[str, Any],
    c0_task: Mapping[str, Any],
    fold: int,
) -> dict[str, Any]:
    record_id = rec["record_id"]
    y, u_nom, edges = rec["y"], rec["u_nom"], rec["edges"]
    first_frame, half_period = rec["first_frame"], rec["half_period"]

    archive_meta = prev_task["operator_archive"]
    npz_path = h6_core.ROOT / archive_meta["path"]
    actual_sha = h6_core.sha256_file(npz_path)
    if actual_sha != archive_meta["sha256"]:
        raise h6_core.H6Failure(f"frozen archive sha mismatch in {record_id}_fold_{fold}", "archive_sha_mismatch")

    fold_spec_base = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
    fin_cal_rng = list(fold_spec_base["final"]["calibration_cycles"])
    fin_tst_rng = list(prev_task["test_cycles"])

    with np.load(npz_path, allow_pickle=False) as z_file:
        z_arc = {k: z_file[k] for k in z_file.files}

    chart_fin = h6_core.b1_core.PCAChart(
        z_arc["pca_mean"], z_arc["pca_scale"], z_arc["pca_components"], z_arc["pca_eigenvalues"], int(rec["channels"])
    )
    x_fin = chart_fin.transform(y)
    y_perp_fin = h6_slow.compute_orthogonal_complement(y, chart_fin)
    z_fin = h6_c0._reconstruct_z_from_frozen_archive(y_perp_fin, z_arc)
    state_fin = np.column_stack((x_fin, z_fin))
    d_sel = state_fin.shape[1]
    idx_24 = h6_late._x_idx_steps(d_sel, h6_late.STRESS_STEPS)

    test_origins, test_cids, _ = h6_late.enumerate_common_8h_origins(edges, fin_tst_rng)
    if not np.array_equal(test_origins, z_arc["common_test_origins"]) or not np.array_equal(test_cids, z_arc["common_test_cycle_ids"]):
        raise h6_core.H6Failure(f"common test origin mismatch in {record_id}_fold_{fold}", "support_failure")

    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    tgt_24 = np.concatenate([x_fin[test_origins + (j + 1) * h6_core.H] for j in range(h6_late.STRESS_STEPS)], axis=1)
    targets_by_win = {w: tgt_24[:, s0:s1] for w, (s0, s1) in WINDOWS.items()}

    # Pre-kappa (1-step calibrated) 8-step covariances
    _, arm1_cov24_scaled = h6_late.propagate_var2_k_step_generic(
        z_arc["state_h_A"], z_arc["state_h_B"], z_arc["state_h_Q_scaled"], np.zeros(3), np.zeros(3), np.zeros((h6_late.STRESS_STEPS, 3)), h6_late.STRESS_STEPS
    )
    _, arm3_cov_full8_scaled = h6_late.propagate_var2_k_step_generic(
        z_arc["rrr_var2_A"], z_arc["rrr_var2_B"], z_arc["rrr_var2_Q_scaled"], np.zeros(d_sel), np.zeros(d_sel), np.zeros((h6_late.STRESS_STEPS, d_sel)), h6_late.STRESS_STEPS
    )
    arm3_cov24_scaled = h6_core.b1_core._require_spd(arm3_cov_full8_scaled[np.ix_(idx_24, idx_24)], "Arm3 scaled cov24")

    # Calibration 6h origins (raw calibration residuals on W_{4:6})
    orig_cal6, cids_cal6, _ = h6_core.enumerate_h6_origins(edges, fin_cal_rng)
    tgt_cal_w46 = np.concatenate([x_fin[orig_cal6 + j * h6_core.H] for j in (4, 5, 6)], axis=1)

    aff_ns = types.SimpleNamespace(A=z_arc["state_h_A"], B=z_arc["state_h_B"], G=z_arc["state_h_G"], b=z_arc["state_h_b"])
    e_past = h6_damp._compute_past_one_step_innovations(x_fin, u_nom, aff_ns, first_frame, half_period)

    mu1_cal18 = _propagate_k_step_x_means(
        A_d=z_arc["state_h_A"], B_d=z_arc["state_h_B"], G_d=z_arc["state_h_G"], b_d=z_arc["state_h_b"],
        state_all=x_fin, u_nom=u_nom, origins=orig_cal6, first_frame=first_frame, half_period=half_period, steps=h6_core.MACRO_STEPS,
    )
    mu2_cal18 = _apply_m29_debias_shift(
        arm1_means=mu1_cal18, x_fin=x_fin, u_nom=u_nom, z_arc=z_arc, e_past=e_past,
        origins=orig_cal6, first_frame=first_frame, half_period=half_period, steps=h6_core.MACRO_STEPS,
    )
    mu3_cal18 = _propagate_k_step_x_means(
        A_d=z_arc["rrr_var2_A"], B_d=z_arc["rrr_var2_B"], G_d=z_arc["rrr_var2_G"], b_d=z_arc["rrr_var2_b"],
        state_all=state_fin, u_nom=u_nom, origins=orig_cal6, first_frame=first_frame, half_period=half_period, steps=h6_core.MACRO_STEPS,
    )

    mu1_tst24 = _propagate_k_step_x_means(
        A_d=z_arc["state_h_A"], B_d=z_arc["state_h_B"], G_d=z_arc["state_h_G"], b_d=z_arc["state_h_b"],
        state_all=x_fin, u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
    )
    mu2_tst24 = _apply_m29_debias_shift(
        arm1_means=mu1_tst24, x_fin=x_fin, u_nom=u_nom, z_arc=z_arc, e_past=e_past,
        origins=test_origins, first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
    )
    mu3_tst24 = _propagate_k_step_x_means(
        A_d=z_arc["rrr_var2_A"], B_d=z_arc["rrr_var2_B"], G_d=z_arc["rrr_var2_G"], b_d=z_arc["rrr_var2_b"],
        state_all=state_fin, u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
    )

    arm_specs = {
        "Arm1_state_h": {
            "cal_mean9": mu1_cal18[:, 9:18],
            "tst_mean24": mu1_tst24,
            "cov24_scaled": arm1_cov24_scaled,
            "t_1step": float(z_arc["state_h_T_final"][0]),
            "A": z_arc["state_h_A"],
            "B": z_arc["state_h_B"],
            "Q_scaled": z_arc["state_h_Q_scaled"],
            "x_only": True,
        },
        "Arm2_state_h_M29": {
            "cal_mean9": mu2_cal18[:, 9:18],
            "tst_mean24": mu2_tst24,
            "cov24_scaled": arm1_cov24_scaled,
            "t_1step": float(z_arc["state_h_T_final"][0]),
            "A": z_arc["state_h_A"],
            "B": z_arc["state_h_B"],
            "Q_scaled": z_arc["state_h_Q_scaled"],
            "x_only": True,
        },
        "Arm3_rrr_var2": {
            "cal_mean9": mu3_cal18[:, 9:18],
            "tst_mean24": mu3_tst24,
            "cov24_scaled": arm3_cov24_scaled,
            "t_1step": float(z_arc["rrr_var2_T_final_1step"][0]),
            "A": z_arc["rrr_var2_A"],
            "B": z_arc["rrr_var2_B"],
            "Q_scaled": z_arc["rrr_var2_Q_scaled"],
            "x_only": False,
        },
    }

    arms_c1: dict[str, Any] = {}
    within_arm_diff: dict[str, Any] = {w: {} for w in WINDOWS}
    max_me_diff_overall = 0.0
    max_cov_scale_diff_overall = 0.0

    for mname, spec in arm_specs.items():
        cov_cal9 = spec["cov24_scaled"][9:18, 9:18]
        nll_cal_k1 = _eval_cal_nll(tgt_cal_w46, spec["cal_mean9"], cov_cal9, cids_cal6, fin_cal_rng)
        kappa, nll_cal_c1 = h6_slow._select_temp_cov(
            tgt_cal_w46, spec["cal_mean9"], cov_cal9, cids_cal6, fin_cal_rng, f"{mname} C1 kappa"
        )
        # Verify Q' = kappa * Q_scaled propagated analytically matches kappa * cov24_scaled
        q_prime = float(kappa) * spec["Q_scaled"]
        d_arm = spec["A"].shape[0]
        _, cov_full_prime = h6_late.propagate_var2_k_step_generic(
            spec["A"], spec["B"], q_prime, np.zeros(d_arm), np.zeros(d_arm), np.zeros((h6_late.STRESS_STEPS, d_arm)), h6_late.STRESS_STEPS
        )
        cov24_prime = cov_full_prime if spec["x_only"] else cov_full_prime[np.ix_(idx_24, idx_24)]
        scale_diff = float(np.max(np.abs(cov24_prime - float(kappa) * spec["cov24_scaled"])))
        max_cov_scale_diff_overall = max(max_cov_scale_diff_overall, scale_diff)
        if scale_diff > 1e-11:
            raise h6_core.H6Failure(f"covariance scaling mismatch {scale_diff} for {mname} in {record_id}_{fold}", "cov_scale_error")

        c1_windows: dict[str, Any] = {}
        max_arm_me_diff = 0.0
        for w, (s0, s1) in WINDOWS.items():
            cov_w_c1 = h6_core.b1_core._require_spd(cov24_prime[s0:s1, s0:s1], f"{mname} C1 {w}")
            res_w, _ = h6_late._evaluate_window_gaussian(
                targets=targets_by_win[w],
                means=spec["tst_mean24"][:, s0:s1],
                cov=cov_w_c1,
                origins=test_origins,
                cycle_ids=test_cids,
                cycle_range=fin_tst_rng,
                record_id=record_id,
                fold=fold,
                model_tag=mname,  # exact same PCG64 seed tag as baseline for paired variance reduction
                window_tag=w,
            )
            old_w = prev_task["arms"][mname]["windows"][w]
            me_diff = _mean_error_max_diff(res_w, old_w)
            max_arm_me_diff = max(max_arm_me_diff, me_diff)
            max_me_diff_overall = max(max_me_diff_overall, me_diff)
            if me_diff > 1e-12:
                raise h6_core.H6Failure(f"C1 frozen-mean invariant violated in {record_id}_{fold} {mname} {w}: {me_diff}", "mean_invariant_error")

            pdiff = h6_late._paired_diff(res_w, old_w, cycle_keys)
            n_cal = res_w["cycle_equal_summary"]["calibration"]
            o_cal = old_w["cycle_equal_summary"]["calibration"]
            pdiff["delta_trace_Sigma"] = float(n_cal["trace_Sigma"]) - float(o_cal["trace_Sigma"])
            pdiff["delta_coverage_50"] = float(n_cal["coverage_50"]) - float(o_cal["coverage_50"])
            pdiff["delta_coverage_80"] = float(n_cal["coverage_80"]) - float(o_cal["coverage_80"])
            pdiff["delta_coverage_90"] = float(n_cal["coverage_90"]) - float(o_cal["coverage_90"])
            within_arm_diff[w][f"{mname}_C1__minus__orig"] = pdiff
            c1_windows[w] = res_w

        t_1step = spec["t_1step"]
        t_eff = float(kappa) * t_1step
        at_bnd = bool(kappa == h6_slow.TEMPERATURE_GRID[0] or kappa == h6_slow.TEMPERATURE_GRID[-1])
        arms_c1[mname] = {
            "config": {
                "kappa": float(kappa),
                "t_1step": t_1step,
                "t_effective": t_eff,
                "cal_w46_orig_origins": int(orig_cal6.size),
                "cal_w46_nll_kappa1": float(nll_cal_k1),
                "cal_w46_nll_c1": float(nll_cal_c1),
                "kappa_at_boundary": at_bnd,
                "propagated_to_all_windows": True,
                "max_mean_error_diff": max_arm_me_diff,
                "max_cov_scale_diff": scale_diff,
            },
            "windows": c1_windows,
        }

    # Between-arm comparisons under C1 (and vs frozen C0 Arm4 D222 heads on W_46)
    between_arm_c1: dict[str, Any] = {}
    for w in WINDOWS:
        between_arm_c1[w] = {
            "Arm3_C1__minus__Arm1_C1": h6_late._paired_diff(arms_c1["Arm3_rrr_var2"]["windows"][w], arms_c1["Arm1_state_h"]["windows"][w], cycle_keys),
            "Arm3_C1__minus__Arm2_C1": h6_late._paired_diff(arms_c1["Arm3_rrr_var2"]["windows"][w], arms_c1["Arm2_state_h_M29"]["windows"][w], cycle_keys),
            "Arm2_C1__minus__Arm1_C1": h6_late._paired_diff(arms_c1["Arm2_state_h_M29"]["windows"][w], arms_c1["Arm1_state_h"]["windows"][w], cycle_keys),
        }
    d222_heads = c0_task["arms_D222"]
    for hname in h6_c0.C0_DIRECT_W46_HEADS:
        between_arm_c1["W_46"][f"Arm3_C1__minus__{hname}"] = h6_late._paired_diff(
            arms_c1["Arm3_rrr_var2"]["windows"]["W_46"], d222_heads[hname]["W_46"], cycle_keys
        )

    return {
        "record_id": str(record_id),
        "cohort_role": prev_task["cohort_role"],
        "outer_fold": int(fold),
        "test_cycles": fin_tst_rng,
        "common_8h_origin_count": int(test_origins.size),
        "frozen_archive_verified": {
            "path": archive_meta["path"],
            "sha256": actual_sha,
            "max_mean_error_diff": max_me_diff_overall,
            "max_cov_scale_diff": max_cov_scale_diff_overall,
        },
        "arms_C1": arms_c1,
        "within_arm_c1_minus_orig": within_arm_diff,
        "between_arm_c1": between_arm_c1,
    }


def _summarize_c1_cohort(tasks: Mapping[str, Any], role: str) -> dict[str, Any]:
    keys = [k for k, v in tasks.items() if v["cohort_role"] == role]
    n_t = len(keys)

    within_summary: dict[str, Any] = {}
    for w in WINDOWS:
        within_summary[w] = {}
        for cname in tasks[keys[0]]["within_arm_c1_minus_orig"][w].keys():
            rows = [tasks[k]["within_arm_c1_minus_orig"][w][cname] for k in keys]
            des = [float(r["cycle_equal_delta_es_mean"]) for r in rows]
            dnll = [float(r["cycle_equal_delta_nll_mean"]) for r in rows]
            dse = [float(r["cycle_equal_delta_trace_S_E"]) for r in rows]
            dsig = [float(r["delta_trace_Sigma"]) for r in rows]
            dcov90 = [float(r["delta_coverage_90"]) for r in rows]
            within_summary[w][cname] = {
                "es_neg_tasks": int(sum(x < 0.0 for x in des)),
                "nll_neg_tasks": int(sum(x < 0.0 for x in dnll)),
                "mean_delta_es": float(np.mean(des)),
                "mean_delta_nll": float(np.mean(dnll)),
                "max_abs_delta_trace_S_E": float(max(abs(x) for x in dse)),
                "mean_delta_trace_Sigma": float(np.mean(dsig)),
                "mean_delta_coverage_90": float(np.mean(dcov90)),
                "per_task_delta_nll": {k: float(tasks[k]["within_arm_c1_minus_orig"][w][cname]["cycle_equal_delta_nll_mean"]) for k in keys},
                "per_task_delta_es": {k: float(tasks[k]["within_arm_c1_minus_orig"][w][cname]["cycle_equal_delta_es_mean"]) for k in keys},
            }

    between_summary: dict[str, Any] = {}
    for w in WINDOWS:
        between_summary[w] = {}
        for cname in tasks[keys[0]]["between_arm_c1"][w].keys():
            rows = [tasks[k]["between_arm_c1"][w][cname] for k in keys]
            des = [float(r["cycle_equal_delta_es_mean"]) for r in rows]
            dnll = [float(r["cycle_equal_delta_nll_mean"]) for r in rows]
            dse = [float(r["cycle_equal_delta_trace_S_E"]) for r in rows]
            between_summary[w][cname] = {
                "es_neg_tasks": int(sum(x < 0.0 for x in des)),
                "nll_neg_tasks": int(sum(x < 0.0 for x in dnll)),
                "se_neg_tasks": int(sum(x < 0.0 for x in dse)),
                "mean_delta_es": float(np.mean(des)),
                "mean_delta_nll": float(np.mean(dnll)),
                "mean_delta_trace_S_E": float(np.mean(dse)),
                "per_task_delta_es": {k: float(tasks[k]["between_arm_c1"][w][cname]["cycle_equal_delta_es_mean"]) for k in keys},
                "per_task_delta_nll": {k: float(tasks[k]["between_arm_c1"][w][cname]["cycle_equal_delta_nll_mean"]) for k in keys},
            }

    return {"task_keys": keys, "n_tasks": n_t, "within_arm": within_summary, "between_arm": between_summary}


def run_c1_multistep_calibration(
    late_path_results: Path = DEFAULT_LATE_PATH_RESULTS,
    c0_results_path: Path = DEFAULT_C0_RESULTS,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    prev_res = h6_core.strict_json_load(late_path_results)
    c0_res = h6_core.strict_json_load(c0_results_path)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()
    records_loaded = {rid: h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto) for rid in h6_late.ALL_RECORDS}

    tasks: dict[str, Any] = {}
    for rid in h6_late.ALL_RECORDS:
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C1] Running {key}...", flush=True)
            tasks[key] = evaluate_c1_task(
                rec=records_loaded[rid],
                b1_proto=b1_proto,
                prev_task=prev_res["tasks"][key],
                c0_task=c0_res["tasks"][key],
                fold=fold,
            )

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c1_multistep_calibration.v1",
        "status": "ok",
        "source_late_path_sha256": h6_core.sha256_file(late_path_results),
        "source_c0_sha256": h6_core.sha256_file(c0_results_path),
        "calibration_rule": "Fit single scalar kappa (Q' = kappa * Q_scaled) on final.calibration 6h raw residual joint 9D W_{4:6} NLL; propagate exact kappa across W_{1:3}, W_{1:6}, W_{4:6}, W_{6:8} with frozen means",
        "exploratory_replication_records": list(h6_late.REPLICATION_RECORDS),
        "reference_records": list(h6_late.REFERENCE_RECORDS),
        "cohort_summaries": {
            "exploratory_replication": _summarize_c1_cohort(tasks, "exploratory_replication"),
            "reference_baseline": _summarize_c1_cohort(tasks, "reference_baseline"),
        },
        "tasks": tasks,
    }
    output_path.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    res = run_c1_multistep_calibration()
    print(json.dumps(res["cohort_summaries"], indent=2, ensure_ascii=False))
