"""C0 Matched-Driver-Basis Control Card (H6-C0-DRIVER-BASIS): align Arm4 direct W_{4:6} heads to the 222D 6-step VAR(2) driver basis."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_direct_6h_card as h6_dir
import h6_late_path_replication_card as h6_late
import h6_slow_subspace_card as h6_slow

DEFAULT_INPUT_RESULTS = h6_late.DEFAULT_OUTPUT_PATH
DEFAULT_OUTPUT_PATH = ROUND_DIR / "c0_driver_basis_results.json"

C0_DIRECT_W46_HEADS = (
    "Arm4_fullY_lagY_D222",
    "Arm4_fullY_lagXZ_D222",
    "Arm4_matched_xz_D222",
)
OLD_D98_HEAD_MAP = {
    "Arm4_fullY_lagY_D222": "Arm4_fullY_lagY_Ridge",
    "Arm4_fullY_lagXZ_D222": "Arm4_fullY_lagXZ_Ridge",
    "Arm4_matched_xz_D222": "Arm4_matched_xz_Ridge",
}
SUBSPACE_TOP_KS = (1, 2, 5, 10, 20, 30)


def build_driver_step6(
    u_nom: np.ndarray,
    origins: np.ndarray,
    first_frame: float,
    half_period: float,
) -> np.ndarray:
    """Build 222D 6-step concatenated driver matrix matching VAR(2) affine path expansion (6 x 37D)."""
    orig_arr = np.asarray(origins, dtype=np.int64)
    parts = [
        h6_core.b1_pipeline.driver_features(u_nom, orig_arr + j * h6_core.H, h6_core.H, first_frame, half_period)
        for j in range(h6_core.MACRO_STEPS)
    ]
    out = np.concatenate(parts, axis=1)
    if out.shape != (int(orig_arr.size), 222) or not np.isfinite(out).all():
        raise h6_core.H6Failure("invalid 222D D_step6 driver basis matrix", "nonfinite_data")
    return out


def compute_rrr_pca_subspace_overlap(
    *,
    y_perp_fin: np.ndarray,
    z_arc: Mapping[str, np.ndarray],
    edges: np.ndarray,
    fin_fit_rng: Sequence[int],
    fin_fit_slice: slice,
    ds_sel: int,
) -> dict[str, dict[str, float]]:
    """Measure fraction of RRR_perp projection energy captured by top-k standardized and raw Y_perp PCs."""
    orig_fit, cids_fit, _ = h6_core.enumerate_h6_origins(edges, fin_fit_rng)
    w_fit = h6_core.b1_pipeline.cycle_balanced_weights(cids_fit, fin_fit_rng)
    w_norm = h6_core.b1_core._weights(w_fit, orig_fit.size)

    sc_mean = np.asarray(z_arc["rrr_scaler_mean"], dtype=np.float64)
    sc_scale = np.asarray(z_arc["rrr_scaler_scale"], dtype=np.float64)
    w_proj = np.asarray(z_arc["rrr_W_proj"], dtype=np.float64)

    u_fit = (y_perp_fin[orig_fit] - sc_mean[None, :]) / sc_scale[None, :]
    cov_u = (u_fit * w_norm[:, None]).T @ u_fit
    cov_u = 0.5 * (cov_u + cov_u.T)
    _, evecs_std = np.linalg.eigh(cov_u)
    evecs_std = evecs_std[:, ::-1]
    q_w_std, _ = np.linalg.qr(w_proj)

    y_slice = y_perp_fin[fin_fit_slice]
    cov_raw = (y_slice.T @ y_slice) / float(y_slice.shape[0])
    cov_raw = 0.5 * (cov_raw + cov_raw.T)
    _, evecs_raw = np.linalg.eigh(cov_raw)
    evecs_raw = evecs_raw[:, ::-1]
    w_eff_raw = w_proj / sc_scale[:, None]
    q_w_raw, _ = np.linalg.qr(w_eff_raw)

    std_overlap: dict[str, float] = {}
    raw_overlap: dict[str, float] = {}
    for k in SUBSPACE_TOP_KS:
        kk = min(int(k), evecs_std.shape[1])
        proj_std = evecs_std[:, :kk].T @ q_w_std
        proj_raw = evecs_raw[:, :kk].T @ q_w_raw
        std_overlap[f"top_{k}"] = float(np.sum(proj_std * proj_std) / float(ds_sel))
        raw_overlap[f"top_{k}"] = float(np.sum(proj_raw * proj_raw) / float(ds_sel))
    return {"std_y_perp_pc_energy": std_overlap, "raw_y_perp_pc_energy": raw_overlap}


def _reconstruct_z_from_frozen_archive(y_perp: np.ndarray, z_arc: Mapping[str, np.ndarray]) -> np.ndarray:
    z_raw = ((y_perp - z_arc["rrr_scaler_mean"][None, :]) / z_arc["rrr_scaler_scale"][None, :]) @ z_arc["rrr_W_proj"]
    return (z_raw - z_arc["rrr_z_fit_mean"][None, :]) / z_arc["rrr_z_fit_sd"][None, :]


def _build_direct_stage_d222(
    *,
    y: np.ndarray,
    x_arr: np.ndarray,
    z_arr: np.ndarray,
    u_nom: np.ndarray,
    edges: np.ndarray,
    first_frame: float,
    half_period: float,
    ranges: Sequence[Sequence[int]],
) -> dict[str, Any]:
    pcs = [h6_core.enumerate_h6_origins(edges, cr) for cr in ranges]
    orig = np.concatenate([p[0] for p in pcs])
    cids = np.concatenate([p[1] for p in pcs])
    cnts = [int(p[0].size) for p in pcs]
    offs = np.cumsum([0] + cnts)
    sls = [slice(int(offs[i]), int(offs[i + 1])) for i in range(len(cnts))]

    d222 = build_driver_step6(u_nom, orig, first_frame, half_period)
    y_cur, y_prev = y[orig], y[orig - h6_core.H]
    x_cur, x_prev = x_arr[orig], x_arr[orig - h6_core.H]
    z_cur, z_prev = z_arr[orig], z_arr[orig - h6_core.H]
    tgt_w46 = np.concatenate([x_arr[orig + j * h6_core.H] for j in (4, 5, 6)], axis=1)
    return {
        "origins": orig,
        "cycle_ids": cids,
        "slices": sls,
        "target": tgt_w46,
        "inputs": {
            "Arm4_fullY_lagY_D222": np.column_stack((y_cur, y_prev, d222)),
            "Arm4_fullY_lagXZ_D222": np.column_stack((y_cur, x_prev, z_prev, d222)),
            "Arm4_matched_xz_D222": np.column_stack((x_cur, x_prev, z_cur, z_prev, d222)),
        },
    }


def evaluate_c0_task(
    *,
    rec: Mapping[str, Any],
    b1_proto: Mapping[str, Any],
    prev_task: Mapping[str, Any],
    fold: int,
) -> dict[str, Any]:
    record_id = rec["record_id"]
    y, u_nom, edges = rec["y"], rec["u_nom"], rec["edges"]
    first_frame, half_period = rec["first_frame"], rec["half_period"]

    archive_meta = prev_task["operator_archive"]
    npz_path = h6_core.ROOT / archive_meta["path"]
    actual_sha = h6_core.sha256_file(npz_path)
    if actual_sha != archive_meta["sha256"]:
        raise h6_core.H6Failure(f"frozen operator archive sha mismatch for {record_id}_fold_{fold}", "archive_sha_mismatch")

    fold_spec_base = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
    in_fit_rng = list(fold_spec_base["inner"]["fit_cycles"])
    in_cal_rng = list(fold_spec_base["inner"]["calibration_cycles"])
    in_val_rng = list(fold_spec_base["inner"]["validation_cycles"])
    fin_fit_rng = list(fold_spec_base["final"]["fit_cycles"])
    fin_cal_rng = list(fold_spec_base["final"]["calibration_cycles"])
    fin_tst_rng = list(prev_task["test_cycles"])

    in_fit_slice = slice(int(edges[0]), int(edges[in_fit_rng[1]]))
    fin_fit_slice = slice(int(edges[0]), int(edges[fin_fit_rng[1]]))

    with np.load(npz_path, allow_pickle=False) as z_file:
        z_arc = {k: z_file[k] for k in z_file.files}

    chart_fin = h6_core.b1_core.PCAChart(
        z_arc["pca_mean"],
        z_arc["pca_scale"],
        z_arc["pca_components"],
        z_arc["pca_eigenvalues"],
        int(rec["channels"]),
    )
    x_fin = chart_fin.transform(y)
    y_perp_fin = h6_slow.compute_orthogonal_complement(y, chart_fin)
    z_fin = _reconstruct_z_from_frozen_archive(y_perp_fin, z_arc)

    test_origins, test_cids, _ = h6_late.enumerate_common_8h_origins(edges, fin_tst_rng)
    if not np.array_equal(test_origins, z_arc["common_test_origins"]) or not np.array_equal(test_cids, z_arc["common_test_cycle_ids"]):
        raise h6_core.H6Failure(f"common test origin mismatch in {record_id}_fold_{fold}", "support_failure")

    tgt_test_w46 = np.concatenate([x_fin[test_origins + j * h6_core.H] for j in (4, 5, 6)], axis=1)
    d222_test = build_driver_step6(u_nom, test_origins, first_frame, half_period)

    # Verify frozen Arm3 static affine mean identity against K_D[9:18, :222] @ d222_test.T
    arm3_mean_w46_aff = (
        np.column_stack((x_fin[test_origins], x_fin[test_origins - h6_core.H])) @ z_arc["rrr_var2_K_x"][9:18].T
        + np.column_stack((z_fin[test_origins], z_fin[test_origins - h6_core.H])) @ z_arc["rrr_var2_K_z"][9:18].T
        + d222_test @ z_arc["rrr_var2_K_D"][9:18, :222].T
        + z_arc["rrr_var2_c_affine"][None, 9:18]
    )
    err_aff = tgt_test_w46 - arm3_mean_w46_aff
    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    stored_arm3_w46 = prev_task["arms"]["Arm3_rrr_var2"]["windows"]["W_46"]
    se_aff = float(np.mean([float(np.mean(np.sum(err_aff[test_cids == int(ck)] ** 2, axis=1))) for ck in cycle_keys]))
    max_arm3_replay_diff = abs(se_aff - float(stored_arm3_w46["cycle_equal_summary"]["mean_error"]["trace_S_E"]))
    if max_arm3_replay_diff > 1e-11:
        raise h6_core.H6Failure(f"frozen Arm3 replay diff {max_arm3_replay_diff} in {record_id}_fold_{fold}", "affine_replay_mismatch")

    # Inner frozen pipeline for Ridge regularization selection (same chart + RRR config as frozen Arm3/Arm4)
    arm3_cfg = prev_task["arms"]["Arm3_rrr_var2"]["config"]
    ds_sel = int(arm3_cfg["ds"])
    lam_sub = float(arm3_cfg["lambda_sub"])

    chart_in = h6_core.b1_core.PCAChart.fit(y[in_fit_slice])
    x_in = chart_in.transform(y)
    y_perp_in = h6_slow.compute_orthogonal_complement(y, chart_in)
    rrr_in = h6_late.fit_rrr_perp_with_state(
        y_perp=y_perp_in,
        x_all=x_in,
        u_nom=u_nom,
        edges=edges,
        fit_cycles=in_fit_rng,
        fit_frame_slice=in_fit_slice,
        first_frame=first_frame,
        half_period=half_period,
        lam=lam_sub,
        ds=ds_sel,
    )

    in_stage = _build_direct_stage_d222(
        y=y, x_arr=x_in, z_arr=rrr_in["z_all"], u_nom=u_nom, edges=edges,
        first_frame=first_frame, half_period=half_period, ranges=(in_fit_rng, in_cal_rng, in_val_rng),
    )
    fin_stage = _build_direct_stage_d222(
        y=y, x_arr=x_fin, z_arr=z_fin, u_nom=u_nom, edges=edges,
        first_frame=first_frame, half_period=half_period, ranges=(fin_fit_rng, fin_cal_rng, fin_tst_rng),
    )

    arm4_test_inputs = {
        "Arm4_fullY_lagY_D222": np.column_stack((y[test_origins], y[test_origins - h6_core.H], d222_test)),
        "Arm4_fullY_lagXZ_D222": np.column_stack((y[test_origins], x_fin[test_origins - h6_core.H], z_fin[test_origins - h6_core.H], d222_test)),
        "Arm4_matched_xz_D222": np.column_stack((x_fin[test_origins], x_fin[test_origins - h6_core.H], z_fin[test_origins], z_fin[test_origins - h6_core.H], d222_test)),
    }

    in_fit_sl, in_cal_sl, in_val_sl = in_stage["slices"]
    w_in = h6_core.b1_pipeline.cycle_balanced_weights(in_stage["cycle_ids"][in_fit_sl], in_fit_rng)
    fin_fit_sl, fin_cal_sl, _ = fin_stage["slices"]
    w_fin = h6_core.b1_pipeline.cycle_balanced_weights(fin_stage["cycle_ids"][fin_fit_sl], fin_fit_rng)

    d222_results: dict[str, Any] = {}
    for hname in C0_DIRECT_W46_HEADS:
        x_in_mat = in_stage["inputs"][hname]
        best_r: tuple[tuple[float, float], dict[str, Any]] | None = None
        for reg in h6_dir.RIDGE_LAMBDA_GRID:
            try:
                m_in = h6_core.b1_core.fit_gaussian_ridge(x_in_mat[in_fit_sl], in_stage["target"][in_fit_sl], w_in, float(reg))
                t_in, cal_nll_in = h6_slow._select_temp_cov(
                    in_stage["target"][in_cal_sl], m_in.predict(x_in_mat[in_cal_sl]), m_in.covariance,
                    in_stage["cycle_ids"][in_cal_sl], in_cal_rng, f"{hname} inner T",
                )
                val_nll = h6_core.b1_pipeline._cycle_equal_mean(
                    -m_in.logpdf(x_in_mat[in_val_sl], in_stage["target"][in_val_sl], t_in),
                    in_stage["cycle_ids"][in_val_sl], in_val_rng,
                )
                key = (val_nll, -float(reg))
                if best_r is None or key < best_r[0]:
                    best_r = (key, {"lambda": float(reg), "T_inner": t_in, "inner_cal_nll": cal_nll_in, "inner_val_nll": val_nll})
            except h6_core.b1_core.NumericalFailure:
                continue
        if best_r is None:
            raise h6_core.H6Failure(f"no valid C0 Ridge candidate for {hname} in {record_id}_{fold}", "no_valid_candidate")
        sel_r = best_r[1]

        x_fin_mat = fin_stage["inputs"][hname]
        m_fin = h6_core.b1_core.fit_gaussian_ridge(x_fin_mat[fin_fit_sl], fin_stage["target"][fin_fit_sl], w_fin, float(sel_r["lambda"]))
        t_fin, cal_nll_fin = h6_slow._select_temp_cov(
            fin_stage["target"][fin_cal_sl], m_fin.predict(x_fin_mat[fin_cal_sl]), m_fin.covariance,
            fin_stage["cycle_ids"][fin_cal_sl], fin_cal_rng, f"{hname} final T",
        )
        boundary = bool(t_fin == h6_late.TEMPERATURE_GRID[0] or t_fin == h6_late.TEMPERATURE_GRID[-1])

        tst_pred_9 = m_fin.predict(arm4_test_inputs[hname])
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
        d222_results[hname] = {
            "config": {**sel_r, "input_dim": int(x_fin_mat.shape[1]), "T_final": t_fin, "final_cal_nll": cal_nll_fin, "temperature_at_boundary": boundary},
            "W_46": res_w46,
        }

    stored_arm1_w46 = prev_task["arms"]["Arm1_state_h"]["windows"]["W_46"]
    stored_d98_arms = prev_task["arms"]["Arm4_direct_W46"]
    paired_w46 = {
        "Arm3_rrr_var2__minus__Arm4_matched_xz_D222": h6_late._paired_diff(stored_arm3_w46, d222_results["Arm4_matched_xz_D222"]["W_46"], cycle_keys),
        "Arm3_rrr_var2__minus__Arm4_fullY_lagY_D222": h6_late._paired_diff(stored_arm3_w46, d222_results["Arm4_fullY_lagY_D222"]["W_46"], cycle_keys),
        "Arm3_rrr_var2__minus__Arm4_fullY_lagXZ_D222": h6_late._paired_diff(stored_arm3_w46, d222_results["Arm4_fullY_lagXZ_D222"]["W_46"], cycle_keys),
        "Arm4_matched_xz_D222__minus__Arm1_state_h": h6_late._paired_diff(d222_results["Arm4_matched_xz_D222"]["W_46"], stored_arm1_w46, cycle_keys),
        "Arm4_fullY_lagY_D222__minus__Arm1_state_h": h6_late._paired_diff(d222_results["Arm4_fullY_lagY_D222"]["W_46"], stored_arm1_w46, cycle_keys),
        "Arm4_matched_xz_D222__minus__Arm4_matched_xz_Ridge": h6_late._paired_diff(d222_results["Arm4_matched_xz_D222"]["W_46"], stored_d98_arms["Arm4_matched_xz_Ridge"]["W_46"], cycle_keys),
        "Arm4_fullY_lagY_D222__minus__Arm4_fullY_lagY_Ridge": h6_late._paired_diff(d222_results["Arm4_fullY_lagY_D222"]["W_46"], stored_d98_arms["Arm4_fullY_lagY_Ridge"]["W_46"], cycle_keys),
        "Arm4_fullY_lagXZ_D222__minus__Arm4_fullY_lagXZ_Ridge": h6_late._paired_diff(d222_results["Arm4_fullY_lagXZ_D222"]["W_46"], stored_d98_arms["Arm4_fullY_lagXZ_Ridge"]["W_46"], cycle_keys),
    }

    subspace_overlap = compute_rrr_pca_subspace_overlap(
        y_perp_fin=y_perp_fin,
        z_arc=z_arc,
        edges=edges,
        fin_fit_rng=fin_fit_rng,
        fin_fit_slice=fin_fit_slice,
        ds_sel=ds_sel,
    )

    return {
        "record_id": str(record_id),
        "cohort_role": prev_task["cohort_role"],
        "outer_fold": int(fold),
        "test_cycles": fin_tst_rng,
        "common_8h_origin_count": int(test_origins.size),
        "frozen_archive_verified": {"path": archive_meta["path"], "sha256": actual_sha, "arm3_w46_mean_se_replay_diff": max_arm3_replay_diff},
        "frozen_arm1_W46_ref": stored_arm1_w46["cycle_equal_summary"],
        "frozen_arm3_W46_ref": stored_arm3_w46["cycle_equal_summary"],
        "frozen_arm4_D98_W46_ref": {OLD_D98_HEAD_MAP[k]: stored_d98_arms[OLD_D98_HEAD_MAP[k]]["W_46"]["cycle_equal_summary"] for k in C0_DIRECT_W46_HEADS},
        "arms_D222": d222_results,
        "paired_comparisons_W46": paired_w46,
        "rrr_pca_subspace_overlap": subspace_overlap,
    }


def _summarize_cohort(tasks: Mapping[str, Any], role: str) -> dict[str, Any]:
    keys = [k for k, v in tasks.items() if v["cohort_role"] == role]
    cmp_names = list(tasks[keys[0]]["paired_comparisons_W46"].keys())
    summary: dict[str, Any] = {"task_keys": keys, "n_tasks": len(keys), "comparisons": {}}
    for cname in cmp_names:
        des = [float(tasks[k]["paired_comparisons_W46"][cname]["cycle_equal_delta_es_mean"]) for k in keys]
        dnll = [float(tasks[k]["paired_comparisons_W46"][cname]["cycle_equal_delta_nll_mean"]) for k in keys]
        dse = [float(tasks[k]["paired_comparisons_W46"][cname]["cycle_equal_delta_trace_S_E"]) for k in keys]
        ddm = [float(tasks[k]["paired_comparisons_W46"][cname]["cycle_equal_delta_trace_D_mean"]) for k in keys]
        dctr = [se - dm for se, dm in zip(dse, ddm)]
        summary["comparisons"][cname] = {
            "es_neg_tasks": int(sum(x < 0.0 for x in des)),
            "nll_neg_tasks": int(sum(x < 0.0 for x in dnll)),
            "se_neg_tasks": int(sum(x < 0.0 for x in dse)),
            "ctr_neg_tasks": int(sum(x < 0.0 for x in dctr)),
            "mean_delta_es": float(np.mean(des)),
            "mean_delta_nll": float(np.mean(dnll)),
            "mean_delta_trace_S_E": float(np.mean(dse)),
            "mean_delta_trace_D_mean": float(np.mean(ddm)),
            "mean_delta_trace_centered": float(np.mean(dctr)),
            "per_task_delta_es": {k: tasks[k]["paired_comparisons_W46"][cname]["cycle_equal_delta_es_mean"] for k in keys},
        }
    return summary


def run_c0_driver_basis(
    input_path: Path = DEFAULT_INPUT_RESULTS,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    prev_results = h6_core.strict_json_load(input_path)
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
            print(f"[H6-C0] Running {key}...", flush=True)
            tasks[key] = evaluate_c0_task(
                rec=records_loaded[rid],
                b1_proto=b1_proto,
                prev_task=prev_results["tasks"][key],
                fold=fold,
            )

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c0_driver_basis.v1",
        "status": "ok",
        "source_results_path": input_path.relative_to(h6_core.ROOT).as_posix(),
        "source_results_sha256": h6_core.sha256_file(input_path),
        "primary_target": "W_46 (steps 4..6, ~20-30s) joint 9D Energy Score under identical 222D 6-step driver basis D_step6",
        "exploratory_replication_records": list(h6_late.REPLICATION_RECORDS),
        "reference_records": list(h6_late.REFERENCE_RECORDS),
        "cohort_summaries": {
            "exploratory_replication": _summarize_cohort(tasks, "exploratory_replication"),
            "reference_baseline": _summarize_cohort(tasks, "reference_baseline"),
        },
        "tasks": tasks,
    }
    output_path.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    res = run_c0_driver_basis()
    print(json.dumps(res["cohort_summaries"], indent=2, ensure_ascii=False))
