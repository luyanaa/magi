"""Read-only algebraic decomposition of frozen H6 rollout error and 1-step innovations."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core

DEFAULT_RUN_DIR = ROUND_DIR / "runs" / "rollout_h6_20261116T053253200676Z_f569117fe0"
DEFAULT_OUTPUT_PATH = ROUND_DIR / "error_decomposition_summary.json"


def build_impulse_response_matrix(A: np.ndarray, B: np.ndarray, steps: int = h6_core.MACRO_STEPS) -> np.ndarray:
    """Construct the (3*steps, 3*steps) block lower-triangular matrix L^{-1} with Psi_{m-j} blocks."""
    psi: list[np.ndarray] = [np.eye(3, dtype=np.float64)]
    if steps > 1:
        psi.append(np.asarray(A, dtype=np.float64).copy())
    for k in range(2, steps):
        psi.append(A @ psi[k - 1] + B @ psi[k - 2])
    linv = np.zeros((3 * steps, 3 * steps), dtype=np.float64)
    for m in range(steps):
        for j in range(m + 1):
            linv[3 * m : 3 * (m + 1), 3 * j : 3 * (j + 1)] = psi[m - j]
    return linv


def decompose_cycle_second_moment(
    rollout_errors: np.ndarray,
    innovations: np.ndarray,
    linv: np.ndarray,
    Q: np.ndarray,
    state_cov: np.ndarray,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Decompose S_E - Sigma_W into exact D_mean, D_var, and D_corr components."""
    n_c = rollout_errors.shape[0]
    steps = h6_core.MACRO_STEPS
    e_flat = innovations.reshape(n_c, 3 * steps)
    err_flat = rollout_errors.reshape(n_c, 3 * steps)

    s_err = (err_flat.T @ err_flat) / float(n_c)
    delta_s = s_err - state_cov

    e_mean = np.mean(e_flat, axis=0)
    e_centered = e_flat - e_mean[None, :]
    sigma_e = (e_centered.T @ e_centered) / float(n_c)

    sigma_e_diag = np.zeros_like(sigma_e)
    for j in range(steps):
        sl = slice(3 * j, 3 * (j + 1))
        sigma_e_diag[sl, sl] = sigma_e[sl, sl]
    sigma_e_cross = sigma_e - sigma_e_diag

    q_block = np.kron(np.eye(steps, dtype=np.float64), Q)
    mean_err_vec = linv @ e_mean
    d_mean = np.outer(mean_err_vec, mean_err_vec)
    d_var = linv @ (sigma_e_diag - q_block) @ linv.T
    d_corr = linv @ sigma_e_cross @ linv.T

    recon_diff = float(np.max(np.abs(delta_s - (d_mean + d_var + d_corr))))
    if recon_diff > tolerance:
        raise h6_core.H6Failure(
            f"cycle 3-term second-moment decomposition exceeded tolerance: {recon_diff}",
            "decomposition_identity_failure",
            {"max_abs_diff": recon_diff},
        )

    per_step = []
    for m in range(steps):
        sl = slice(3 * m, 3 * (m + 1))
        tr_se = float(np.trace(s_err[sl, sl]))
        tr_sw = float(np.trace(state_cov[sl, sl]))
        tr_ex = float(np.trace(delta_s[sl, sl]))
        tr_dm = float(np.trace(d_mean[sl, sl]))
        tr_dv = float(np.trace(d_var[sl, sl]))
        tr_dc = float(np.trace(d_corr[sl, sl]))
        tr_ej_obs = float(np.trace(sigma_e[sl, sl]))
        tr_q = float(np.trace(Q))
        e_mean_step = e_mean[sl]
        per_step.append({
            "step": m + 1,
            "horizon_frames": (m + 1) * h6_core.H,
            "trace_S_E": tr_se,
            "trace_Sigma_W": tr_sw,
            "trace_excess": tr_ex,
            "trace_D_mean": tr_dm,
            "trace_D_var": tr_dv,
            "trace_D_corr": tr_dc,
            "trace_identity_abs_diff": abs(tr_ex - (tr_dm + tr_dv + tr_dc)),
            "one_step_mean_norm_sq": float(e_mean_step @ e_mean_step),
            "one_step_mean_vector": e_mean_step.tolist(),
            "one_step_cov_trace": tr_ej_obs,
            "one_step_Q_trace": tr_q,
            "one_step_cov_minus_Q_trace": tr_ej_obs - tr_q,
        })

    # Direct lag-l one-step innovation auto-covariance diagnostics for l=1,2,3
    innov_lag_stats: dict[str, Any] = {}
    for lag in range(1, 4):
        count = steps - lag
        sum_cov = np.zeros((3, 3), dtype=np.float64)
        for j in range(count):
            r_sl = slice(3 * (j + lag), 3 * (j + lag + 1))
            c_sl = slice(3 * j, 3 * (j + 1))
            sum_cov += sigma_e[r_sl, c_sl]
        avg_cov = sum_cov / float(count)
        innov_lag_stats[f"lag_{lag}"] = {
            "mean_cross_cov_trace": float(np.trace(avg_cov)),
            "mean_cross_cov_frobenius": float(np.linalg.norm(avg_cov, "fro")),
            "mean_cross_cov_matrix": avg_cov.tolist(),
        }

    return {
        "matrix_identity_max_abs_diff": recon_diff,
        "total_18d": {
            "trace_S_E": float(np.trace(s_err)),
            "trace_Sigma_W": float(np.trace(state_cov)),
            "trace_excess": float(np.trace(delta_s)),
            "trace_D_mean": float(np.trace(d_mean)),
            "trace_D_var": float(np.trace(d_var)),
            "trace_D_corr": float(np.trace(d_corr)),
        },
        "per_step": per_step,
        "one_step_innovation_cross_lag": innov_lag_stats,
        "_matrices": {
            "delta_s": delta_s,
            "d_mean": d_mean,
            "d_var": d_var,
            "d_corr": d_corr,
        },
    }


def _avg_lag_block(matrix_18: np.ndarray, lag: int, steps: int = h6_core.MACRO_STEPS) -> np.ndarray:
    count = steps - lag
    acc = np.zeros((3, 3), dtype=np.float64)
    for j in range(count):
        r0 = 3 * (j + lag)
        c0 = 3 * j
        acc += matrix_18[r0 : r0 + 3, c0 : c0 + 3]
    return acc / float(count)


def decompose_residual_moment_gap(
    observed_M_cycle: np.ndarray,
    state_expected_M_cycle: np.ndarray,
    rollout_errors: np.ndarray,
    delta_offsets: np.ndarray,
    mats: Mapping[str, np.ndarray],
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Decompose M_obs - E_state[M] = avg(Delta_S_E) + avg(delta E^T + E delta^T) for l=0..3."""
    n_c = rollout_errors.shape[0]
    steps = h6_core.MACRO_STEPS
    out: dict[str, Any] = {}
    for lag in range(4):
        obs_minus_exp = np.mean(observed_M_cycle[:, lag] - state_expected_M_cycle[:, lag], axis=0)
        ds_lag = _avg_lag_block(mats["delta_s"], lag, steps)
        dm_lag = _avg_lag_block(mats["d_mean"], lag, steps)
        dv_lag = _avg_lag_block(mats["d_var"], lag, steps)
        dc_lag = _avg_lag_block(mats["d_corr"], lag, steps)

        count = steps - lag
        cross_term = np.zeros((3, 3), dtype=np.float64)
        for j in range(count):
            # (delta_{j+lag} E_j^T + E_{j+lag} delta_j^T) averaged over origins in cycle
            d_late = delta_offsets[:, j + lag, :]
            e_early = rollout_errors[:, j, :]
            e_late = rollout_errors[:, j + lag, :]
            d_early = delta_offsets[:, j, :]
            cross_term += (d_late.T @ e_early + e_late.T @ d_early) / float(n_c)
        cross_term /= float(count)

        diff_mat = obs_minus_exp - (ds_lag + cross_term)
        max_abs_err = float(np.max(np.abs(diff_mat)))
        if max_abs_err > tolerance:
            raise h6_core.H6Failure(
                f"residual cross-moment gap identity failed at lag {lag}: {max_abs_err}",
                "decomposition_identity_failure",
            )
        out[f"lag_{lag}"] = {
            "identity_max_abs_diff": max_abs_err,
            "trace_obs_minus_state_exp": float(np.trace(obs_minus_exp)),
            "trace_error_excess": float(np.trace(ds_lag)),
            "trace_D_mean": float(np.trace(dm_lag)),
            "trace_D_var": float(np.trace(dv_lag)),
            "trace_D_corr": float(np.trace(dc_lag)),
            "trace_offset_error_cross": float(np.trace(cross_term)),
            "frobenius_obs_minus_state_exp": float(np.linalg.norm(obs_minus_exp, "fro")),
            "frobenius_error_excess": float(np.linalg.norm(ds_lag, "fro")),
            "frobenius_offset_error_cross": float(np.linalg.norm(cross_term, "fro")),
        }
    return out


def analyze_fold_from_arrays(
    *,
    y_frames_by_channels: np.ndarray,
    u_nom: np.ndarray,
    parameters: Mapping[str, Any],
    h6_artifacts: Mapping[str, np.ndarray],
    protocol: Mapping[str, Any],
    record_id: str,
    fold: int,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Compute and verify pathwise and cycle-level H6 error/innovation decomposition for one fold."""
    chart = h6_core.b1_core.PCAChart.from_json_dict(parameters["pca_chart"])
    state_entry = parameters["fit_heads"]["state_h"]
    state_model = h6_core.b1_core.ConditionalGMM.from_json_dict(state_entry["model"])
    t_state = float(state_entry["temperature"])
    aff = h6_core.extract_state_k1_affine(state_model, t_state)

    x_all = chart.transform(y_frames_by_channels)
    origins = np.asarray(h6_artifacts["origins"], dtype=np.int64)
    cycle_ids = np.asarray(h6_artifacts["origin_cycle_ids"], dtype=np.int64)
    obs_path = np.asarray(h6_artifacts["observed_path"], dtype=np.float64)
    state_mean = np.asarray(h6_artifacts["state_exact_mean"], dtype=np.float64)
    state_cov = np.asarray(h6_artifacts["state_exact_cov"], dtype=np.float64)
    ref_m = np.asarray(h6_artifacts["reference_mean_m"], dtype=np.float64)
    obs_M = np.asarray(h6_artifacts["observed_M"], dtype=np.float64)
    state_exp_M = np.asarray(h6_artifacts["state_expected_M"], dtype=np.float64)

    rec_meta = protocol["source_identity"]["records"][str(record_id)]
    first_frame = float(rec_meta["analysis_phase_round"]["first_frame"])
    half_period = float(rec_meta["analysis_phase_round"]["half_period_frames"])

    linv = build_impulse_response_matrix(aff.A, aff.B, h6_core.MACRO_STEPS)
    q_block = np.kron(np.eye(h6_core.MACRO_STEPS, dtype=np.float64), aff.Q)
    cov_recon = linv @ q_block @ linv.T
    cov_recon_diff = float(np.max(np.abs(cov_recon - state_cov)))
    if cov_recon_diff > tolerance:
        raise h6_core.H6Failure(f"L^-1 (I x Q) L^-T mismatch in {record_id}_{fold}: {cov_recon_diff}", "decomposition_identity_failure")

    n_origins = int(origins.size)
    innovations = np.empty((n_origins, h6_core.MACRO_STEPS, 3), dtype=np.float64)
    rollout_errors = obs_path - state_mean
    max_path_err = 0.0

    for idx, u_val in enumerate(origins):
        u = int(u_val)
        step_origins = np.asarray([u + j * h6_core.H for j in range(h6_core.MACRO_STEPS)], dtype=np.int64)
        drivers_seq = h6_core.b1_pipeline.driver_features(u_nom, step_origins, h6_core.H, first_frame, half_period)
        x_curr = x_all[step_origins]  # u, u+h, ..., u+5h
        x_prev = x_all[step_origins - h6_core.H]  # u-h, u, ..., u+4h
        x_next_obs = x_all[step_origins + h6_core.H]  # u+h, ..., u+6h
        if not np.allclose(x_next_obs, obs_path[idx], rtol=0.0, atol=1e-14):
            raise h6_core.H6Failure("recomputed x_next_obs differs from stored observed_path", "source_identity_mismatch")

        pred_one_step = aff.b[None, :] + x_curr @ aff.A.T + x_prev @ aff.B.T + drivers_seq @ aff.G.T
        innov = x_next_obs - pred_one_step
        innovations[idx] = innov

        reconstructed_err = (linv @ innov.reshape(18)).reshape(h6_core.MACRO_STEPS, 3)
        diff = float(np.max(np.abs(reconstructed_err - rollout_errors[idx])))
        if diff > max_path_err:
            max_path_err = diff

    if max_path_err > tolerance:
        raise h6_core.H6Failure(
            f"pathwise impulse-response reconstruction exceeded tolerance in {record_id}_{fold}: {max_path_err}",
            "decomposition_identity_failure",
        )

    delta_offsets = state_mean - ref_m
    c_start, c_stop = int(parameters["final_test_cycles"][0]), int(parameters["final_test_cycles"][1])
    per_cycle: dict[str, Any] = {}
    cycle_step_traces: list[list[dict[str, float]]] = [[] for _ in range(h6_core.MACRO_STEPS)]

    for cycle in range(c_start, c_stop):
        mask = cycle_ids == cycle
        c_str = str(cycle)
        cyc_res = decompose_cycle_second_moment(
            rollout_errors[mask], innovations[mask], linv, aff.Q, state_cov, tolerance=tolerance
        )
        mats = cyc_res.pop("_matrices")
        moment_gap = decompose_residual_moment_gap(
            obs_M[mask], state_exp_M[mask], rollout_errors[mask], delta_offsets[mask], mats, tolerance=tolerance
        )
        cyc_res["origin_count"] = int(np.count_nonzero(mask))
        cyc_res["residual_moment_gap_decomposition"] = moment_gap
        per_cycle[c_str] = cyc_res
        for m in range(h6_core.MACRO_STEPS):
            cycle_step_traces[m].append(cyc_res["per_step"][m])

    # Cycle-equal summary across steps m=1..6 and 18D total
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    cycle_equal_per_step = []
    for m in range(h6_core.MACRO_STEPS):
        rows_m = cycle_step_traces[m]
        cycle_equal_per_step.append({
            "step": m + 1,
            "horizon_frames": (m + 1) * h6_core.H,
            "trace_S_E": float(np.mean([r["trace_S_E"] for r in rows_m])),
            "trace_Sigma_W": float(np.mean([r["trace_Sigma_W"] for r in rows_m])),
            "trace_excess": float(np.mean([r["trace_excess"] for r in rows_m])),
            "trace_D_mean": float(np.mean([r["trace_D_mean"] for r in rows_m])),
            "trace_D_var": float(np.mean([r["trace_D_var"] for r in rows_m])),
            "trace_D_corr": float(np.mean([r["trace_D_corr"] for r in rows_m])),
            "one_step_mean_norm_sq": float(np.mean([r["one_step_mean_norm_sq"] for r in rows_m])),
            "one_step_cov_trace": float(np.mean([r["one_step_cov_trace"] for r in rows_m])),
            "one_step_Q_trace": float(np.mean([r["one_step_Q_trace"] for r in rows_m])),
            "one_step_cov_minus_Q_trace": float(np.mean([r["one_step_cov_minus_Q_trace"] for r in rows_m])),
        })

    cycle_equal_total = {
        key: float(np.mean([per_cycle[c]["total_18d"][key] for c in cycle_keys]))
        for key in ("trace_S_E", "trace_Sigma_W", "trace_excess", "trace_D_mean", "trace_D_var", "trace_D_corr")
    }

    return {
        "record_id": str(record_id),
        "outer_fold": int(fold),
        "origin_count": n_origins,
        "trace_Q": float(np.trace(aff.Q)),
        "pathwise_reconstruction_max_abs_diff": max_path_err,
        "cov_reconstruction_max_abs_diff": cov_recon_diff,
        "cycle_equal_total_18d": cycle_equal_total,
        "cycle_equal_per_step": cycle_equal_per_step,
        "per_cycle": per_cycle,
    }


def run_decomposition(run_dir: Path = DEFAULT_RUN_DIR, output_path: Path = DEFAULT_OUTPUT_PATH) -> dict[str, Any]:
    """Run read-only error & innovation decomposition across all 4 frozen H6 tasks."""
    protocol, protocol_sha = h6_core.load_protocol()
    manifest = h6_core.strict_json_load(run_dir / "run_manifest.json")
    if manifest.get("protocol_sha256") != protocol_sha:
        raise h6_core.H6Failure("run_manifest protocol SHA mismatch", "protocol_identity_mismatch")

    record_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for record_id in ("4", "6"):
        files_meta = manifest["records_source_files"][record_id]
        sig_path = Path(files_meta["signal"]["path"])
        stm_path = Path(files_meta["stimulus"]["path"])
        if h6_core.sha256_file(sig_path) != files_meta["signal"]["sha256"]:
            raise h6_core.H6Failure(f"signal SHA changed since H6 run for record {record_id}", "source_identity_mismatch")
        if h6_core.sha256_file(stm_path) != files_meta["stimulus"]["sha256"]:
            raise h6_core.H6Failure(f"stimulus SHA changed since H6 run for record {record_id}", "source_identity_mismatch")
        raw_sig = np.load(sig_path, allow_pickle=False)
        y = np.asarray(raw_sig.T, dtype=np.float64)
        del raw_sig
        raw_stm = np.load(stm_path, allow_pickle=False)
        u_nom = np.asarray(raw_stm[0], dtype=np.float64)
        del raw_stm
        record_cache[record_id] = (y, u_nom)

    tasks: dict[str, Any] = {}
    for record_id, fold in h6_core.RECORD_FOLD_TASKS:
        key = f"{record_id}_fold_{fold}"
        param_meta = manifest["frozen_model_parameters"][key]
        param_path = Path(param_meta["path"])
        if h6_core.sha256_file(param_path) != param_meta["sha256"]:
            raise h6_core.H6Failure(f"parameter file SHA mismatch for {key}", "source_identity_mismatch")
        parameters = h6_core.strict_json_load(param_path)

        art_meta = manifest["artifact_index"][key]
        npz_path = Path(art_meta["artifacts_path"])
        if h6_core.sha256_file(npz_path) != art_meta["artifacts_sha256"]:
            raise h6_core.H6Failure(f"H6 artifact NPZ SHA mismatch for {key}", "source_identity_mismatch")
        with np.load(npz_path, allow_pickle=False) as z:
            h6_arrays = {name: np.asarray(z[name]) for name in z.files}

        y, u_nom = record_cache[record_id]
        tasks[key] = analyze_fold_from_arrays(
            y_frames_by_channels=y,
            u_nom=u_nom,
            parameters=parameters,
            h6_artifacts=h6_arrays,
            protocol=protocol,
            record_id=record_id,
            fold=fold,
        )

    payload = {
        "schema": "omp.toyoshima.rollout_h6_error_decomposition.v1",
        "status": "ok",
        "read_only_zero_refit": True,
        "source_run_dir": run_dir.as_posix(),
        "protocol_sha256": protocol_sha,
        "tasks": tasks,
    }
    output_path.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    summary = run_decomposition()
    compact = {
        k: {
            "path_max_err": v["pathwise_reconstruction_max_abs_diff"],
            "cov_max_err": v["cov_reconstruction_max_abs_diff"],
            "cycle_equal_total_18d": v["cycle_equal_total_18d"],
        }
        for k, v in summary["tasks"].items()
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
