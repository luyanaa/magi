"""D5.5: Read-only 9D Covariance Geometry Audit strictly on the 41 development records.

Data firewall guarantee:
  Loads ONLY the 41 development records via ``d2._load_cohort_records()``
  (Toyoshima_Benchmark5 n=5, HF_Venkatachalam2024 n=22, RawRandi_clean14 n=14).
  Never touches the 136 external replication records from Batch 3 (D5.4).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import AutonomousRealizationGenerator, IntegratedMAGIDGenerator  # noqa: E402
import d2_orthogonal_coupled_residual as d2  # noqa: E402
import d5_1_2_baselines_and_calibration as d512  # noqa: E402
from d5_path_scoring import sampled_origin_scores  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d5_5_covariance_geometry_results.json"
CHI2_9_QUANTILES = {"q50": 8.34283269, "q90": 14.68365657, "q95": 16.91897760, "q99": 21.66599433}


def _spearman_rank_corr(a: Sequence[float], b: Sequence[float]) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= np.mean(rx)
    ry -= np.mean(ry)
    return float(np.sum(rx * ry) / np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))


def _cov_to_corr(mat: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.maximum(np.diag(mat), 1e-12))
    corr = mat / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return corr


def _generalized_eig(c_err: np.ndarray, c_pred: np.ndarray, eps: float = 1e-6) -> dict[str, Any]:
    """Solve C_err v = lambda C_pred v stably via Cholesky whitening."""
    eye = np.eye(c_pred.shape[0], dtype=np.float64)
    c_p = 0.5 * (c_pred + c_pred.T) + eps * eye
    c_e = 0.5 * (c_err + c_err.T)
    L = np.linalg.cholesky(c_p)
    # L^{-1} C_err L^{-T}
    tmp = np.linalg.solve(L, c_e)
    w_mat = np.linalg.solve(L, tmp.T).T
    w_mat = 0.5 * (w_mat + w_mat.T)
    vals, u_vecs = np.linalg.eigh(w_mat)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 0.0)
    u_vecs = u_vecs[:, order]
    # Generalized eigenvectors v_i = L^{-T} u_i, normalized to unit L2 norm
    v_vecs = np.linalg.solve(L.T, u_vecs)
    v_norms = np.linalg.norm(v_vecs, axis=0, keepdims=True)
    v_vecs = v_vecs / np.maximum(v_norms, 1e-12)

    def _decompose_vec(v: np.ndarray) -> dict[str, Any]:
        sq = (v * v).reshape(3, 3)  # (horizon=[4H,5H,6H], pc=[PC1,PC2,PC3])
        by_h = np.sum(sq, axis=1)
        by_pc = np.sum(sq, axis=0)
        return {
            "by_horizon_4H_5H_6H": [float(x) for x in by_h],
            "by_pc_1_2_3": [float(x) for x in by_pc],
        }

    return {
        "eigvals_desc": [float(x) for x in vals],
        "anisotropy_ratio": float(vals[0] / max(float(vals[-1]), 1e-8)),
        "n_underdispersed_gt_1_5": int(np.sum(vals > 1.5)),
        "n_overdispersed_lt_0_67": int(np.sum(vals < 0.67)),
        "top_eigvec_energy": _decompose_vec(v_vecs[:, 0]),
        "bottom_eigvec_energy": _decompose_vec(v_vecs[:, -1]),
    }


def _aggregate_geometry(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute exact pooled 9D covariance geometry, kurtosis, and analytical upper bounds."""
    e_list = np.asarray([row["e_u"] for row in entries], dtype=np.float64)  # (N, 9)
    sig_list = np.asarray([row["sigma_u"] for row in entries], dtype=np.float64)  # (N, 9, 9)
    q_mc_list = np.asarray([row["q_u"] for row in entries], dtype=np.float64)  # (N,)
    mc_hit_list = np.asarray([row["mc_cov90_hit"] for row in entries], dtype=np.float64)
    w_list = np.asarray([row["whitened_e_u"] for row in entries], dtype=np.float64)  # (N, 9)
    n_obs = int(e_list.shape[0])

    c_err = (e_list.T @ e_list) / float(max(n_obs, 1))
    e_bar = np.mean(e_list, axis=0)
    c_err_centered = np.cov(e_list, rowvar=False, ddof=1) if n_obs > 1 else c_err.copy()
    c_pred = np.mean(sig_list, axis=0)

    tr_err = float(np.trace(c_err))
    tr_pred = float(np.trace(c_pred))
    bias_sq = float(np.sum(e_bar * e_bar))

    geig_uncentered = _generalized_eig(c_err, c_pred)
    geig_centered = _generalized_eig(c_err_centered, c_pred)

    diag_ratio_3x3 = (np.diag(c_err) / np.maximum(np.diag(c_pred), 1e-12)).reshape(3, 3)
    corr_err = _cov_to_corr(c_err)
    corr_pred = _cov_to_corr(c_pred)
    corr_frob = float(np.linalg.norm(corr_err - corr_pred, ord="fro"))

    # Non-Gaussianity / heavy-tail metrics
    w_flat = w_list.reshape(-1)
    w_std = max(float(np.std(w_flat)), 1e-12)
    w_normed = (w_flat - float(np.mean(w_flat))) / w_std
    skew = float(np.mean(w_normed ** 3))
    excess_kurt = float(np.mean(w_normed ** 4) - 3.0)
    q_emp_quantiles = {
        "q50": float(np.percentile(q_mc_list, 50.0)),
        "q90": float(np.percentile(q_mc_list, 90.0)),
        "q95": float(np.percentile(q_mc_list, 95.0)),
        "q99": float(np.percentile(q_mc_list, 99.0)),
    }
    cov90_chi2_raw = float(np.mean(q_mc_list <= CHI2_9_QUANTILES["q90"]))
    cov90_mc_raw = float(np.mean(mc_hit_list))

    # Analytical calibration upper bounds (applied in whitened/covariance space)
    s_iso = tr_err / max(tr_pred, 1e-12)
    q_iso = q_mc_list / max(s_iso, 1e-12)
    cov90_iso_chi2 = float(np.mean(q_iso <= CHI2_9_QUANTILES["q90"]))

    # Per-PC scaling (3 factors replicated across 3 horizons)
    err_pc = np.mean(np.diag(c_err).reshape(3, 3), axis=0)
    pred_pc = np.mean(np.diag(c_pred).reshape(3, 3), axis=0)
    scale_pc_std = np.sqrt(np.clip(err_pc / np.maximum(pred_pc, 1e-12), 0.1, 20.0))
    d_pc = np.tile(scale_pc_std, 3)

    # Per-horizon scaling (3 factors replicated across 3 PCs)
    err_h = np.mean(np.diag(c_err).reshape(3, 3), axis=1)
    pred_h = np.mean(np.diag(c_pred).reshape(3, 3), axis=1)
    scale_h_std = np.sqrt(np.clip(err_h / np.maximum(pred_h, 1e-12), 0.1, 20.0))
    d_h = np.repeat(scale_h_std, 3)

    # Full shrinkage oracle matching pooled C_pred -> C_err congruence factor
    eye9 = np.eye(9, dtype=np.float64) * 1e-6
    Lp = np.linalg.cholesky(0.5 * (c_pred + c_pred.T) + eye9)
    Le = np.linalg.cholesky(0.5 * (c_err + c_err.T) + eye9)
    M_align = Le @ np.linalg.inv(Lp)  # maps C_pred -> C_err globally

    def _scaled_chi2_cov(scale_vec: np.ndarray | None = None, mat: np.ndarray | None = None) -> tuple[float, float]:
        hits = []
        trs = []
        for idx in range(n_obs):
            sig = sig_list[idx]
            if mat is not None:
                s_new = mat @ sig @ mat.T + eye9
            else:
                assert scale_vec is not None
                s_new = (scale_vec[:, None] * sig) * scale_vec[None, :] + eye9
            ev = e_list[idx]
            q_val = float(ev @ np.linalg.solve(s_new, ev))
            hits.append(float(q_val <= CHI2_9_QUANTILES["q90"]))
            trs.append(float(np.trace(s_new)))
        return float(np.mean(hits)), float(tr_err / max(float(np.mean(trs)), 1e-12))

    cov90_pc_chi2, _ = _scaled_chi2_cov(scale_vec=d_pc)
    cov90_h_chi2, _ = _scaled_chi2_cov(scale_vec=d_h)
    cov90_mat_chi2, tr_mat_ratio = _scaled_chi2_cov(mat=M_align)

    return {
        "n_origins": n_obs,
        "trace_c_error": tr_err,
        "trace_c_pred": tr_pred,
        "trace_ratio_err_over_pred": float(tr_err / max(tr_pred, 1e-12)),
        "mean_bias_sq": bias_sq,
        "mean_bias_trace_frac": float(bias_sq / max(tr_err, 1e-12)),
        "generalized_eig_uncentered": geig_uncentered,
        "generalized_eig_centered": geig_centered,
        "diag_var_ratio_horizon_by_pc": [[float(v) for v in row] for row in diag_ratio_3x3],
        "corr_matrix_frob_diff": corr_frob,
        "whitened_residual_skew": skew,
        "whitened_residual_excess_kurtosis": excess_kurt,
        "q_empirical_quantiles": q_emp_quantiles,
        "chi2_9_theoretical_quantiles": CHI2_9_QUANTILES,
        "joint_9d_cov90_mc_thresh": cov90_mc_raw,
        "joint_9d_cov90_chi2_thresh": cov90_chi2_raw,
        "analytical_cal_bounds": {
            "isotropic_scale_var": float(s_iso),
            "isotropic_cov90_chi2": cov90_iso_chi2,
            "per_pc_std_scales": [float(v) for v in scale_pc_std],
            "per_pc_cov90_chi2": cov90_pc_chi2,
            "per_horizon_std_scales": [float(v) for v in scale_h_std],
            "per_horizon_cov90_chi2": cov90_h_chi2,
            "full_matrix_oracle_cov90_chi2": cov90_mat_chi2,
            "full_matrix_trace_ratio": tr_mat_ratio,
        },
    }


def run_audit(output_path: Path = DEFAULT_OUT_PATH, mc_draws: int = 128, seed: int = 20261206) -> dict[str, Any]:
    t0 = time.perf_counter()
    cohorts = d2._load_cohort_records()
    total_recs = sum(len(v) for v in cohorts.values())
    if total_recs != 41:
        raise RuntimeError(f"Expected strictly 41 development records, got {total_recs}")

    per_arm_entries: dict[str, dict[str, list[dict[str, Any]]]] = {
        arm: {c: [] for c in cohorts} for arm in ("Legacy_D5B", "Integrated_MAGI_D")
    }
    record_summaries: list[dict[str, Any]] = []

    for cname, items in cohorts.items():
        for idx, item in enumerate(items):
            rec = item["record"]
            fold_spec = item["fold_spec"]
            p = d2._prepare_record(rec, fold_spec)
            fs, fe, cs, ce, ts, te = (
                p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
            )
            dt = float(p["dt"])
            H = int(rec.get("H_step", d2.h6_core.H))
            yf, yc = p["y_std"][fs:fe], p["y_std"][cs:ce]
            rec_seed = int(seed + idx)

            leg = AutonomousRealizationGenerator().fit(
                p["chart"], yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                dt=dt, step_frames=H, seed=rec_seed,
            )
            integ = IntegratedMAGIDGenerator().fit(
                p["chart"], yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                dt=dt, step_frames=H, seed=rec_seed,
            )

            cands = np.arange(max(ts, H), te - 6 * H, H, dtype=np.int64)
            stride = max(1, int(np.ceil(cands.size / 8.0))) if cands.size else 1
            origins = cands[::stride][:8]
            w46_offsets = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
            w46_local = np.array([4 * H - 1, 5 * H - 1, 6 * H - 1], dtype=np.int64)
            C = int(p["y_std"].shape[1])

            st_leg = [
                leg.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1])
                for u in origins
            ]
            bat_leg, _ = leg.rollout_simulate(
                d512._stack_states(st_leg, mc_draws), 6, num_samples=mc_draws * origins.size,
                rng=np.random.default_rng(rec_seed + 10), stochastic=True, substep_bridge=True, low_rank_anchor=False,
            )
            bat_leg = bat_leg.reshape(mc_draws, origins.size, 6 * H, C)

            st_int = [
                integ.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1])
                for u in origins
            ]
            bat_int_arr, _ = integ.rollout_simulate(
                IntegratedMAGIDGenerator._stack_batch_states(st_int, mc_draws),
                n_macro_steps=6, num_samples=mc_draws * origins.size,
                rng=np.random.default_rng(rec_seed + 20), stochastic=True, return_components=False,
            )
            bat_int = bat_int_arr.reshape(mc_draws, origins.size, 6 * H, C)

            eye9 = np.eye(9, dtype=np.float64) * 1e-6
            rec_std_ratios: dict[str, float] = {}
            rec_j9d: dict[str, float] = {}
            for arm_name, bat in (("Legacy_D5B", bat_leg), ("Integrated_MAGI_D", bat_int)):
                f_rows = list(sampled_origin_scores(
                    bat, p["y_std"], origins,
                    lambda samples, truth: d512._eval_full(samples, truth, acf_max_lag=10),
                ))
                rec_std_ratios[arm_name] = float(d512._avg_rows(f_rows)["std_ratio"])
                hits = []
                for oi, u in enumerate(origins):
                    z_true = p["chart"].project_std(p["y_std"][int(u) + w46_offsets]).reshape(9)
                    z_samp = p["chart"].project_std(bat[:, oi, w46_local, :].reshape(-1, C)).reshape(mc_draws, 9)
                    mu = np.mean(z_samp, axis=0)
                    xc = z_samp - mu[None, :]
                    sig = (xc.T @ xc) / float(max(mc_draws - 1, 1)) + eye9
                    sig = 0.5 * (sig + sig.T)
                    L = np.linalg.cholesky(sig)
                    e_u = z_true - mu
                    w_u = np.linalg.solve(L, e_u)
                    q_u = float(np.sum(w_u * w_u))
                    w_samp = np.linalg.solve(L, xc.T).T
                    q_samp = np.sum(w_samp * w_samp, axis=1)
                    hit = float(q_u <= float(np.percentile(q_samp, 90.0)))
                    hits.append(hit)
                    per_arm_entries[arm_name][cname].append({
                        "record_id": str(rec["record_id"]),
                        "e_u": e_u,
                        "sigma_u": sig,
                        "q_u": q_u,
                        "whitened_e_u": w_u,
                        "mc_cov90_hit": hit,
                    })
                rec_j9d[arm_name] = float(np.mean(hits))

            record_summaries.append({
                "record_id": str(rec["record_id"]),
                "cohort": cname,
                "channels": C,
                "n_origins": int(origins.size),
                "pca3_ev_fit": float(p["pca3_ev_fit"]),
                "integrated_macro_cov_scale": float(integ.macro_cov_scale_),
                "integrated_anchor_budget_scale": float(integ.anchor_budget_scale_),
                "integrated_res_budget_scale": float(integ.res_budget_scale_),
                "legacy_std_ratio": rec_std_ratios["Legacy_D5B"],
                "integrated_std_ratio": rec_std_ratios["Integrated_MAGI_D"],
                "std_ratio_delta": float(rec_std_ratios["Integrated_MAGI_D"] - rec_std_ratios["Legacy_D5B"]),
                "legacy_j9d90": rec_j9d["Legacy_D5B"],
                "integrated_j9d90": rec_j9d["Integrated_MAGI_D"],
            })
            if idx == 0 or (idx + 1) % 5 == 0 or idx + 1 == len(items):
                print(
                    f"[D5.5] {cname:21s} {idx+1:2d}/{len(items):2d} "
                    f"EV={p['pca3_ev_fit']:.3f} mc_scale={integ.macro_cov_scale_:.2f} "
                    f"StdR {rec_std_ratios['Legacy_D5B']:.2f}->{rec_std_ratios['Integrated_MAGI_D']:.2f} "
                    f"J9D90 {rec_j9d['Legacy_D5B']:.2f}->{rec_j9d['Integrated_MAGI_D']:.2f}",
                    flush=True,
                )

    summary: dict[str, Any] = {}
    for arm_name, by_c in per_arm_entries.items():
        all_entries = [row for c_rows in by_c.values() for row in c_rows]
        summary[arm_name] = {
            "ALL_41": _aggregate_geometry(all_entries),
            **{cname: _aggregate_geometry(c_rows) for cname, c_rows in by_c.items()},
        }

    # Linkage correlations (channel StdRatio vs PCA3 EV & macro_cov_scale)
    venk_rows = [r for r in record_summaries if r["cohort"] == "HF_Venkatachalam2024"]
    linkage = {
        "ALL_41": {
            "spearman_ev_vs_integrated_stdr": _spearman_rank_corr(
                [r["pca3_ev_fit"] for r in record_summaries],
                [r["integrated_std_ratio"] for r in record_summaries],
            ),
            "spearman_ev_vs_stdr_delta": _spearman_rank_corr(
                [r["pca3_ev_fit"] for r in record_summaries],
                [r["std_ratio_delta"] for r in record_summaries],
            ),
            "spearman_macro_cov_scale_vs_stdr_delta": _spearman_rank_corr(
                [r["integrated_macro_cov_scale"] for r in record_summaries],
                [r["std_ratio_delta"] for r in record_summaries],
            ),
            "mean_std_ratio_legacy": float(np.mean([r["legacy_std_ratio"] for r in record_summaries])),
            "mean_std_ratio_integrated": float(np.mean([r["integrated_std_ratio"] for r in record_summaries])),
        },
        "HF_Venkatachalam2024": {
            "spearman_ev_vs_integrated_stdr": _spearman_rank_corr(
                [r["pca3_ev_fit"] for r in venk_rows],
                [r["integrated_std_ratio"] for r in venk_rows],
            ),
            "spearman_ev_vs_stdr_delta": _spearman_rank_corr(
                [r["pca3_ev_fit"] for r in venk_rows],
                [r["std_ratio_delta"] for r in venk_rows],
            ),
            "spearman_macro_cov_scale_vs_stdr_delta": _spearman_rank_corr(
                [r["integrated_macro_cov_scale"] for r in venk_rows],
                [r["std_ratio_delta"] for r in venk_rows],
            ),
            "mean_std_ratio_legacy": float(np.mean([r["legacy_std_ratio"] for r in venk_rows])),
            "mean_std_ratio_integrated": float(np.mean([r["integrated_std_ratio"] for r in venk_rows])),
        },
    }

    payload = {
        "schema": "magi_d.d5_5_covariance_geometry.v1",
        "firewall": "strict_dev_41_only_zero_external_records",
        "n_records": total_recs,
        "mc_draws": int(mc_draws),
        "elapsed_s": float(time.perf_counter() - t0),
        "summary": summary,
        "channel_stdr_linkage": linkage,
        "records": record_summaries,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_audit()
    print(f"\nCompleted D5.5 in {res['elapsed_s']:.1f}s ({res['n_records']} dev records)")
    for arm in ("Legacy_D5B", "Integrated_MAGI_D"):
        a = res["summary"][arm]["ALL_41"]
        g = a["generalized_eig_uncentered"]
        print(
            f"  {arm:18s} origins={a['n_origins']} trR={a['trace_ratio_err_over_pred']:.3f} "
            f"biasFrac={a['mean_bias_trace_frac']:.3f} aniso={g['anisotropy_ratio']:.2f} "
            f"kurt={a['whitened_residual_excess_kurtosis']:.2f} "
            f"cov90(mc/chi2)={a['joint_9d_cov90_mc_thresh']:.3f}/{a['joint_9d_cov90_chi2_thresh']:.3f}"
        )
