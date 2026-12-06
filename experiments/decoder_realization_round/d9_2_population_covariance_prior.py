"""D9.2: O(3)-Equivariant Population 9D Covariance & Hierarchical Conformal Prior (Toyoshima 24 Rec / 21 Animals LOAO).

Firewall Guarantee:
  Evaluates ONLY the 24 verified Toyoshima recordings (21 unique animals) under strict LOAO.
  Training 9D forecast error covariances & conformal quantiles are collected strictly from the
  20 training animals' causal calibration windows. Never touches HF_*, RawRandi, batch3_data,
  or the 93 virgin b3=0 HF records.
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

from decoder import (  # noqa: E402
    MultiAnimalChartAtlas,
    PopulationCovariancePrior,
    SharedMacroDynamicsPrior,
    block_diag_orth,
)
from decoder.population_covariance import CHI2_9_90, _sym_spd  # noqa: E402
from decoder.uncertainty_calibration import _select_cal_origins  # noqa: E402
import d7_1_2_toyoshima_transfer as d712  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d9_2_population_cov_results.json"
REGIMES = ("5H", "10H", "20H", "30H", "full")


def _macro_w46_errors_and_covs(
    mac: Any,
    x: np.ndarray,
    s: np.ndarray,
    o: np.ndarray,
    origins: np.ndarray,
    H: int,
    seed: int,
    mc_draws: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    if origins.size == 0:
        return np.zeros((0, 9), dtype=np.float64), np.zeros((0, 9, 9), dtype=np.float64)
    eval_steps = (4, 5, 6)
    step_idx = np.asarray([3, 4, 5], dtype=np.int64)
    N_u = int(origins.size)
    d = int(x.shape[1])
    D9 = 3 * d
    offsets = np.asarray([k * H for k in eval_steps], dtype=np.int64)
    y_true = np.stack([x[int(u) + offsets] for u in origins], axis=0).reshape(N_u, D9)

    x0_r = np.repeat(x[origins][None, :, :], mc_draws, axis=0).reshape(mc_draws * N_u, d)
    xp_r = np.repeat(x[origins - H][None, :, :], mc_draws, axis=0).reshape(mc_draws * N_u, d)
    s0_r = np.repeat(s[origins][None, :, :], mc_draws, axis=0).reshape(mc_draws * N_u, d)
    sp_r = np.repeat(s[origins - H][None, :, :], mc_draws, axis=0).reshape(mc_draws * N_u, d)
    o0_r = np.repeat(o[origins][None, :, :], mc_draws, axis=0).reshape(mc_draws * N_u, d)

    xm, _, _, _ = mac.rollout_macro_substepped(
        x0_r, xp_r, s0_r, sp_r, o0_r,
        n_steps=6, num_samples=mc_draws * N_u, rng=np.random.default_rng(seed),
        stochastic=True, substep_bridge=False,
    )
    xm_c = xm[:, step_idx, :].reshape(mc_draws, N_u, D9)
    errors = np.empty((N_u, D9), dtype=np.float64)
    covs = np.empty((N_u, D9, D9), dtype=np.float64)
    eye_d = np.eye(D9, dtype=np.float64) * 1e-4
    for i in range(N_u):
        mu_i = np.mean(xm_c[:, i, :], axis=0)
        xc_i = xm_c[:, i, :] - mu_i[None, :]
        errors[i] = y_true[i] - mu_i
        covs[i] = _sym_spd((xc_i.T @ xc_i) / float(max(mc_draws - 1, 1)) + eye_d, min_eig=1e-4)
    return errors, covs


def _local_conformal_q90(errors_cal: np.ndarray, covs_cal: np.ndarray) -> tuple[float | None, int]:
    N_u = int(errors_cal.shape[0])
    if N_u < 2:
        return None, N_u
    q_vals = np.empty(N_u, dtype=np.float64)
    for i in range(N_u):
        L = np.linalg.cholesky(_sym_spd(covs_cal[i], min_eig=1e-4))
        w = np.linalg.solve(L, errors_cal[i])
        q_vals[i] = float(np.sum(w * w))
    q_lvl = min(1.0, float(np.ceil((N_u + 1) * 0.90)) / float(N_u))
    q_emp = float(np.quantile(q_vals, q_lvl))
    w_c = float(N_u) / float(N_u + 4.0)
    return float(np.clip(w_c * q_emp + (1.0 - w_c) * CHI2_9_90, 0.8 * CHI2_9_90, 60.0)), N_u


def _paired_bootstrap_ci(rows: Sequence[Mapping[str, Any]], diff_fn: Any, n_boot: int = 2000, seed: int = 20261207) -> dict[str, float]:
    by_anim: dict[str, list[float]] = {}
    for r in rows:
        by_anim.setdefault(str(r["animal_id"]), []).append(float(diff_fn(r)))
    vals = np.asarray([float(np.mean(v)) for v in by_anim.values()], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = vals.size
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boot[b] = float(np.mean(vals[rng.integers(0, n, size=n)]))
    return {
        "n_animals": int(n),
        "mean": float(np.mean(vals)),
        "ci_95_lo": float(np.percentile(boot, 2.5)),
        "ci_95_hi": float(np.percentile(boot, 97.5)),
        "p_positive_frac": float(np.mean(boot > 0.0)),
    }


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261207) -> dict[str, Any]:
    t0 = time.perf_counter()
    recs = d712._load_toyoshima_all_24()
    full_views = [{"rec": r, "p": d712._prepare_regime_view(r, "full")} for r in recs]

    arms = (
        "Local_Emp9D_Chi2",
        "Local_Conformal9D",
        "PopCov_Shrink_Chi2",
        "PopCov_Shrink_HierConformal",
        "PopCov_Unaligned_Control",
    )
    metrics = ("joint_9d_cov90", "nll_9d", "log_radius_per_dim", "mean_mahal_sq")
    regime_rows: dict[str, list[dict[str, Any]]] = {rg: [] for rg in REGIMES}
    max_od_9d_diff = 0.0

    for idx_t, fv in enumerate(full_views):
        rec_t = fv["rec"]
        aid = rec_t["animal_id"]
        sid = str(rec_t["record_id"])
        H = int(rec_t["H_step"])
        train_fvs = [ov for ov in full_views if ov["rec"]["animal_id"] != aid]

        atlas = MultiAnimalChartAtlas(dim=3, n_gpa_iters=6).fit([
            {"V": ov["p"]["chart"].components_, "labels": ov["rec"]["labels"]} for ov in train_fvs
        ])
        aligned_train = []
        R_tr_map: dict[str, np.ndarray] = {}
        for ov in train_fvs:
            ovp = ov["p"]
            sid_o = str(ov["rec"]["record_id"])
            R_tr = atlas.align_animal(ovp["chart"].components_, ov["rec"]["labels"], mode="label_procrustes")["R"]
            R_tr_map[sid_o] = R_tr
            fs_o, fe_o = ovp["fs"], ovp["fe"]
            aligned_train.append({
                "animal_id": ov["rec"]["animal_id"],
                "z_x_fit": atlas.rotate_macro_sequence(ovp["x"][fs_o:fe_o], R_tr),
                "z_s_fit": atlas.rotate_macro_sequence(ovp["s"][fs_o:fe_o], R_tr),
                "z_o_fit": atlas.rotate_macro_sequence(ovp["o"][fs_o:fe_o], R_tr),
            })
        prior_loao = SharedMacroDynamicsPrior().fit_from_aligned_trajectories(aligned_train, step_frames=H)

        # Collect strictly causal canonical 9D W_46 errors & covariances from training animals' cal windows
        train_err_rows: list[dict[str, Any]] = []
        for ov in train_fvs:
            ovp = ov["p"]
            sid_o = str(ov["rec"]["record_id"])
            H_o = int(ov["rec"]["H_step"])
            fs_o, fe_o, cs_o, ce_o = ovp["fs"], ovp["fe"], ovp["cs"], ovp["ce"]
            R_tr = R_tr_map[sid_o]
            mac_tr = prior_loao.build_hierarchical_macro(
                ovp["x"][fs_o:fe_o], ovp["s"][fs_o:fe_o], ovp["o"][fs_o:fe_o],
                ovp["x"][cs_o:ce_o], ovp["s"][cs_o:ce_o], ovp["o"][cs_o:ce_o],
                R_tr, step_frames=H_o, mode="zero_shot", seed=seed + int(sid_o),
            )
            c_orig = _select_cal_origins(fe_o, ce_o, H_o, max_origins=8)
            err_n, cov_n = _macro_w46_errors_and_covs(
                mac_tr, ovp["x"][:ce_o], ovp["s"][:ce_o], ovp["o"][:ce_o], c_orig, H_o, seed=seed + int(sid_o) + 50,
            )
            if err_n.shape[0] > 0:
                R_blk = block_diag_orth(R_tr, n_blocks=3)
                train_err_rows.append({
                    "animal_id": ov["rec"]["animal_id"],
                    "errors_canon": err_n @ R_blk,
                    "emp_covs_canon": np.einsum("ij,njk,kl->nil", R_blk.T, cov_n, R_blk),
                })
        pop_cov = PopulationCovariancePrior(dim=3, n_horizons=3, min_eig=1e-4, conformal_tau=4.0).fit_from_aligned_errors(train_err_rows)

        if idx_t == 0:
            Q_r, _ = np.linalg.qr(np.random.default_rng(seed + 909).standard_normal((3, 3)))
            V_t = fv["p"]["chart"].components_
            R_a = atlas.align_animal(V_t, rec_t["labels"], mode="label_procrustes")["R"]
            R_q = atlas.align_animal(V_t @ Q_r, rec_t["labels"], mode="label_procrustes")["R"]
            Qb = block_diag_orth(Q_r, n_blocks=3)
            max_od_9d_diff = max(
                max_od_9d_diff,
                float(np.max(np.abs(Qb.T @ pop_cov.transport_covariance(R_a) @ Qb - pop_cov.transport_covariance(R_q)))),
            )

        for rg in REGIMES:
            p = fv["p"] if rg == "full" else d712._prepare_regime_view(rec_t, rg)
            fs, fe, cs, ce, ts, te = p["fs"], p["fe"], p["cs"], p["ce"], p["ts"], p["te"]
            n_fit_steps = max((fe - fs) // H, 1)
            rec_seed = seed + idx_t * 29 + len(rg)

            R_proc = atlas.align_animal(p["chart"].components_, rec_t["labels"], mode="label_procrustes")["R"]
            mac_hi = prior_loao.build_hierarchical_macro(
                p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                R_proc, step_frames=H, mode="hierarchical", seed=rec_seed,
            )
            cal_orig = _select_cal_origins(fe, ce, H, max_origins=10)
            cands = np.arange(max(ts, fs + H), te - 6 * H, H, dtype=np.int64)
            stride = max(1, int(np.ceil(cands.size / 6.0))) if cands.size else 1
            test_orig = cands[::stride][:6]

            err_cal, cov_cal = _macro_w46_errors_and_covs(
                mac_hi, p["x"][:ce], p["s"][:ce], p["o"][:ce], cal_orig, H, seed=rec_seed + 10,
            )
            local_q90_emp, n_cal_orig = _local_conformal_q90(err_cal, cov_cal)

            err_te, cov_te = _macro_w46_errors_and_covs(
                mac_hi, p["x"], p["s"], p["o"], test_orig, H, seed=rec_seed + 20,
            )
            gamma = pop_cov.default_gamma(n_fit_steps, prior_ess=20.0)
            cov_cal_sh = (
                np.stack([pop_cov.shrink_covariance(cov_cal[i], R_proc, gamma=gamma) for i in range(cov_cal.shape[0])], axis=0)
                if cov_cal.shape[0] > 0
                else np.zeros((0, 9, 9), dtype=np.float64)
            )
            s_cal = pop_cov.causal_scale_from_cal(err_cal, cov_cal_sh)
            cov_cal_sh_sc = cov_cal_sh * s_cal
            local_q90_sh, n_cal_sh = _local_conformal_q90(err_cal, cov_cal_sh_sc)

            cov_sh = np.stack([pop_cov.shrink_covariance(cov_te[i], R_proc, gamma=gamma) for i in range(cov_te.shape[0])], axis=0) * s_cal

            cov_cal_un = (
                np.stack([pop_cov.shrink_covariance(cov_cal[i], np.eye(3), gamma=gamma) for i in range(cov_cal.shape[0])], axis=0)
                if cov_cal.shape[0] > 0
                else np.zeros((0, 9, 9), dtype=np.float64)
            )
            s_cal_un = pop_cov.causal_scale_from_cal(err_cal, cov_cal_un)
            cov_un = np.stack([pop_cov.shrink_covariance(cov_te[i], np.eye(3), gamma=gamma) for i in range(cov_te.shape[0])], axis=0) * s_cal_un

            thr_hier = pop_cov.hierarchical_conformal_threshold(local_q90_sh, n_cal_sh, gamma=gamma)
            thr_loc = float(local_q90_emp) if local_q90_emp is not None else CHI2_9_90

            arms_res = {
                "Local_Emp9D_Chi2": pop_cov.score_9d_predictions(err_te, cov_te, CHI2_9_90),
                "Local_Conformal9D": pop_cov.score_9d_predictions(err_te, cov_te, thr_loc),
                "PopCov_Shrink_Chi2": pop_cov.score_9d_predictions(err_te, cov_sh, CHI2_9_90),
                "PopCov_Shrink_HierConformal": pop_cov.score_9d_predictions(err_te, cov_sh, thr_hier),
                "PopCov_Unaligned_Control": pop_cov.score_9d_predictions(err_te, cov_un, CHI2_9_90),
            }
            regime_rows[rg].append({
                "record_id": sid,
                "animal_id": aid,
                "gamma": float(gamma),
                "thr_hier": float(thr_hier),
                "arms": arms_res,
            })

        if (idx_t + 1) % 6 == 0:
            r5 = regime_rows["5H"][-1]["arms"]
            print(
                f"[D9.2] {idx_t + 1:2d}/24 sid={sid:<2} | "
                f"5H NLL Loc={r5['Local_Emp9D_Chi2']['nll_9d']:.2f}->Pop={r5['PopCov_Shrink_Chi2']['nll_9d']:.2f} | "
                f"HierConf Cov90={r5['PopCov_Shrink_HierConformal']['joint_9d_cov90']:.2f}",
                flush=True,
            )

    summary: dict[str, Any] = {}
    bootstrap: dict[str, Any] = {}
    for rg in REGIMES:
        rows_r = regime_rows[rg]
        arm_agg = d712._aggregate_by_unique_animals(rows_r, arms, metrics)
        summary[rg] = {
            "arms": arm_agg,
            "mean_gamma": float(np.mean([r["gamma"] for r in rows_r])),
            "mean_thr_hier": float(np.mean([r["thr_hier"] for r in rows_r])),
        }
        bootstrap[rg] = {
            "local_minus_pop_nll_9d": _paired_bootstrap_ci(
                rows_r, lambda r: r["arms"]["Local_Emp9D_Chi2"]["nll_9d"] - r["arms"]["PopCov_Shrink_Chi2"]["nll_9d"], seed=seed + len(rg)
            ),
            "unaligned_minus_aligned_nll_9d": _paired_bootstrap_ci(
                rows_r, lambda r: r["arms"]["PopCov_Unaligned_Control"]["nll_9d"] - r["arms"]["PopCov_Shrink_Chi2"]["nll_9d"], seed=seed + 100 + len(rg)
            ),
        }

    sh5, sh10, sh20, sh30, shf = (summary[rg]["arms"] for rg in REGIMES)
    mean_short_al_nll = float(np.mean([s["PopCov_Shrink_Chi2"]["nll_9d"] for s in (sh5, sh10, sh20, sh30)]))
    mean_short_un_nll = float(np.mean([s["PopCov_Unaligned_Control"]["nll_9d"] for s in (sh5, sh10, sh20, sh30)]))
    gates = {
        "od_9d_covariance_transport_exact_invariance": bool(max_od_9d_diff < 1e-12),
        "pop_cov_shrink_improves_9d_nll_short_prefix": bool(
            all(s["PopCov_Shrink_Chi2"]["nll_9d"] < s["Local_Emp9D_Chi2"]["nll_9d"] for s in (sh5, sh10, sh20, sh30))
        ),
        "pop_cov_shrink_improves_raw_chi2_cov90_short": bool(
            all(s["PopCov_Shrink_Chi2"]["joint_9d_cov90"] > s["Local_Emp9D_Chi2"]["joint_9d_cov90"] for s in (sh5, sh10, sh20, sh30))
        ),
        "hier_conformal_achieves_target_9d_coverage": bool(
            all(0.78 <= s["PopCov_Shrink_HierConformal"]["joint_9d_cov90"] <= 0.96 for s in (sh5, sh10, sh20, sh30, shf))
        ),
        "hier_conformal_beats_local_conformal_calibration_short": bool(
            abs(sh5["PopCov_Shrink_HierConformal"]["joint_9d_cov90"] - 0.90) < abs(sh5["Local_Conformal9D"]["joint_9d_cov90"] - 0.90)
            and abs(sh10["PopCov_Shrink_HierConformal"]["joint_9d_cov90"] - 0.90) < abs(sh10["Local_Conformal9D"]["joint_9d_cov90"] - 0.90)
        ),
        "aligned_pop_cov_beats_unaligned_nll": bool(mean_short_al_nll < mean_short_un_nll),
    }

    payload = {
        "schema": "magi_d.d9_2_population_covariance_prior.v1",
        "firewall": "strict_toyoshima_24rec_21animals_LOAO",
        "elapsed_s": float(time.perf_counter() - t0),
        "max_od_9d_diff": float(max_od_9d_diff),
        "summary_21animals": summary,
        "bootstrap_21animals_ci95": bootstrap,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nCompleted D9.2 in {payload['elapsed_s']:.1f}s | Gates ({sum(gates.values())}/{len(gates)}): {json.dumps(gates, indent=1)}")
    return payload


if __name__ == "__main__":
    run_benchmark()
