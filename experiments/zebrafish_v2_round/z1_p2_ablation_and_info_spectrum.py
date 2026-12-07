"""Z1-P2: Symmetric 2x2 slow-drift ablation and Fisher information-spectrum check."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decoder.zebrafish_observation_filter import update_latent_blocks  # noqa: E402

if __package__:
    from . import z1_p_preprocessing_causality as z1p
else:
    import z1_p_preprocessing_causality as z1p

PREPROCESSORS = ("raw_train_std", "causal_ewma", "published_centered")
BASIS_KINDS = ("pca", "slow_ortho")
GRID_KINDS = ("grid_64s", "grid_1024s")


def continuous_sync_metrics(paired_rms: np.ndarray, dt_s: float, early_frames: int) -> dict:
    """Compute continuous D_sync(t) and cumulative J_sync = dt * sum_t D_sync(t)^2 metrics."""
    sq = np.square(np.asarray(paired_rms, dtype=np.float64))
    per_win_total = dt_s * sq.sum(axis=1)
    per_win_early = dt_s * sq[:, :early_frames].sum(axis=1)
    curve_rms = np.sqrt(sq.mean(axis=0))
    return {
        "j_sync": float(per_win_total.mean()),
        "j_sync_early": float(per_win_early.mean()),
        "j_sync_p90": float(np.percentile(per_win_total, 90)),
        "d_sync_t0": float(curve_rms[0]),
        "d_sync_early_end": float(curve_rms[early_frames - 1]),
        "d_sync_final": float(curve_rms[-1]),
        "d_sync_curve_rms": [float(v) for v in curve_rms],
    }


def equal_set_replacement(set_a: set[int], set_b: set[int]) -> dict:
    """Exact Jaccard and equal-size set replacement rate (1-J)/(1+J)."""
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    j = inter / union if union else 1.0
    return {
        "jaccard": float(j),
        "replacement_rate_formula": float((1.0 - j) / (1.0 + j)),
        "exact_replaced_fraction": float(1.0 - inter / len(set_a)) if len(set_a) else 0.0,
    }


def fisher_spectrum_metrics(white: np.ndarray, W: np.ndarray, cells: np.ndarray,
                            ref_eigvals: np.ndarray | None = None) -> dict:
    """Compute W-weighted Fisher matrix eigenspectrum and spectral L2 distance."""
    W_sym = 0.5 * (W + W.T)
    w_vals, w_vecs = np.linalg.eigh(W_sym)
    W_half = (w_vecs * np.sqrt(np.maximum(w_vals, 0.0))) @ w_vecs.T
    rows = white[cells]
    J = rows.T @ rows
    M = W_half @ J @ W_half
    M = 0.5 * (M + M.T)
    eig = np.maximum(np.linalg.eigvalsh(M), 0.0)[::-1]
    tr = float(eig.sum())
    pos = eig[eig > 1e-12 * max(tr, 1.0)]
    p = pos / pos.sum() if pos.size else np.array([1.0])
    eff_rank = float(np.exp(-np.sum(p * np.log(p))))
    out = {
        "trace_WJ": tr,
        "lambda_max": float(eig[0]),
        "lambda_median": float(np.median(eig)),
        "lambda_16": float(eig[min(15, len(eig) - 1)]),
        "lambda_min": float(eig[-1]),
        "effective_rank": eff_rank,
        "eigvals": [float(v) for v in eig],
    }
    if ref_eigvals is not None:
        denom = float(np.linalg.norm(ref_eigvals))
        out["spectral_rel_l2_vs_ref"] = float(np.linalg.norm(eig - ref_eigvals) / denom) if denom > 0 else 0.0
    return out


def fit_ablation_cell(design_txc: np.ndarray, train_end: int, basis_kind: str, grid_kind: str,
                      rank: int = z1p.RANK, slow_rank: int = z1p.SLOW_RANK,
                      dt_s: float = z1p.DT_S, seed: int = z1p.SEED) -> dict:
    """Fit chart & direct OU symmetrically under one (basis_kind, grid_kind) ablation cell."""
    if basis_kind not in BASIS_KINDS:
        raise ValueError(f"Unknown basis_kind: {basis_kind}")
    if grid_kind not in GRID_KINDS:
        raise ValueError(f"Unknown grid_kind: {grid_kind}")

    train = np.asarray(design_txc[:train_end], dtype=np.float64)
    center = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0), 1e-6)
    y_train = (train - center) / scale

    if basis_kind == "slow_ortho":
        trend = z1p._causal_ewma_baseline(y_train, dt_s, z1p.EWMA_TAU_S)
        V_slow = z1p._basis(trend, slow_rank, np.random.default_rng(seed + 11))
        y_rem = y_train - (y_train @ V_slow) @ V_slow.T
        V_dyn = z1p._basis(y_rem, rank - slow_rank, np.random.default_rng(seed + 13))
        V = z1p._orthonorm_split(V_slow, V_dyn)
    else:
        V = z1p._basis(y_train, rank, np.random.default_rng(seed + 17))

    z_train = y_train @ V
    resid = y_train - z_train @ V.T
    noise = np.maximum(np.einsum("tc,tc->c", resid, resid) / len(y_train), 1e-4)
    projected_r = (V ** 2).T @ noise

    lags = np.asarray(z1p.MOMENT_LAGS_2HZ, dtype=np.int64)
    moments = np.stack([
        np.einsum("td,td->d", z_train[:len(z_train) - lag], z_train[lag:]) / (len(z_train) - lag)
        for lag in lags
    ])
    moments[0] -= projected_r
    t = dt_s * lags
    decay_grid = z1p.DECAY_GRID_S if grid_kind == "grid_64s" else z1p.SLOW_DECAY_GRID_S
    a, _, amp, err = z1p._fit_grid(moments, t, 1.0 / decay_grid, None)
    model = z1p._discrete(f"ou_{basis_kind}_{grid_kind}", a, None, amp, dt_s, None, err)
    return {"center": center, "scale": scale, "V": V, "noise": noise, "z_train": z_train, "model": model}


def _evaluate_cell_recovery(proc_design: np.ndarray, proc_unseen: np.ndarray,
                            fit: dict, eligible_local: np.ndarray, task_probe_local: np.ndarray) -> dict:
    """Score gap=88 unseen recovery (Fixed Random 128/256, Fixed Riccati 128, Scheduled Riccati 128)."""
    center, scale, V, noise, z_train, model = (
        fit["center"], fit["scale"], fit["V"], fit["noise"], fit["z_train"], fit["model"]
    )
    eval_std = (proc_design[z1p.VAL_END:z1p.EVAL_END] - center) / scale
    u_train = proc_unseen[:z1p.TRAIN_END]
    u_center = u_train.mean(axis=0)
    u_scale = np.maximum(u_train.std(axis=0), 1e-6)
    unseen_ro = np.linalg.lstsq(z_train, (u_train - u_center) / u_scale, rcond=None)[0].T
    u_eval_std = (proc_unseen[z1p.VAL_END:z1p.EVAL_END] - u_center) / u_scale

    decay = model.transition.diagonal()
    scale_mat = decay[:, None] * decay
    H = V[eligible_local]
    r = noise[eligible_local]
    inv_r = 1.0 / r
    white = H / np.sqrt(r[:, None])
    task_ro = V[task_probe_local]
    W = task_ro.T @ task_ro / len(task_ro)

    info_full = white.T @ white
    steps_before = z1p.RESTORE_START - z1p.GAP
    P_before = None
    for step, P in enumerate(z1p.posterior_path(scale_mat, model.innovation, model.stationary, info_full, steps_before), start=1):
        if step == steps_before:
            P_before = P
    d_g = decay ** z1p.GAP
    o_g = d_g[:, None] * d_g
    prior_gap88 = (o_g * P_before + model.stationary * (1.0 - o_g))[None, :, :]

    obj = z1p.OUTraceObjective(decay, model.innovation, prior_gap88, W, z1p.EARLY)
    ric_cells = np.sort(z1p.select_nested(obj, white, z1p.BUDGET, z1p.SHORTLIST)[0])

    design = z1p.RecoveryDesign(decay, model.innovation, white, W)
    fixed_plan = np.broadcast_to(ric_cells, (z1p.RESTORE, z1p.BUDGET))
    online_plan = design.rollout(prior_gap88[0], z1p.RESTORE, z1p.BUDGET)
    weights_sched = np.r_[np.full(z1p.EARLY, 0.5 / z1p.EARLY), np.full(z1p.RESTORE - z1p.EARLY, 0.5 / (z1p.RESTORE - z1p.EARLY))]
    sched_plan = z1p.optimize(design, prior_gap88, online_plan, np.concatenate((fixed_plan[None], online_plan[None])), weights_sched)

    proj = z1p._projection(V, noise, eligible_local)
    unit_noise = np.ones(z1p.RANK)
    all_active = np.ones(z1p.RANK, dtype=bool)
    n_win = len(eval_std) // z1p.WINDOW
    obs_eval = np.empty((n_win, z1p.RESTORE, z1p.ELIGIBLE_CELLS), dtype=np.float64)
    truth_unseen = np.empty((n_win, z1p.RESTORE, z1p.UNSEEN_PROBES), dtype=np.float64)
    ng_means = np.empty((n_win, z1p.RANK), dtype=np.float64)
    gap_means = np.empty((n_win, z1p.RANK), dtype=np.float64)
    ng_cov = gap_cov = None

    for w_idx in range(n_win):
        lo = w_idx * z1p.WINDOW
        win_std = eval_std[lo:lo + z1p.WINDOW]
        compact, _, _ = proj.reduce(win_std[:z1p.RESTORE_START])
        m, C = np.zeros(z1p.RANK), model.stationary.copy()
        for t in range(z1p.RESTORE_START):
            m, C, _, _ = update_latent_blocks(decay * m, scale_mat * C + model.innovation,
                                              [(proj.loading, compact[t], unit_noise, all_active)])
            if t + 1 == steps_before:
                gap_means[w_idx] = d_g * m
                if gap_cov is None:
                    gap_cov = o_g * C + model.stationary * (1.0 - o_g)
        ng_means[w_idx] = m
        if ng_cov is None:
            ng_cov = C
        obs_eval[w_idx] = eval_std[lo + z1p.RESTORE_START:lo + z1p.WINDOW, eligible_local]
        truth_unseen[w_idx] = u_eval_std[lo + z1p.RESTORE_START:lo + z1p.WINDOW]

    init_m = np.stack((gap_means, ng_means))
    init_c = np.stack((gap_cov, ng_cov))

    def score_plans(plans_list):
        early_mses, full_mses, all_rms, fast_hits = [], [], [], []
        for p in plans_list:
            path = z1p._walk_window(design, decay, H, inv_r, obs_eval, init_m, init_c, p)
            err = np.mean((path[0] @ unseen_ro.T - truth_unseen) ** 2, axis=-1)
            early_mses.append(float(err[:, :z1p.EARLY].mean()))
            full_mses.append(float(err.mean()))
            paired = np.sqrt(np.mean(((path[0] - path[1]) @ unseen_ro.T) ** 2, axis=-1))
            all_rms.append(paired)
            for tr in paired:
                onset = z1p.recover_onset(tr)
                fast_hits.append(onset is not None and onset < z1p.EARLY)
        sync = continuous_sync_metrics(np.concatenate(all_rms, axis=0), z1p.DT_S, z1p.EARLY)
        return {
            "early_rmse": float(np.sqrt(np.mean(early_mses))),
            "full_rmse": float(np.sqrt(np.mean(full_mses))),
            "fast_recovery_rate": float(np.mean(fast_hits)),
            "j_sync": sync["j_sync"],
            "j_sync_early": sync["j_sync_early"],
        }

    rand128, rand256 = [], []
    for s in z1p.RANDOM_SEEDS:
        perm = np.random.default_rng(s).permutation(z1p.ELIGIBLE_CELLS)
        rand128.append(np.broadcast_to(np.sort(perm[:z1p.BUDGET]), (z1p.RESTORE, z1p.BUDGET)))
        rand256.append(np.broadcast_to(np.sort(perm[:z1p.REFERENCE]), (z1p.RESTORE, z1p.REFERENCE)))

    return {
        "W": W,
        "white": white,
        "prior_gap88": prior_gap88,
        "fixed_riccati_cells": ric_cells,
        "strategies": {
            "fixed_random_128": score_plans(rand128),
            "fixed_riccati_128": score_plans([fixed_plan]),
            "scheduled_riccati_128": score_plans([sched_plan]),
            "fixed_random_256": score_plans(rand256),
        },
    }


def run_fish(cache_root: Path, fish: str, fish_idx: int, z1p_data: dict) -> dict:
    t0 = time.perf_counter()
    raw_all, _ = z1p.load_palieri_fish(cache_root, fish)
    valid_cols = z1p.filter_train_rois(raw_all, z1p.TRAIN_END)
    rng = np.random.default_rng(z1p.SEED + fish_idx)
    perm = rng.permutation(valid_cols)
    design_cols = np.sort(perm[:z1p.DESIGN_CELLS])
    unseen_cols = np.sort(perm[z1p.DESIGN_CELLS:z1p.DESIGN_CELLS + z1p.UNSEEN_PROBES])
    task_probe_local = np.zeros(z1p.DESIGN_CELLS, dtype=bool)
    task_probe_local[rng.permutation(z1p.DESIGN_CELLS)[:z1p.TASK_PROBES]] = True
    eligible_local = ~task_probe_local

    selected_cols = np.concatenate((design_cols, unseen_cols))
    raw_selected = np.ascontiguousarray(raw_all[:, selected_cols], dtype=np.float32)
    del raw_all

    # Load frozen 128-channel sets selected in Z1-P and map trace_id -> eligible local index
    eligible_ids = design_cols[eligible_local]
    id_to_idx = {int(tid): i for i, tid in enumerate(eligible_ids)}
    frozen_sets = {
        arm: np.array([id_to_idx[int(tid)] for tid in z1p_data["fish"][fish]["arms"][arm]["riccati_selected_trace_ids"]])
        for arm in z1p.ARMS
    }

    ablation = {}
    info_worlds = {}
    for prep in PREPROCESSORS:
        proc = raw_selected.astype(np.float64, copy=True) if prep == "raw_train_std" else z1p.preprocess_arm(raw_selected, prep, z1p.TRAIN_END, dt_s=z1p.DT_S)
        proc_design = proc[:, :z1p.DESIGN_CELLS]
        proc_unseen = proc[:, z1p.DESIGN_CELLS:]
        ablation[prep] = {}
        for basis_kind in BASIS_KINDS:
            ablation[prep][basis_kind] = {}
            for grid_kind in GRID_KINDS:
                fit = fit_ablation_cell(proc_design, z1p.TRAIN_END, basis_kind, grid_kind,
                                        rank=z1p.RANK, slow_rank=z1p.SLOW_RANK, dt_s=z1p.DT_S, seed=z1p.SEED + fish_idx)
                val_std = (proc_design[z1p.TRAIN_END:z1p.VAL_END] - fit["center"]) / fit["scale"]
                eval_std = (proc_design[z1p.VAL_END:z1p.EVAL_END] - fit["center"]) / fit["scale"]
                dim_scan = z1p._scan_prediction_rank(fit["z_train"], val_std, eval_std, fit["V"])
                model = fit["model"]
                taus = np.sort(np.asarray(model.fitted_decay_s[0], dtype=np.float64))
                q_diag = model.innovation.diagonal()
                p0_diag = model.stationary.diagonal()
                rec = _evaluate_cell_recovery(proc_design, proc_unseen, fit, eligible_local, task_probe_local)

                cell_row = {
                    "median_tau_s": float(np.median(taus)),
                    "p90_tau_s": float(np.percentile(taus, 90)),
                    "max_tau_s": float(taus.max()),
                    "n_slow_gt_64s": int(np.sum(taus > 64.0)),
                    "top4_taus_s": [float(v) for v in taus[-4:][::-1]],
                    "moment_rmse": float(model.moment_rmse),
                    "q_over_p0": float(np.sum(q_diag) / np.sum(p0_diag)),
                    "mean_obs_noise_r": float(np.mean(fit["noise"])),
                    "d_predict": int(dim_scan["d_predict"]),
                    "selected_eval_mse": float(dim_scan["selected_eval_mse"]),
                    "gap88_unseen": rec["strategies"],
                }
                ablation[prep][basis_kind][grid_kind] = cell_row

                # Target causal worlds for Fisher information-spectrum check
                if (prep, basis_kind, grid_kind) == ("raw_train_std", "slow_ortho", "grid_1024s"):
                    world_name = "target_raw_slow_ortho_1024s"
                elif (prep, basis_kind, grid_kind) == ("causal_ewma", "pca", "grid_64s"):
                    world_name = "target_causal_ewma_pca_64s"
                else:
                    world_name = None
                if world_name is not None:
                    obj = z1p.OUTraceObjective(model.transition.diagonal(), model.innovation, rec["prior_gap88"], rec["W"], z1p.EARLY)
                    target_cells = rec["fixed_riccati_cells"]
                    target_spec = fisher_spectrum_metrics(rec["white"], rec["W"], target_cells)
                    ref_eig = np.asarray(target_spec["eigvals"])
                    J_target = rec["white"][target_cells].T @ rec["white"][target_cells]
                    target_risk = float(obj.risks(J_target[None])[0])
                    entries = {}
                    tset = set(target_cells.tolist())
                    for arm, arm_cells in frozen_sets.items():
                        spec = fisher_spectrum_metrics(rec["white"], rec["W"], arm_cells, ref_eigvals=ref_eig)
                        rep = equal_set_replacement(tset, set(arm_cells.tolist()))
                        J_arm = rec["white"][arm_cells].T @ rec["white"][arm_cells]
                        risk_arm = float(obj.risks(J_arm[None])[0])
                        entries[arm] = {
                            **rep,
                            "task_risk": risk_arm,
                            "task_risk_ratio_vs_target_opt": float(risk_arm / target_risk),
                            "trace_WJ": spec["trace_WJ"],
                            "effective_rank": spec["effective_rank"],
                            "lambda_max": spec["lambda_max"],
                            "lambda_16": spec["lambda_16"],
                            "spectral_rel_l2_vs_target_opt": spec["spectral_rel_l2_vs_ref"],
                        }
                    # Compare against random 128 layouts
                    rand_specs = []
                    rand_risks = []
                    for s in z1p.RANDOM_SEEDS:
                        rc = np.sort(np.random.default_rng(s).permutation(z1p.ELIGIBLE_CELLS)[:z1p.BUDGET])
                        sp = fisher_spectrum_metrics(rec["white"], rec["W"], rc, ref_eigvals=ref_eig)
                        rand_specs.append(sp)
                        J_r = rec["white"][rc].T @ rec["white"][rc]
                        rand_risks.append(float(obj.risks(J_r[None])[0]))
                    entries["random_128_mean"] = {
                        "jaccard": float(np.mean([equal_set_replacement(tset, set(np.random.default_rng(s).permutation(z1p.ELIGIBLE_CELLS)[:z1p.BUDGET].tolist()))["jaccard"] for s in z1p.RANDOM_SEEDS])),
                        "task_risk": float(np.mean(rand_risks)),
                        "task_risk_ratio_vs_target_opt": float(np.mean(rand_risks) / target_risk),
                        "trace_WJ": float(np.mean([sp["trace_WJ"] for sp in rand_specs])),
                        "effective_rank": float(np.mean([sp["effective_rank"] for sp in rand_specs])),
                        "spectral_rel_l2_vs_target_opt": float(np.mean([sp["spectral_rel_l2_vs_ref"] for sp in rand_specs])),
                    }
                    info_worlds[world_name] = {
                        "target_opt_risk": target_risk,
                        "target_opt_trace_WJ": target_spec["trace_WJ"],
                        "target_opt_effective_rank": target_spec["effective_rank"],
                        "sets": entries,
                    }

    print(f"[Z1-P2 {fish}] done in {time.perf_counter() - t0:.1f}s", flush=True)
    return {"ablation": ablation, "info_spectrum_equivalence": info_worlds, "elapsed_s": round(time.perf_counter() - t0, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--z1p-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    z1p_data = json.loads(args.z1p_results.read_text(encoding="utf-8"))
    fish_reports = {fish: run_fish(args.cache, fish, idx, z1p_data) for idx, fish in enumerate(z1p.FISH)}

    # Aggregate 3x2x2 ablation across fish
    summary_ablation = {}
    for prep in PREPROCESSORS:
        summary_ablation[prep] = {}
        for basis_kind in BASIS_KINDS:
            summary_ablation[prep][basis_kind] = {}
            for grid_kind in GRID_KINDS:
                rows = [fish_reports[f]["ablation"][prep][basis_kind][grid_kind] for f in z1p.FISH]
                summary_ablation[prep][basis_kind][grid_kind] = {
                    "max_tau_s_mean": float(np.mean([r["max_tau_s"] for r in rows])),
                    "n_slow_gt_64s_mean": float(np.mean([r["n_slow_gt_64s"] for r in rows])),
                    "moment_rmse_mean": float(np.mean([r["moment_rmse"] for r in rows])),
                    "q_over_p0_mean": float(np.mean([r["q_over_p0"] for r in rows])),
                    "d_predict_by_fish": {f: fish_reports[f]["ablation"][prep][basis_kind][grid_kind]["d_predict"] for f in z1p.FISH},
                    "sched_early_rmse": float(np.sqrt(np.mean([r["gap88_unseen"]["scheduled_riccati_128"]["early_rmse"] ** 2 for r in rows]))),
                    "sched_j_sync": float(np.mean([r["gap88_unseen"]["scheduled_riccati_128"]["j_sync"] for r in rows])),
                    "rand128_j_sync": float(np.mean([r["gap88_unseen"]["fixed_random_128"]["j_sync"] for r in rows])),
                    "ric128_j_sync": float(np.mean([r["gap88_unseen"]["fixed_riccati_128"]["j_sync"] for r in rows])),
                    "rand256_j_sync": float(np.mean([r["gap88_unseen"]["fixed_random_256"]["j_sync"] for r in rows])),
                }

    summary_info = {}
    for wname in fish_reports[z1p.FISH[0]]["info_spectrum_equivalence"]:
        keys = fish_reports[z1p.FISH[0]]["info_spectrum_equivalence"][wname]["sets"].keys()
        summary_info[wname] = {
            k: {
                metric: float(np.mean([fish_reports[f]["info_spectrum_equivalence"][wname]["sets"][k][metric] for f in z1p.FISH]))
                for metric in ("task_risk_ratio_vs_target_opt", "trace_WJ", "effective_rank", "spectral_rel_l2_vs_target_opt")
            }
            for k in keys
        }
        for k in keys:
            if "replacement_rate_formula" in fish_reports[z1p.FISH[0]]["info_spectrum_equivalence"][wname]["sets"][k]:
                summary_info[wname][k]["replacement_rate_mean"] = float(np.mean([
                    fish_reports[f]["info_spectrum_equivalence"][wname]["sets"][k]["replacement_rate_formula"] for f in z1p.FISH
                ]))

    report = {
        "schema": "magi_v2.z1_p2_ablation_and_info_spectrum.v1",
        "scope": "Palieri two-fish 3x2x2 slow-drift ablation and Fisher spectrum equivalence; ZAPBench taxis sealed",
        "fish": fish_reports,
        "summary_ablation": summary_ablation,
        "summary_info_spectrum": summary_info,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Z1-P2] wrote {args.output} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
