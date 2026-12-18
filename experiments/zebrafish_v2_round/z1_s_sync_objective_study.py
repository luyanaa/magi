"""Z1-S (exp/magi-v2-sync-objective): Synchronization contraction operator M_T & Pareto study."""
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

from decoder import sync_operator_selection as sos  # noqa: E402
from decoder.zebrafish_observation_filter import update_latent_blocks  # noqa: E402

if __package__:
    from . import (
        z1_p_preprocessing_causality as z1p,
        z1_p2_ablation_and_info_spectrum as p2,
        z1_x_budget_and_sync as zx,
    )
else:
    import z1_p_preprocessing_causality as z1p
    import z1_p2_ablation_and_info_spectrum as p2
    import z1_x_budget_and_sync as zx

CAUSAL_ARMS = ("raw_slow_drift", "causal_ewma")
XB_BUDGET = 70
XB_REF = 140
SWITCH_SWEEP = (0.0, 0.02, 0.05, 0.15)


def run_synthetic_mismatch_study() -> dict:
    """Contrast est / sync_op / sync_worst / joint on an anisotropic drift + innovation-mismatch world."""
    rng = np.random.default_rng(20261301)
    dt_s = 0.5
    d, c, budget, frames, n_win = 16, 256, 12, 12, 80
    taus = np.r_[np.full(8, 1.5), np.linspace(15.0, 35.0, 8)]
    decay = np.exp(-dt_s / taus)
    p0 = np.r_[np.full(8, 1.4), np.full(8, 1.6)]
    Q = np.diag(p0 * (1.0 - decay ** 2))
    Q_chol = np.sqrt(Q)

    # Disjoint anisotropic sensor banks: bank A observes fast noisy modes 0:8; bank B observes slow modes 8:16
    H = np.zeros((c, d), dtype=np.float64)
    H[:128, :8] = rng.normal(0.0, 0.45, size=(128, 8))
    H[128:240, 8:16] = rng.normal(0.0, 0.30, size=(112, 8))
    # Weak bottleneck on mode 15: only channels 240..256 see mode 15 cleanly
    H[240:256, 8:15] = rng.normal(0.0, 0.12, size=(16, 7))
    H[240:256, 15] = rng.uniform(0.45, 0.65, size=16)

    noise_r = np.r_[np.full(128, 0.5), np.full(128, 0.4)]
    inv_r = 1.0 / noise_r
    white = H * np.sqrt(inv_r[:, None])
    readout = np.eye(d, dtype=np.float64)
    W = readout.T @ readout / d

    # Nested initial covariances: fast modes have high steady-state P_ref (small C0),
    # slow modes have low P_ref (huge post-gap C0 with extra spike along bottleneck mode 15).
    P0_ref = np.diag(np.r_[np.full(8, 0.90), np.full(7, 0.12), [0.06]])
    C0_diag = np.r_[np.full(8, 0.18), np.full(7, 1.25), [2.20]]
    P0_gap = P0_ref + np.diag(C0_diag)

    policies = {
        "sched_est": sos.rollout_policy_schedule(decay, Q, white, W, P0_gap, P0_ref, frames, budget, mode="est"),
        "sched_sync_op": sos.rollout_policy_schedule(decay, Q, white, W, P0_gap, P0_ref, frames, budget, mode="sync_op"),
        "sched_sync_worst": sos.rollout_policy_schedule(decay, Q, white, W, P0_gap, P0_ref, frames, budget, mode="sync_worst"),
        "sched_joint_0.5": sos.rollout_policy_schedule(decay, Q, white, W, P0_gap, P0_ref, frames, budget, mode="joint", alpha=0.5),
    }

    def simulate_regime(kind: str) -> dict:
        x_true = np.empty((n_win, frames, d), dtype=np.float64)
        obs = np.empty((n_win, frames, c), dtype=np.float64)
        x = rng.normal(size=(n_win, d)) @ np.sqrt(P0_ref)
        m_ref = x + rng.normal(size=(n_win, d)) @ np.sqrt(P0_ref)
        m_gap = m_ref + rng.normal(size=(n_win, d)) * np.sqrt(C0_diag)
        ar_eps = np.zeros((n_win, d))
        for t in range(frames):
            if kind == "matched_gaussian":
                eps_x = rng.normal(size=(n_win, d)) @ Q_chol
                eps_y = rng.normal(size=(n_win, c)) * np.sqrt(noise_r)
            else:
                # Heavy-tailed + AR(1)-correlated process & observation bursts (strong innovation mismatch)
                ar_eps = 0.70 * ar_eps + (rng.standard_t(df=4.0, size=(n_win, d)) / np.sqrt(2.0)) @ (1.6 * Q_chol)
                eps_x = ar_eps
                eps_y = (rng.standard_t(df=4.0, size=(n_win, c)) / np.sqrt(2.0)) * np.sqrt(2.0 * noise_r)
            x = x * decay + eps_x
            x_true[:, t, :] = x
            obs[:, t, :] = x @ H.T + eps_y
        init_m = np.stack((m_gap, m_ref))
        init_c = np.stack((P0_gap, P0_ref))

        out = {}
        for pname, plan in policies.items():
            nom = sos.rollout_filter_operators(decay, Q, white, W, P0_gap, P0_ref, plan, verify_identities=True)
            emp = sos.decompose_empirical_sync_step(
                decay, Q, H, inv_r, obs, init_m, init_c, plan, readout, verify_recursion=True
            )
            err_gap = emp["path_gap"] - x_true
            mode15_sync = float(np.sqrt(np.mean((emp["path_gap"][:, :, 15] - emp["path_ref"][:, :, 15]) ** 2)))
            j_emp = float(dt_s * emp["empirical_d_sync_sq"].sum())
            j_nom_exact = float(dt_s * nom["sync_exact_curve"].sum())
            out[pname] = {
                "early_state_rmse": float(np.sqrt(np.mean(err_gap[:, :4] ** 2))),
                "full_state_rmse": float(np.sqrt(np.mean(err_gap ** 2))),
                "empirical_j_sync": j_emp,
                "nominal_j_sync_op": float(dt_s * nom["sync_op_curve"].sum()),
                "nominal_j_gain": float(dt_s * nom["gain_curve"].sum()),
                "nominal_j_sync_exact": j_nom_exact,
                "nominal_j_worst": nom["J_worst"],
                "empirical_j_gain_inj": float(dt_s * emp["empirical_gain_inj_sq"].sum()),
                "mismatch_excess_j": float(j_emp - j_nom_exact),
                "bottleneck_mode15_sync_rms": mode15_sync,
                "slow_bank_fraction": float(np.mean(plan >= 128)),
                "bottleneck_bank_fraction": float(np.mean(plan >= 240)),
            }
        return out

    return {
        "matched_gaussian": simulate_regime("matched_gaussian"),
        "correlated_heavy_tail_mismatch": simulate_regime("correlated_heavy_tail_mismatch"),
    }


def _switch_rate(plan: np.ndarray) -> float:
    return sum(sos._switched(plan[t - 1], plan[t]) for t in range(1, len(plan))) / float(plan.shape[1] * max(1, len(plan) - 1))


def run_palieri_xb_fish(cache_root: Path, fish: str, fish_idx: int) -> dict:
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

    raw_sel = np.ascontiguousarray(raw_all[:, np.concatenate((design_cols, unseen_cols))], dtype=np.float32)
    del raw_all

    arms_out = {}
    for arm in CAUSAL_ARMS:
        t_arm = time.perf_counter()
        proc = z1p.preprocess_arm(raw_sel, arm, z1p.TRAIN_END, dt_s=z1p.DT_S)
        proc_d, proc_u = proc[:, :z1p.DESIGN_CELLS], proc[:, z1p.DESIGN_CELLS:]
        fit = z1p.fit_arm_chart_and_ou(proc_d, arm, z1p.TRAIN_END, dt_s=z1p.DT_S, seed=z1p.SEED + fish_idx)

        center, scale, V, noise, z_train, model = (
            fit["center"], fit["scale"], fit["V"], fit["noise"], fit["z_train"], fit["model"]
        )
        eval_std = (proc_d[z1p.VAL_END:z1p.EVAL_END] - center) / scale
        u_train = proc_u[:z1p.TRAIN_END]
        u_center = u_train.mean(axis=0)
        u_scale = np.maximum(u_train.std(axis=0), 1e-6)
        unseen_ro = np.linalg.lstsq(z_train, (u_train - u_center) / u_scale, rcond=None)[0].T
        u_eval_std = (proc_u[z1p.VAL_END:z1p.EVAL_END] - u_center) / u_scale

        decay = model.transition.diagonal()
        scale_mat = decay[:, None] * decay
        H = V[eligible_local]
        r = noise[eligible_local]
        inv_r = 1.0 / r
        white = H / np.sqrt(r[:, None])
        task_ro = V[task_probe_local]
        W = task_ro.T @ task_ro / len(task_ro)

        # Longest gap (88 frames = 44 s) & no-gap equilibrium covariance
        info_full = white.T @ white
        steps_before = z1p.RESTORE_START - z1p.GAP
        P_before = None
        P_nogap = None
        for step, P in enumerate(z1p.posterior_path(scale_mat, model.innovation, model.stationary, info_full, z1p.RESTORE_START), start=1):
            if step == steps_before:
                P_before = P.copy()
            if step == z1p.RESTORE_START:
                P_nogap = P.copy()
        dg = decay ** z1p.GAP
        og = dg[:, None] * dg
        P0_gap = 0.5 * ((og * P_before + model.stationary * (1.0 - og)) + (og * P_before + model.stationary * (1.0 - og)).T)
        P0_ref = 0.5 * (P_nogap + P_nogap.T)
        # Ensure exact nested PSD difference (gap >= nogap up to 1e-13 Cholesky jitter)
        diff_eig, diff_vec = np.linalg.eigh(0.5 * ((P0_gap - P0_ref) + (P0_gap - P0_ref).T))
        if diff_eig.min() < 0.0:
            P0_gap = P0_ref + (diff_vec * np.maximum(diff_eig, 0.0)) @ diff_vec.T

        # Prepare Eval windows
        proj = z1p._projection(V, noise, eligible_local)
        unit_noise = np.ones(z1p.RANK)
        all_active = np.ones(z1p.RANK, dtype=bool)
        n_win = len(eval_std) // z1p.WINDOW
        obs_eval = np.empty((n_win, z1p.RESTORE, z1p.ELIGIBLE_CELLS), dtype=np.float64)
        truth_unseen = np.empty((n_win, z1p.RESTORE, z1p.UNSEEN_PROBES), dtype=np.float64)
        ng_means = np.empty((n_win, z1p.RANK), dtype=np.float64)
        gap_means = np.empty((n_win, z1p.RANK), dtype=np.float64)
        for w_idx in range(n_win):
            lo = w_idx * z1p.WINDOW
            win_std = eval_std[lo:lo + z1p.WINDOW]
            compact, _, _ = proj.reduce(win_std[:z1p.RESTORE_START])
            m, C = np.zeros(z1p.RANK), model.stationary.copy()
            for t in range(z1p.RESTORE_START):
                m, C, _, _ = update_latent_blocks(decay * m, scale_mat * C + model.innovation,
                                                  [(proj.loading, compact[t], unit_noise, all_active)])
                if t + 1 == steps_before:
                    gap_means[w_idx] = dg * m
            ng_means[w_idx] = m
            obs_eval[w_idx] = eval_std[lo + z1p.RESTORE_START:lo + z1p.WINDOW, eligible_local]
            truth_unseen[w_idx] = u_eval_std[lo + z1p.RESTORE_START:lo + z1p.WINDOW]

        init_m, init_c = np.stack((gap_means, ng_means)), np.stack((P0_gap, P0_ref))
        design = z1p.RecoveryDesign(decay, model.innovation, white, W)

        # Build static & dynamic plans across objectives (budget = 70ch)
        plans = {}
        for mode in ("est", "sync_op", "sync_worst"):
            cells = sos.select_static_mask(decay, model.innovation, white, W, P0_gap, P0_ref, z1p.EARLY, XB_BUDGET, mode=mode, shortlist=8)
            plans[f"fixed_{mode}"] = np.broadcast_to(cells, (z1p.RESTORE, XB_BUDGET))
            plans[f"sched_{mode}"] = sos.rollout_policy_schedule(decay, model.innovation, white, W, P0_gap, P0_ref, z1p.RESTORE, XB_BUDGET, mode=mode)

        for alpha in (0.25, 0.50, 0.75):
            plans[f"sched_joint_a{alpha:.2f}"] = sos.rollout_policy_schedule(
                decay, model.innovation, white, W, P0_gap, P0_ref, z1p.RESTORE, XB_BUDGET, mode="joint", alpha=alpha
            )

        menu = np.stack([
            plans["fixed_est"],
            plans["fixed_sync_op"],
            plans["sched_est"],
            plans["sched_sync_op"],
            plans["sched_sync_worst"],
        ])
        weights_sched = np.r_[np.full(z1p.EARLY, 0.5 / z1p.EARLY), np.full(z1p.RESTORE - z1p.EARLY, 0.5 / (z1p.RESTORE - z1p.EARLY))]
        for sw_w in SWITCH_SWEEP:
            plans[f"pareto_a0.50_sw{sw_w:.2f}"] = sos.optimize_pareto_schedule(
                decay, model.innovation, white, W, P0_gap, P0_ref, plans["sched_sync_op"], menu, weights_sched,
                alpha=0.50, switch_weight=sw_w, max_sweeps=3,
            )

        rand70_plans = [
            np.broadcast_to(np.sort(np.random.default_rng(s).permutation(z1p.ELIGIBLE_CELLS)[:XB_BUDGET]), (z1p.RESTORE, XB_BUDGET))
            for s in z1p.RANDOM_SEEDS
        ]
        rand140_plans = [
            np.broadcast_to(np.sort(np.random.default_rng(s).permutation(z1p.ELIGIBLE_CELLS)[:XB_REF]), (z1p.RESTORE, XB_REF))
            for s in z1p.RANDOM_SEEDS
        ]

        # Weakest-16 unseen probes by training V-projection norm
        probe_norm = np.sum(unseen_ro ** 2, axis=1)
        weak_idx = np.argsort(probe_norm, kind="stable")[:16]

        def eval_policy(plan_list: list[np.ndarray], *, dropout: bool = False) -> dict:
            early_mses, full_mses, weak_mses, paired_list, fast_hits = [], [], [], [], []
            emp_j_list, nom_op_list, nom_exact_list, emp_inj_list = [], [], [], []
            profiles = zx.TWO_SEC_SLOTS if dropout else ((),)
            for p in plan_list:
                for slots in profiles:
                    arr = zx.build_arrivals(z1p.RESTORE, 2, slots) if slots else None
                    emp = sos.decompose_empirical_sync_step(
                        decay, model.innovation, H, inv_r, obs_eval, init_m, init_c, p, unseen_ro,
                        arrivals=arr, verify_recursion=True,
                    )
                    err_cells = (emp["path_gap"] @ unseen_ro.T - truth_unseen) ** 2
                    err = err_cells.mean(axis=-1)
                    early_mses.append(float(err[:, :z1p.EARLY].mean()))
                    full_mses.append(float(err.mean()))
                    weak_mses.append(float(err_cells[:, :z1p.EARLY, weak_idx].mean()))
                    paired = np.sqrt(np.mean(((emp["path_gap"] - emp["path_ref"]) @ unseen_ro.T) ** 2, axis=-1))
                    paired_list.append(paired)
                    for tr in paired:
                        onset = z1p.recover_onset(tr, threshold=z1p.RECOVERY_RMS, streak=z1p.RECOVERY_STREAK)
                        fast_hits.append(onset is not None and onset < z1p.EARLY)
                    emp_j_list.append(float(z1p.DT_S * emp["empirical_d_sync_sq"].sum()))
                    nom_op_list.append(float(z1p.DT_S * emp["nominal_sync_op_sq"].sum()))
                    emp_inj_list.append(float(z1p.DT_S * emp["empirical_gain_inj_sq"].sum()))
                    if arr is None:
                        nom_exact_list.append(float(z1p.DT_S * emp["nominal_exact_sq"].sum()))

            sync = p2.continuous_sync_metrics(np.concatenate(paired_list, axis=0), z1p.DT_S, z1p.EARLY)
            res = {
                "early_rmse": float(np.sqrt(np.mean(early_mses))),
                "full_rmse": float(np.sqrt(np.mean(full_mses))),
                "weak16_early_rmse": float(np.sqrt(np.mean(weak_mses))),
                "fast_recovery_rate": float(np.mean(fast_hits)),
                "j_sync": sync["j_sync"],
                "j_sync_early": sync["j_sync_early"],
                "nominal_j_sync_op": float(np.mean(nom_op_list)),
                "empirical_j_gain_inj": float(np.mean(emp_inj_list)),
                "switch_rate": float(_switch_rate(plan_list[0])),
            }
            if nom_exact_list:
                nom_ex = float(np.mean(nom_exact_list))
                res["nominal_j_sync_exact"] = nom_ex
                res["mismatch_excess_j"] = float(sync["j_sync"] - nom_ex)
            if not dropout:
                nom = sos.rollout_filter_operators(decay, model.innovation, white, W, P0_gap, P0_ref, plan_list[0])
                res["model_j_est"] = nom["J_est"]
                res["model_j_sync_op"] = nom["J_sync_op"]
                res["model_j_worst"] = nom["J_worst"]
            return res

        nominal = {k: eval_policy([p], dropout=False) for k, p in plans.items()}
        nominal["fixed_random_70"] = eval_policy(rand70_plans, dropout=False)
        nominal["fixed_random_140"] = eval_policy(rand140_plans, dropout=False)

        dropout_keys = ("fixed_est", "fixed_sync_op", "sched_est", "sched_sync_op", "sched_sync_worst", "pareto_a0.50_sw0.05")
        dropout = {k: eval_policy([plans[k]], dropout=True) for k in dropout_keys}
        dropout["fixed_random_70"] = eval_policy(rand70_plans, dropout=True)
        dropout["fixed_random_140"] = eval_policy(rand140_plans, dropout=True)

        # Pairwise set replacement between fixed_est and fixed_sync_op / fixed_sync_worst
        repl_op = p2.equal_set_replacement(set(plans["fixed_est"][0].tolist()), set(plans["fixed_sync_op"][0].tolist()))
        repl_worst = p2.equal_set_replacement(set(plans["fixed_est"][0].tolist()), set(plans["fixed_sync_worst"][0].tolist()))

        arms_out[arm] = {
            "elapsed_s": round(time.perf_counter() - t_arm, 2),
            "fixed_est_vs_sync_op": repl_op,
            "fixed_est_vs_sync_worst": repl_worst,
            "nominal_gap88": nominal,
            "dropout_2s_stress_gap88": dropout,
        }
        print(
            f"[Z1-S {fish}] {arm}: fix_est J={nominal['fixed_est']['j_sync']:.4f} "
            f"fix_op J={nominal['fixed_sync_op']['j_sync']:.4f} | "
            f"sched_est J={nominal['sched_est']['j_sync']:.4f} sched_op J={nominal['sched_sync_op']['j_sync']:.4f} "
            f"({arms_out[arm]['elapsed_s']}s)",
            flush=True,
        )

    return {"arms": arms_out, "elapsed_s": round(time.perf_counter() - t0, 2)}


def _aggregate_palieri(fish_reports: dict[str, dict]) -> dict:
    out = {}
    for arm in CAUSAL_ARMS:
        out[arm] = {}
        for blk in ("nominal_gap88", "dropout_2s_stress_gap88"):
            keys = fish_reports[z1p.FISH[0]]["arms"][arm][blk].keys()
            out[arm][blk] = {}
            for k in keys:
                rows = [fish_reports[f]["arms"][arm][blk][k] for f in z1p.FISH]
                agg = {
                    "early_rmse": float(np.sqrt(np.mean([r["early_rmse"] ** 2 for r in rows]))),
                    "full_rmse": float(np.sqrt(np.mean([r["full_rmse"] ** 2 for r in rows]))),
                    "weak16_early_rmse": float(np.sqrt(np.mean([r["weak16_early_rmse"] ** 2 for r in rows]))),
                    "fast_recovery_rate": float(np.mean([r["fast_recovery_rate"] for r in rows])),
                    "j_sync": float(np.mean([r["j_sync"] for r in rows])),
                    "j_sync_early": float(np.mean([r["j_sync_early"] for r in rows])),
                    "nominal_j_sync_op": float(np.mean([r["nominal_j_sync_op"] for r in rows])),
                    "empirical_j_gain_inj": float(np.mean([r["empirical_j_gain_inj"] for r in rows])),
                    "switch_rate": float(np.mean([r["switch_rate"] for r in rows])),
                }
                if "mismatch_excess_j" in rows[0]:
                    agg["nominal_j_sync_exact"] = float(np.mean([r["nominal_j_sync_exact"] for r in rows]))
                    agg["mismatch_excess_j"] = float(np.mean([r["mismatch_excess_j"] for r in rows]))
                if "model_j_est" in rows[0]:
                    agg["model_j_est"] = float(np.mean([r["model_j_est"] for r in rows]))
                    agg["model_j_sync_op"] = float(np.mean([r["model_j_sync_op"] for r in rows]))
                    agg["model_j_worst"] = float(np.mean([r["model_j_worst"] for r in rows]))
                out[arm][blk][k] = agg
        out[arm]["mean_fixed_est_vs_sync_op_repl"] = float(np.mean([
            fish_reports[f]["arms"][arm]["fixed_est_vs_sync_op"]["replacement_rate_formula"] for f in z1p.FISH
        ]))
        out[arm]["mean_fixed_est_vs_sync_worst_repl"] = float(np.mean([
            fish_reports[f]["arms"][arm]["fixed_est_vs_sync_worst"]["replacement_rate_formula"] for f in z1p.FISH
        ]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    synthetic = run_synthetic_mismatch_study()
    fish_reports = {fish: run_palieri_xb_fish(args.cache, fish, idx) for idx, fish in enumerate(z1p.FISH)}
    report = {
        "schema": "magi_v2.z1_s_sync_objective_study.v1",
        "branch": "exp/magi-v2-sync-objective",
        "scope": "Synchronization contraction operator M_T vs estimation risk J_est; taxis sealed",
        "synthetic_mismatch": synthetic,
        "fish": fish_reports,
        "summary_palieri_xb": _aggregate_palieri(fish_reports),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Z1-S] wrote {args.output} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
