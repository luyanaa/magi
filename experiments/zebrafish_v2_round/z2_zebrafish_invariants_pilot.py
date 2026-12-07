"""Z2: Bidirectional label-free population invariants pilot (Fish_0 <-> Fish_1, dev-only)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import nnls

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decoder import block_diag_orth  # noqa: E402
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
FEWSHOT_PREFIX = 600  # 300 s @ 2.0 Hz
XB_BUDGET = 70
XB_REF = 140

D_MULTI = 8
HORIZONS_S = np.array([5.0, 10.0, 15.0], dtype=np.float64)
OFFSETS_FRAMES = (10, 20, 30)  # @ 2.0 Hz
N_MULTI = D_MULTI * len(OFFSETS_FRAMES)  # 24D
LENGTHSCALES_S = (2.5, 10.0, 30.0)
GAMMA = 0.5
FIT_END = 600
CAL_END = 1200


def shrink_decay_spectrum(target_rates: np.ndarray, donor_rates: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Rank-matched log-rate shrinkage of target modal decay rates toward donor's spectrum."""
    t_arr = np.maximum(np.asarray(target_rates, dtype=np.float64), 1e-9)
    d_arr = np.maximum(np.asarray(donor_rates, dtype=np.float64), 1e-9)
    if t_arr.shape != d_arr.shape:
        raise ValueError(f"Rate shape mismatch: {t_arr.shape} vs {d_arr.shape}")
    order = np.argsort(t_arr, kind="stable")
    d_sorted = np.sort(d_arr, kind="stable")
    blended_sorted = np.exp((1.0 - gamma) * np.log(t_arr[order]) + gamma * np.log(d_sorted))
    out = np.empty_like(t_arr)
    out[order] = blended_sorted
    return out


def multi_horizon_persistence_residuals(z: np.ndarray, lo: int, hi: int,
                                        offsets: tuple[int, ...] = OFFSETS_FRAMES,
                                        stride: int = 10) -> np.ndarray:
    """Build persistence forecast residuals z_{t+h} - z_t stacked across horizons."""
    offs = np.asarray(offsets, dtype=np.int64)
    idx = np.arange(lo, hi - int(offs[-1]), stride, dtype=np.int64)
    if idx.size < 2:
        raise ValueError(f"Insufficient origins in [{lo}, {hi}) for max offset {offs[-1]}")
    return (z[idx[:, None] + offs] - z[idx, None]).reshape(-1, len(offsets) * z.shape[1])


def invariant_priors_kron(donor_cov: np.ndarray, d: int = D_MULTI,
                          horizons_s: np.ndarray = HORIZONS_S,
                          lengthscales_s: tuple[float, ...] = LENGTHSCALES_S) -> dict[str, np.ndarray]:
    """Extract O(d)-invariant isotropic, temporal Kronecker, and NNLS spectral priors."""
    h = len(horizons_s)
    K = np.einsum("iaja->ij", donor_cov.reshape(h, d, h, d)) / float(d)
    K = 0.5 * (K + K.T)
    sd = np.sqrt(np.maximum(np.diag(K), 1e-12))
    dist = np.abs(horizons_s[:, None] - horizons_s)
    bank = np.stack([np.exp(-dist / tau) for tau in lengthscales_s])
    weights, _ = nnls(bank.reshape(len(bank), -1).T, (K / np.outer(sd, sd)).ravel())
    if float(weights.sum()) <= 1e-12:
        weights = np.ones(len(lengthscales_s), dtype=np.float64)
    smooth = np.einsum("k,kij->ij", weights / weights.sum(), bank) * np.outer(sd, sd)
    smooth = 0.5 * (smooth + smooth.T)
    iso = np.eye(h * d) * (float(np.trace(donor_cov)) / float(h * d))
    return {
        "population_isotropic": iso,
        "population_temporal": np.kron(K, np.eye(d)),
        "population_spectral": np.kron(smooth, np.eye(d)),
    }


def score_calibrated_gaussian(cov: np.ndarray, cal: np.ndarray, test: np.ndarray) -> dict:
    """Target-only variance & 90% radius calibration (zero test leakage)."""
    n_dim = cal.shape[1]
    reg = cov + np.eye(n_dim) * max(1e-8, 1e-4 * float(np.trace(cov)) / n_dim)
    L = np.linalg.cholesky(0.5 * (reg + reg.T))
    cal_m = np.sum(np.linalg.solve(L, cal.T) ** 2, axis=0)
    scale = max(1e-8, float(cal_m.mean()) / n_dim)
    q_idx = min(len(cal), int(np.ceil(0.90 * (len(cal) + 1)))) - 1
    q90 = max(1e-8, float(np.partition(cal_m, q_idx)[q_idx]) / scale)
    d2 = np.sum(np.linalg.solve(L, test.T) ** 2, axis=0) / scale
    logdet = float(2.0 * np.sum(np.log(np.diag(L))) + n_dim * np.log(scale))
    return {
        "nll_nd": float(0.5 * (n_dim * np.log(2.0 * np.pi) + logdet + float(d2.mean()))),
        "coverage90": float(np.mean(d2 <= q90)),
        "log_radius_per_dim": float(0.5 * (logdet / n_dim + np.log(q90))),
        "cal_scale": float(scale),
        "q90": float(q90),
    }


def normalized_contraction_summary(curve_rms: np.ndarray, dt_s: float, early_frames: int) -> dict:
    """Normalize D_sync(t) by D_sync(0) and compute effective initial contraction rate."""
    arr = np.asarray(curve_rms, dtype=np.float64)
    d0 = max(float(arr[0]), 1e-12)
    norm = arr / d0
    span_early = max(dt_s, (early_frames - 1) * dt_s)
    lam_early = float(-np.log(max(norm[early_frames - 1], 1e-12)) / span_early)
    span_full = max(dt_s, (len(arr) - 1) * dt_s)
    lam_full = float(-np.log(max(norm[-1], 1e-12)) / span_full)
    return {
        "d_sync_t0": float(arr[0]),
        "norm_at_early_end": float(norm[early_frames - 1]),
        "norm_at_final": float(norm[-1]),
        "lambda_sync_early_per_s": lam_early,
        "lambda_sync_full_per_s": lam_full,
        "norm_curve": [float(v) for v in norm],
    }


def _evaluate_xb_with_model(model: z1p.Model, fit_chart: dict, proc_design: np.ndarray,
                            proc_unseen: np.ndarray, eligible_local: np.ndarray,
                            task_probe_local: np.ndarray, prefix_len: int) -> dict:
    """Score X-B (2Hz, 70ch) longest-gap 88 recovery for fixed & scheduled Riccati under a candidate OU model."""
    center, scale, V, noise = fit_chart["center"], fit_chart["scale"], fit_chart["V"], fit_chart["noise"]
    z_prefix = fit_chart["z_train"]
    u_prefix = proc_unseen[:prefix_len]
    u_center = u_prefix.mean(axis=0)
    u_scale = np.maximum(u_prefix.std(axis=0), 1e-6)
    unseen_ro = np.linalg.lstsq(z_prefix, (u_prefix - u_center) / u_scale, rcond=None)[0].T
    eval_std = (proc_design[z1p.VAL_END:z1p.EVAL_END] - center) / scale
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
    dg = decay ** z1p.GAP
    og = dg[:, None] * dg
    prior_gap88 = (og * P_before + model.stationary * (1.0 - og))[None, :, :]

    obj = z1p.OUTraceObjective(decay, model.innovation, prior_gap88, W, z1p.EARLY)
    ric_cells = np.sort(z1p.select_nested(obj, white, XB_BUDGET, z1p.SHORTLIST)[0])
    design = z1p.RecoveryDesign(decay, model.innovation, white, W)
    fixed_plan = np.broadcast_to(ric_cells, (z1p.RESTORE, XB_BUDGET))
    online_plan = design.rollout(prior_gap88[0], z1p.RESTORE, XB_BUDGET)
    w_sched = np.r_[np.full(z1p.EARLY, 0.5 / z1p.EARLY), np.full(z1p.RESTORE - z1p.EARLY, 0.5 / (z1p.RESTORE - z1p.EARLY))]
    sched_plan = z1p.optimize(design, prior_gap88, online_plan, np.concatenate((fixed_plan[None], online_plan[None])), w_sched)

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
                gap_means[w_idx] = dg * m
                if gap_cov is None:
                    gap_cov = og * C + model.stationary * (1.0 - og)
        ng_means[w_idx] = m
        if ng_cov is None:
            ng_cov = C
        obs_eval[w_idx] = eval_std[lo + z1p.RESTORE_START:lo + z1p.WINDOW, eligible_local]
        truth_unseen[w_idx] = u_eval_std[lo + z1p.RESTORE_START:lo + z1p.WINDOW]

    init_m, init_c = np.stack((gap_means, ng_means)), np.stack((gap_cov, ng_cov))
    out = {}
    for sname, plan in (("fixed_riccati_70", fixed_plan), ("scheduled_riccati_70", sched_plan)):
        path = z1p._walk_window(design, decay, H, inv_r, obs_eval, init_m, init_c, plan)
        err = np.mean((path[0] @ unseen_ro.T - truth_unseen) ** 2, axis=-1)
        paired = np.sqrt(np.mean(((path[0] - path[1]) @ unseen_ro.T) ** 2, axis=-1))
        hits = [o is not None and o < z1p.EARLY for o in (z1p.recover_onset(tr) for tr in paired)]
        sync = p2.continuous_sync_metrics(paired, z1p.DT_S, z1p.EARLY)
        contr = normalized_contraction_summary(np.asarray(sync["d_sync_curve_rms"]), z1p.DT_S, z1p.EARLY)
        out[sname] = {
            "early_rmse": float(np.sqrt(err[:, :z1p.EARLY].mean())),
            "full_rmse": float(np.sqrt(err.mean())),
            "fast_recovery_rate": float(np.mean(hits)),
            "j_sync": sync["j_sync"],
            "j_sync_early": sync["j_sync_early"],
            "contraction": contr,
        }
    return out


def run_pilot(cache_root: Path) -> dict:
    t0 = time.perf_counter()
    fish_data = {}
    for idx, fish in enumerate(z1p.FISH):
        raw_all, _ = z1p.load_palieri_fish(cache_root, fish)
        valid_cols = z1p.filter_train_rois(raw_all, z1p.TRAIN_END)
        rng = np.random.default_rng(z1p.SEED + idx)
        perm = rng.permutation(valid_cols)
        design_cols = np.sort(perm[:z1p.DESIGN_CELLS])
        unseen_cols = np.sort(perm[z1p.DESIGN_CELLS:z1p.DESIGN_CELLS + z1p.UNSEEN_PROBES])
        task_probe_local = np.zeros(z1p.DESIGN_CELLS, dtype=bool)
        task_probe_local[rng.permutation(z1p.DESIGN_CELLS)[:z1p.TASK_PROBES]] = True
        raw_sel = np.ascontiguousarray(raw_all[:, np.concatenate((design_cols, unseen_cols))], dtype=np.float32)
        del raw_all
        fish_data[fish] = {
            "idx": idx,
            "raw": raw_sel,
            "eligible_local": ~task_probe_local,
            "task_probe_local": task_probe_local,
        }

    arms_out = {}
    for arm in CAUSAL_ARMS:
        t_arm = time.perf_counter()
        full_fits = {}
        few_fits = {}
        proc_map = {}
        for fish in z1p.FISH:
            fd = fish_data[fish]
            proc = z1p.preprocess_arm(fd["raw"], arm, z1p.TRAIN_END, dt_s=z1p.DT_S)
            proc_d, proc_u = proc[:, :z1p.DESIGN_CELLS], proc[:, z1p.DESIGN_CELLS:]
            proc_map[fish] = (proc_d, proc_u)
            full_fits[fish] = z1p.fit_arm_chart_and_ou(proc_d, arm, z1p.TRAIN_END, dt_s=z1p.DT_S, seed=z1p.SEED + fd["idx"])
            few_fits[fish] = z1p.fit_arm_chart_and_ou(proc_d, arm, FEWSHOT_PREFIX, dt_s=z1p.DT_S, seed=z1p.SEED + fd["idx"])

        # 1 & 2. Cross-fish decay spectrum & normalized process-noise comparison (full Train)
        f0, f1 = z1p.FISH
        taus0 = np.sort(np.asarray(full_fits[f0]["model"].fitted_decay_s[0], dtype=np.float64))
        taus1 = np.sort(np.asarray(full_fits[f1]["model"].fitted_decay_s[0], dtype=np.float64))
        rates0 = -np.log(np.sort(full_fits[f0]["model"].transition.diagonal())[::-1]) / z1p.DT_S
        rates1 = -np.log(np.sort(full_fits[f1]["model"].transition.diagonal())[::-1]) / z1p.DT_S

        q0 = np.sort(full_fits[f0]["model"].innovation.diagonal() / full_fits[f0]["model"].stationary.diagonal())
        q1 = np.sort(full_fits[f1]["model"].innovation.diagonal() / full_fits[f1]["model"].stationary.diagonal())
        cross_spectrum = {
            "tau_log_corr": float(np.corrcoef(np.log(taus0), np.log(taus1))[0, 1]),
            "tau_median_abs_log_diff": float(np.median(np.abs(np.log(taus0) - np.log(taus1)))),
            "tau_f0_quantiles_s": [float(np.percentile(taus0, p)) for p in (10, 50, 90, 100)],
            "tau_f1_quantiles_s": [float(np.percentile(taus1, p)) for p in (10, 50, 90, 100)],
            "q_over_p0_f0": float(full_fits[f0]["model"].innovation.trace() / full_fits[f0]["model"].stationary.trace()),
            "q_over_p0_f1": float(full_fits[f1]["model"].innovation.trace() / full_fits[f1]["model"].stationary.trace()),
            "sorted_modal_q_p0_corr": float(np.corrcoef(q0, q1)[0, 1]),
            "sorted_modal_q_p0_l1_mean": float(np.mean(np.abs(q0 - q1))),
            "obs_noise_r_median": {
                f0: float(np.median(full_fits[f0]["noise"])),
                f1: float(np.median(full_fits[f1]["noise"])),
            },
        }

        # 3 & 4. Bidirectional transfer (f0 <-> f1): few-shot OU shrinkage, D7.4e residual cov, contraction curves
        directions = {}
        contraction_curves = {}
        rot_rng = np.random.default_rng(z1p.SEED + 77)
        for donor, target in ((f0, f1), (f1, f0)):
            key = f"{donor}->{target}"
            td = fish_data[target]
            proc_d, proc_u = proc_map[target]
            t_few = few_fits[target]["model"]
            t_full = full_fits[target]["model"]
            d_full = full_fits[donor]["model"]

            # Few-shot order-matched log-rate shrinkage toward donor full spectrum
            a_tgt = -np.log(t_few.transition.diagonal()) / z1p.DT_S
            a_don = -np.log(d_full.transition.diagonal()) / z1p.DT_S
            a_shrunk = shrink_decay_spectrum(a_tgt, a_don, gamma=GAMMA)
            rho_shrunk = np.exp(-a_shrunk * z1p.DT_S)
            p0_tgt = t_few.stationary.diagonal()
            q_shrunk = p0_tgt * (1.0 - rho_shrunk ** 2)
            shrunk_model = z1p.Model(
                "direct_ou_donor_shrunk",
                np.diag(rho_shrunk),
                np.diag(q_shrunk),
                t_few.stationary.copy(),
                t_few.emission_slice,
                None,
                [(1.0 / a_shrunk).tolist()],
                t_few.moment_rmse,
            )

            xb_local = _evaluate_xb_with_model(t_few, few_fits[target], proc_d, proc_u,
                                               td["eligible_local"], td["task_probe_local"], FEWSHOT_PREFIX)
            xb_shrunk = _evaluate_xb_with_model(shrunk_model, few_fits[target], proc_d, proc_u,
                                                td["eligible_local"], td["task_probe_local"], FEWSHOT_PREFIX)
            xb_oracle = _evaluate_xb_with_model(t_full, full_fits[target], proc_d, proc_u,
                                                td["eligible_local"], td["task_probe_local"], z1p.TRAIN_END)
            contraction_curves[target] = {
                s: xb_oracle[s]["contraction"] for s in ("fixed_riccati_70", "scheduled_riccati_70")
            }

            # D7.4e multi-horizon persistence residuals in D_MULTI=8 leading modes
            donor_z_full = (proc_map[donor][0][:z1p.TRAIN_END] - full_fits[donor]["center"]) / full_fits[donor]["scale"] @ full_fits[donor]["V"][:, :D_MULTI]
            donor_err = multi_horizon_persistence_residuals(donor_z_full, 0, z1p.TRAIN_END)
            donor_cov = (donor_err.T @ donor_err) / len(donor_err)

            tgt_z_all = (proc_d - few_fits[target]["center"]) / few_fits[target]["scale"] @ few_fits[target]["V"][:, :D_MULTI]
            e_fit = multi_horizon_persistence_residuals(tgt_z_all, 0, FIT_END)
            e_cal = multi_horizon_persistence_residuals(tgt_z_all, FIT_END, CAL_END)
            e_eval = multi_horizon_persistence_residuals(tgt_z_all, z1p.VAL_END, z1p.EVAL_END)
            local_cov = (e_fit.T @ e_fit) / len(e_fit)
            local_cov += np.eye(N_MULTI) * max(1e-8, 1e-3 * float(np.trace(local_cov)) / N_MULTI)

            priors = invariant_priors_kron(donor_cov, D_MULTI, HORIZONS_S, LENGTHSCALES_S)
            # Check exact donor O(d) orthogonal rotation invariance
            Q_orth, _ = np.linalg.qr(rot_rng.standard_normal((D_MULTI, D_MULTI)))
            B = block_diag_orth(Q_orth, n_blocks=len(HORIZONS_S))
            priors_rot = invariant_priors_kron(B.T @ donor_cov @ B, D_MULTI, HORIZONS_S, LENGTHSCALES_S)
            rot_err = {k: float(np.max(np.abs(priors[k] - priors_rot[k]))) for k in priors}
            assert max(rot_err.values()) < 1e-11, rot_err

            cov_arms = {"local": local_cov}
            for k, p_cov in priors.items():
                cov_arms[k] = (1.0 - GAMMA) * local_cov + GAMMA * p_cov

            cov_scores = {k: score_calibrated_gaussian(mat, e_cal, e_eval) for k, mat in cov_arms.items()}
            directions[key] = {
                "xb_fewshot_transfer": {
                    "fewshot_local_300s": xb_local,
                    "fewshot_donor_shrunk": xb_shrunk,
                    "full_train_1890s": xb_oracle,
                },
                "d74e_24d_residuals": cov_scores,
                "donor_rotation_invariance_max_err": rot_err,
            }

        # Sync contraction correlation between Fish 0 and Fish 1 under full Train X-B
        c0 = np.asarray(contraction_curves[f0]["scheduled_riccati_70"]["norm_curve"])
        c1 = np.asarray(contraction_curves[f1]["scheduled_riccati_70"]["norm_curve"])
        c0_fix = np.asarray(contraction_curves[f0]["fixed_riccati_70"]["norm_curve"])
        c1_fix = np.asarray(contraction_curves[f1]["fixed_riccati_70"]["norm_curve"])

        arms_out[arm] = {
            "elapsed_s": round(time.perf_counter() - t_arm, 2),
            "cross_fish_spectrum": cross_spectrum,
            "directions": directions,
            "contraction_comparison": {
                "by_fish": contraction_curves,
                "scheduled_norm_curve_corr": float(np.corrcoef(c0, c1)[0, 1]),
                "scheduled_norm_curve_mae": float(np.mean(np.abs(c0 - c1))),
                "fixed_norm_curve_corr": float(np.corrcoef(c0_fix, c1_fix)[0, 1]),
                "fixed_norm_curve_mae": float(np.mean(np.abs(c0_fix - c1_fix))),
            },
        }
        print(f"[Z2 {arm}] done in {arms_out[arm]['elapsed_s']}s", flush=True)

    return {
        "schema": "magi_v2.z2_zebrafish_invariants_pilot.v1",
        "scope": "Development-only bidirectional Fish_0 <-> Fish_1 label-free invariants; non-blind, taxis sealed",
        "arms": arms_out,
        "summary": _summarize(arms_out),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _summarize(arms_out: dict) -> dict:
    out = {}
    for arm, adata in arms_out.items():
        dirs = list(adata["directions"].values())
        d74_keys = ("local", "population_isotropic", "population_temporal", "population_spectral")
        d74_mean = {
            k: {
                m: float(np.mean([d["d74e_24d_residuals"][k][m] for d in dirs]))
                for m in ("nll_nd", "coverage90", "log_radius_per_dim")
            }
            for k in d74_keys
        }
        xb_mean = {
            regime: {
                strat: {
                    m: float(np.mean([d["xb_fewshot_transfer"][regime][strat][m] for d in dirs]))
                    for m in ("early_rmse", "full_rmse", "fast_recovery_rate", "j_sync")
                }
                for strat in ("fixed_riccati_70", "scheduled_riccati_70")
            }
            for regime in ("fewshot_local_300s", "fewshot_donor_shrunk", "full_train_1890s")
        }
        out[arm] = {
            "cross_fish_spectrum": adata["cross_fish_spectrum"],
            "d74e_24d_mean": d74_mean,
            "xb_fewshot_mean": xb_mean,
            "contraction": adata["contraction_comparison"],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_pilot(args.cache)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Z2] wrote {args.output} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
