"""Z1-X: Cross-sampling-rate & observation information-budget audit with continuous J_sync."""
from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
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
    from . import z1_p_preprocessing_causality as z1p, z1_p2_ablation_and_info_spectrum as p2
    from .z1_recovery_schedule import switched
else:
    import z1_p_preprocessing_causality as z1p
    import z1_p2_ablation_and_info_spectrum as p2
    from z1_recovery_schedule import switched

CAUSAL_ARMS = ("raw_slow_drift", "causal_ewma")
STRATEGIES = ("fixed_random", "rotating_random", "fixed_riccati", "scheduled_riccati", "scheduled_ack_cursor", "fixed_random_ref")
TWO_SEC_SLOTS = tuple(combinations(range(7), 2))


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    dt_s: float
    decimate: int
    budget: int
    ref_budget: int
    warm: int
    gaps: tuple[int, ...]
    early: int
    restore: int
    streak: int
    burst_len: int
    moment_lags: tuple[int, ...]

    @property
    def max_gap(self) -> int:
        return max(self.gaps)

    @property
    def restore_start(self) -> int:
        return self.warm + self.max_gap

    @property
    def window(self) -> int:
        return self.restore_start + self.restore

    @property
    def rate_ch_per_s(self) -> float:
        return self.budget / self.dt_s


REGIMES = (
    RegimeSpec("X-A_2hz_128", 0.50, 1, 128, 256, 30, (6, 11, 22, 44, 88), 10, 37, 5, 2, (0, 1, 2, 4, 6, 10, 15, 22, 36)),
    RegimeSpec("X-B_2hz_70", 0.50, 1, 70, 140, 30, (6, 11, 22, 44, 88), 10, 37, 5, 2, (0, 1, 2, 4, 6, 10, 15, 22, 36)),
    RegimeSpec("X-C_1hz_128", 1.00, 2, 128, 256, 15, (3, 6, 11, 22, 44), 5, 19, 3, 1, (0, 1, 2, 3, 5, 7, 11, 18)),
    RegimeSpec("X-C_1hz_140", 1.00, 2, 140, 280, 15, (3, 6, 11, 22, 44), 5, 19, 3, 1, (0, 1, 2, 3, 5, 7, 11, 18)),
)


def decimate_causal(arr: np.ndarray, decimate: int) -> np.ndarray:
    """Strictly causal frame decimation without future smoothing."""
    if decimate <= 1:
        return arr
    return np.ascontiguousarray(arr[::decimate])


def build_arrivals(restore_frames: int, burst_len: int, slots: tuple[int, ...]) -> np.ndarray:
    """Construct boolean arrival vector over `restore_frames`, dropping `burst_len` frames per 1-sec slot."""
    arrived = np.ones(restore_frames, dtype=bool)
    for slot in slots:
        lo = slot * burst_len
        arrived[lo:min(restore_frames, lo + burst_len)] = False
    return arrived


@dataclass(frozen=True)
class PairedRecoveryInputs:
    """Independent readers of (frame, commanded channels), each returning (windows, channels)."""

    receiver: Callable[[int, np.ndarray], np.ndarray]
    reference: Callable[[int, np.ndarray], np.ndarray]


def walk_with_arrivals(design: z1p.RecoveryDesign, decay: np.ndarray, loading: np.ndarray,
                       inv_noise: np.ndarray, obs_window: np.ndarray | PairedRecoveryInputs,
                       init_means: np.ndarray, init_covs: np.ndarray,
                       plan: np.ndarray, *, arrivals: np.ndarray | None = None,
                       advance_on_ack: bool = False,
                       record_actual: Callable[[int, np.ndarray | None, np.ndarray], None] | None = None,
                       ) -> tuple[np.ndarray, np.ndarray, float]:
    """Issue commands before delivery; only the reference reads a missed packet.

    A dense standardized array is the historical shared-input path. Paired readers
    can maintain independent preprocessing state. The recorder gets the received
    packet (or None on a miss) and the receiver's posterior covariance.
    """
    restore, budget = plan.shape
    n_events, d = init_means.shape[1], len(decay)
    mean = init_means.copy()  # (2, n_events, d)
    P = init_covs.copy()      # (2, d, d)
    path = np.empty((2, n_events, restore, d), dtype=np.float64)
    used = np.empty((restore, budget), dtype=int)
    cursor = 0
    paired = isinstance(obs_window, PairedRecoveryInputs)
    for t in range(restore):
        cells = plan[cursor] if advance_on_ack else plan[t]
        used[t] = cells
        arrived = True if arrivals is None else bool(arrivals[t])
        H = loading[cells]
        delivered = None
        if arrived:
            cursor += 1
            P = design.update(P, design.information(cells))
            K = P @ (H.T * inv_noise[cells])  # (2, d, c)
            mean = mean * decay
            if paired:
                delivered = obs_window.receiver(t, cells)
                obs = np.stack((delivered, obs_window.reference(t, cells)))
            else:
                delivered = obs_window[:, t, cells]
                obs = delivered[None, :, :]
            innov = obs - (mean @ H.T)
            mean = mean + np.einsum("gdc,gnc->gnd", K, innov)
        else:
            P_missed = design.scale * P[0] + design.noise
            P_ref = design.update(P[1:2], design.information(cells))
            K_ref = P_ref[0] @ (H.T * inv_noise[cells])
            mean[0] = mean[0] * decay
            mean[1] = mean[1] * decay
            obs_ref = obs_window.reference(t, cells) if paired else obs_window[:, t, cells]
            innov_ref = obs_ref - (mean[1] @ H.T)
            mean[1] = mean[1] + innov_ref @ K_ref.T
            P = np.stack((P_missed, P_ref[0]))
        path[:, :, t, :] = mean
        if record_actual is not None:
            record_actual(t, delivered, P[0])
    swaps = sum(switched(used[t - 1], used[t]) for t in range(1, restore))
    switch_rate = swaps / float(budget * max(1, restore - 1))
    return path, used, switch_rate


def _fit_arm_with_lags(design_txc: np.ndarray, arm: str, train_end: int,
                       dt_s: float, moment_lags: tuple[int, ...], seed: int) -> dict:
    train = np.asarray(design_txc[:train_end], dtype=np.float64)
    center = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0), 1e-6)
    y_train = (train - center) / scale
    if arm == "raw_slow_drift":
        trend = z1p._causal_ewma_baseline(y_train, dt_s, z1p.EWMA_TAU_S)
        V_slow = z1p._basis(trend, z1p.SLOW_RANK, np.random.default_rng(seed + 11))
        y_rem = y_train - (y_train @ V_slow) @ V_slow.T
        V_dyn = z1p._basis(y_rem, z1p.RANK - z1p.SLOW_RANK, np.random.default_rng(seed + 13))
        V = z1p._orthonorm_split(V_slow, V_dyn)
    else:
        V = z1p._basis(y_train, z1p.RANK, np.random.default_rng(seed + 17))
    z_train = y_train @ V
    resid = y_train - z_train @ V.T
    noise = np.maximum(np.einsum("tc,tc->c", resid, resid) / len(y_train), 1e-4)
    projected_r = (V ** 2).T @ noise

    lags = np.asarray(moment_lags, dtype=np.int64)
    moments = np.stack([
        np.einsum("td,td->d", z_train[:len(z_train) - lag], z_train[lag:]) / (len(z_train) - lag)
        for lag in lags
    ])
    moments[0] -= projected_r
    t = dt_s * lags
    if arm == "raw_slow_drift":
        a_s, _, amp_s, err_s = z1p._fit_grid(moments[:, :z1p.SLOW_RANK], t, 1.0 / z1p.SLOW_DECAY_GRID_S, None)
        a_d, _, amp_d, err_d = z1p._fit_grid(moments[:, z1p.SLOW_RANK:], t, 1.0 / z1p.DECAY_GRID_S, None)
        a = np.concatenate((a_s, a_d))
        amp = np.concatenate((amp_s, amp_d))
        err = float(np.sqrt((z1p.SLOW_RANK * err_s ** 2 + (z1p.RANK - z1p.SLOW_RANK) * err_d ** 2) / z1p.RANK))
        model = z1p._discrete("direct_ou_slow_drift", a, None, amp, dt_s, None, err)
    else:
        a, _, amp, err = z1p._fit_grid(moments, t, 1.0 / z1p.DECAY_GRID_S, None)
        model = z1p._discrete("direct_ou", a, None, amp, dt_s, None, err)
    return {"center": center, "scale": scale, "V": V, "noise": noise, "z_train": z_train, "model": model}


def _score_plans(reg: RegimeSpec, design: z1p.RecoveryDesign, decay: np.ndarray,
                 H: np.ndarray, inv_r: np.ndarray, obs_eval: np.ndarray,
                 init_pairs: dict[int, tuple[np.ndarray, np.ndarray]],
                 ro: np.ndarray, truth: np.ndarray, plans_by_seed: list[np.ndarray],
                 *, per_gap_plan: bool = False, arrivals: np.ndarray | None = None,
                 advance_on_ack: bool = False, gaps_to_run: tuple[int, ...] | None = None) -> dict:
    run_gaps = reg.gaps if gaps_to_run is None else gaps_to_run
    early_mses, full_mses, paired_list, fast_hits, switches = [], [], [], [], []
    weak_mses = []
    # Weakest-observable 16 probes along training V-projected energy
    probe_norm = np.sum(ro ** 2, axis=1)
    weak_idx = np.argsort(probe_norm, kind="stable")[:16]
    for plan in plans_by_seed:
        for g in run_gaps:
            g_idx = reg.gaps.index(g)
            p_g = plan[g_idx] if per_gap_plan else np.broadcast_to(plan, (reg.restore, plan.shape[-1]))
            init_m, init_c = init_pairs[g]
            path, _, sw = walk_with_arrivals(design, decay, H, inv_r, obs_eval, init_m, init_c, p_g,
                                             arrivals=arrivals, advance_on_ack=advance_on_ack)
            switches.append(sw)
            err_cells = (path[0] @ ro.T - truth) ** 2
            err = err_cells.mean(axis=-1)
            early_mses.append(float(err[:, :reg.early].mean()))
            full_mses.append(float(err.mean()))
            weak_mses.append(float(err_cells[:, :reg.early, weak_idx].mean()))
            paired = np.sqrt(np.mean(((path[0] - path[1]) @ ro.T) ** 2, axis=-1))
            paired_list.append(paired)
            for tr in paired:
                onset = z1p.recover_onset(tr, threshold=z1p.RECOVERY_RMS, streak=reg.streak)
                fast_hits.append(onset is not None and onset < reg.early)
    sync = p2.continuous_sync_metrics(np.concatenate(paired_list, axis=0), reg.dt_s, reg.early)
    return {
        "early_rmse": float(np.sqrt(np.mean(early_mses))),
        "full_rmse": float(np.sqrt(np.mean(full_mses))),
        "weak16_early_rmse": float(np.sqrt(np.mean(weak_mses))),
        "fast_recovery_rate": float(np.mean(fast_hits)),
        "switch_rate": float(np.mean(switches)),
        "j_sync": sync["j_sync"],
        "j_sync_early": sync["j_sync_early"],
        "j_sync_p90": sync["j_sync_p90"],
        "d_sync_early_end": sync["d_sync_early_end"],
    }


def _run_regime(reg: RegimeSpec, proc_design: np.ndarray, proc_unseen: np.ndarray,
                fit: dict, eligible_local: np.ndarray, task_probe_local: np.ndarray,
                train_end: int, eval_start: int, eval_end: int) -> dict:
    center, scale, V, noise, z_train, model = (
        fit["center"], fit["scale"], fit["V"], fit["noise"], fit["z_train"], fit["model"]
    )
    eval_std = (proc_design[eval_start:eval_end] - center) / scale
    u_train = proc_unseen[:train_end]
    u_center = u_train.mean(axis=0)
    u_scale = np.maximum(u_train.std(axis=0), 1e-6)
    unseen_ro = np.linalg.lstsq(z_train, (u_train - u_center) / u_scale, rcond=None)[0].T
    u_eval_std = (proc_unseen[eval_start:eval_end] - u_center) / u_scale

    decay = model.transition.diagonal()
    scale_mat = decay[:, None] * decay
    H = V[eligible_local]
    r = noise[eligible_local]
    inv_r = 1.0 / r
    white = H / np.sqrt(r[:, None])
    task_ro = V[task_probe_local]
    W = task_ro.T @ task_ro / len(task_ro)

    info_full = white.T @ white
    before = {reg.restore_start - g: g for g in reg.gaps}
    prior_by_gap = {}
    for step, P in enumerate(z1p.posterior_path(scale_mat, model.innovation, model.stationary, info_full, max(before)), start=1):
        if step in before:
            g = before[step]
            dg = decay ** g
            og = dg[:, None] * dg
            prior_by_gap[g] = og * P + model.stationary * (1.0 - og)
    priors = np.stack([prior_by_gap[g] for g in reg.gaps])

    obj = z1p.OUTraceObjective(decay, model.innovation, priors, W, reg.early)
    ric_cells = np.sort(z1p.select_nested(obj, white, reg.budget, z1p.SHORTLIST)[0])
    design = z1p.RecoveryDesign(decay, model.innovation, white, W)
    fixed_plan = np.broadcast_to(ric_cells, (reg.restore, reg.budget))
    online_plans = np.stack([design.rollout(P, reg.restore, reg.budget) for P in priors])
    menu = np.concatenate((fixed_plan[None], online_plans))
    weights_sched = np.r_[np.full(reg.early, 0.5 / reg.early), np.full(reg.restore - reg.early, 0.5 / (reg.restore - reg.early))]
    sched_plans = np.stack([z1p.optimize(design, P[None], plan, menu, weights_sched)
                            for P, plan in zip(priors, online_plans, strict=True)])

    rand_fixed, rand_rot, rand_ref = [], [], []
    for s in z1p.RANDOM_SEEDS:
        perm = np.random.default_rng(s).permutation(z1p.ELIGIBLE_CELLS)
        rand_fixed.append(np.sort(perm[:reg.budget])[None, :])
        rand_ref.append(np.sort(perm[:reg.ref_budget])[None, :])
        rot_perm = np.random.default_rng(s).permutation(z1p.ELIGIBLE_CELLS)
        if reg.restore * reg.budget <= len(rot_perm):
            rot = np.sort(rot_perm[:reg.restore * reg.budget].reshape(reg.restore, reg.budget), axis=1)
        else:
            # Disjoint chunked draws wrap deterministically when total slots exceed eligible pool
            rot_rng = np.random.default_rng(s + 999)
            rot = np.stack([np.sort(rot_rng.choice(z1p.ELIGIBLE_CELLS, size=reg.budget, replace=False)) for _ in range(reg.restore)])
        rand_rot.append(rot)

    # Prepare evaluation windows
    proj = z1p._projection(V, noise, eligible_local)
    unit_noise = np.ones(z1p.RANK)
    all_active = np.ones(z1p.RANK, dtype=bool)
    n_win = len(eval_std) // reg.window
    obs_eval = np.empty((n_win, reg.restore, z1p.ELIGIBLE_CELLS), dtype=np.float64)
    truth_unseen = np.empty((n_win, reg.restore, z1p.UNSEEN_PROBES), dtype=np.float64)
    ng_means = np.empty((n_win, z1p.RANK), dtype=np.float64)
    ng_cov = None
    gap_means = {g: np.empty((n_win, z1p.RANK), dtype=np.float64) for g in reg.gaps}
    gap_covs = {}

    for w_idx in range(n_win):
        lo = w_idx * reg.window
        win_std = eval_std[lo:lo + reg.window]
        compact, _, _ = proj.reduce(win_std[:reg.restore_start])
        m, C = np.zeros(z1p.RANK), model.stationary.copy()
        wanted = {reg.restore_start, *(reg.restore_start - g for g in reg.gaps)}
        prefix = {}
        for t in range(reg.restore_start):
            m, C, _, _ = update_latent_blocks(decay * m, scale_mat * C + model.innovation,
                                              [(proj.loading, compact[t], unit_noise, all_active)])
            if t + 1 in wanted:
                prefix[t + 1] = (m.copy(), C.copy())
        ng_means[w_idx], cov_ng = prefix[reg.restore_start]
        if ng_cov is None:
            ng_cov = cov_ng
        for g in reg.gaps:
            m0, C0 = prefix[reg.restore_start - g]
            dg = decay ** g
            og = dg[:, None] * dg
            gap_means[g][w_idx] = dg * m0
            if g not in gap_covs:
                gap_covs[g] = og * C0 + model.stationary * (1.0 - og)
        obs_eval[w_idx] = eval_std[lo + reg.restore_start:lo + reg.window, eligible_local]
        truth_unseen[w_idx] = u_eval_std[lo + reg.restore_start:lo + reg.window]

    init_pairs = {g: (np.stack((gap_means[g], ng_means)), np.stack((gap_covs[g], ng_cov))) for g in reg.gaps}

    # Built-in runtime audit: NaN drop isolation & nominal ACK equivalence
    g_max = reg.max_gap
    test_arr = build_arrivals(reg.restore, reg.burst_len, TWO_SEC_SLOTS[0])
    obs_nan = obs_eval.copy()
    obs_nan[:, ~test_arr, :] = np.nan
    p_clean, u_clean, _ = walk_with_arrivals(design, decay, H, inv_r, obs_eval, *init_pairs[g_max],
                                             sched_plans[-1], arrivals=test_arr, advance_on_ack=True)
    p_nan, u_nan, _ = walk_with_arrivals(design, decay, H, inv_r, obs_nan, *init_pairs[g_max],
                                         sched_plans[-1], arrivals=test_arr, advance_on_ack=True)
    np.testing.assert_array_equal(p_clean[0], p_nan[0])
    np.testing.assert_array_equal(u_clean, u_nan)

    p_nom, u_nom, _ = walk_with_arrivals(design, decay, H, inv_r, obs_eval, *init_pairs[g_max], sched_plans[-1], arrivals=None, advance_on_ack=False)
    p_ack, u_ack, _ = walk_with_arrivals(design, decay, H, inv_r, obs_eval, *init_pairs[g_max], sched_plans[-1], arrivals=None, advance_on_ack=True)
    np.testing.assert_array_equal(p_nom, p_ack)
    np.testing.assert_array_equal(u_nom, u_ack)

    # 1. Nominal across all 5 gaps (and longest gap separately)
    strat_inputs = {
        "fixed_random": (rand_fixed, False, False),
        "rotating_random": (rand_rot, False, False),
        "fixed_riccati": ([fixed_plan], False, False),
        "scheduled_riccati": ([sched_plans], True, False),
        "scheduled_ack_cursor": ([sched_plans], True, True),
        "fixed_random_ref": (rand_ref, False, False),
    }
    nominal_all = {
        s: _score_plans(reg, design, decay, H, inv_r, obs_eval, init_pairs, unseen_ro, truth_unseen,
                        pl, per_gap_plan=pgp, advance_on_ack=ack)
        for s, (pl, pgp, ack) in strat_inputs.items()
    }
    nominal_longest = {
        s: _score_plans(reg, design, decay, H, inv_r, obs_eval, init_pairs, unseen_ro, truth_unseen,
                        pl, per_gap_plan=pgp, advance_on_ack=ack, gaps_to_run=(g_max,))
        for s, (pl, pgp, ack) in strat_inputs.items()
    }

    # 2. Matched 2.0-second dropout stress (21 combinations of two 1s slots inside [0, 7s)) on longest gap
    stress = {}
    for s, (pl, pgp, ack) in strat_inputs.items():
        prof_rows = []
        for slots in TWO_SEC_SLOTS:
            arr = build_arrivals(reg.restore, reg.burst_len, slots)
            res = _score_plans(reg, design, decay, H, inv_r, obs_eval, init_pairs, unseen_ro, truth_unseen,
                               pl, per_gap_plan=pgp, arrivals=arr, advance_on_ack=ack, gaps_to_run=(g_max,))
            prof_rows.append(res)
        worst_j = max(prof_rows, key=lambda r: r["j_sync"])
        stress[s] = {
            "early_rmse": float(np.sqrt(np.mean([r["early_rmse"] ** 2 for r in prof_rows]))),
            "full_rmse": float(np.sqrt(np.mean([r["full_rmse"] ** 2 for r in prof_rows]))),
            "fast_recovery_rate": float(np.mean([r["fast_recovery_rate"] for r in prof_rows])),
            "switch_rate": float(np.mean([r["switch_rate"] for r in prof_rows])),
            "j_sync": float(np.mean([r["j_sync"] for r in prof_rows])),
            "j_sync_early": float(np.mean([r["j_sync_early"] for r in prof_rows])),
            "worst_profile_j_sync": float(worst_j["j_sync"]),
            "worst_profile_fast_rate": float(min(r["fast_recovery_rate"] for r in prof_rows)),
        }

    return {
        "n_windows": int(n_win),
        "rate_ch_per_s": reg.rate_ch_per_s,
        "ref_rate_ch_per_s": reg.ref_budget / reg.dt_s,
        "nominal_all_gaps": nominal_all,
        "nominal_longest_gap": nominal_longest,
        "dropout_2s_stress_longest_gap": stress,
    }


def run_fish(cache_root: Path, fish: str, fish_idx: int) -> dict:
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

    raw_2hz = np.ascontiguousarray(raw_all[:, np.concatenate((design_cols, unseen_cols))], dtype=np.float32)
    del raw_all
    raw_1hz = decimate_causal(raw_2hz, 2)

    out = {}
    for arm in CAUSAL_ARMS:
        t_arm = time.perf_counter()
        proc_2hz = z1p.preprocess_arm(raw_2hz, arm, z1p.TRAIN_END, dt_s=0.50)
        fit_2hz = _fit_arm_with_lags(proc_2hz[:, :z1p.DESIGN_CELLS], arm, z1p.TRAIN_END, 0.50, REGIMES[0].moment_lags, z1p.SEED + fish_idx)

        t_1hz = z1p.TRAIN_END // 2
        v_1hz = z1p.VAL_END // 2
        e_1hz = z1p.EVAL_END // 2
        proc_1hz = z1p.preprocess_arm(raw_1hz, arm, t_1hz, dt_s=1.00)
        fit_1hz = _fit_arm_with_lags(proc_1hz[:, :z1p.DESIGN_CELLS], arm, t_1hz, 1.00, REGIMES[2].moment_lags, z1p.SEED + fish_idx)

        reg_results = {}
        for reg in REGIMES:
            if reg.decimate == 1:
                reg_results[reg.name] = _run_regime(
                    reg, proc_2hz[:, :z1p.DESIGN_CELLS], proc_2hz[:, z1p.DESIGN_CELLS:],
                    fit_2hz, eligible_local, task_probe_local, z1p.TRAIN_END, z1p.VAL_END, z1p.EVAL_END
                )
            else:
                reg_results[reg.name] = _run_regime(
                    reg, proc_1hz[:, :z1p.DESIGN_CELLS], proc_1hz[:, z1p.DESIGN_CELLS:],
                    fit_1hz, eligible_local, task_probe_local, t_1hz, v_1hz, e_1hz
                )
        out[arm] = reg_results
        print(f"[Z1-X {fish}] {arm} done in {time.perf_counter() - t_arm:.1f}s", flush=True)

    return {"arms": out, "elapsed_s": round(time.perf_counter() - t0, 2)}


def _aggregate(fish_reports: dict[str, dict]) -> dict:
    summary = {}
    for arm in CAUSAL_ARMS:
        summary[arm] = {}
        for reg in REGIMES:
            rname = reg.name
            summary[arm][rname] = {}
            for block in ("nominal_all_gaps", "nominal_longest_gap", "dropout_2s_stress_longest_gap"):
                summary[arm][rname][block] = {}
                for strat in STRATEGIES:
                    rows = [fish_reports[f]["arms"][arm][rname][block][strat] for f in z1p.FISH]
                    summary[arm][rname][block][strat] = {
                        "early_rmse": float(np.sqrt(np.mean([r["early_rmse"] ** 2 for r in rows]))),
                        "full_rmse": float(np.sqrt(np.mean([r["full_rmse"] ** 2 for r in rows]))),
                        "weak16_early_rmse": float(np.sqrt(np.mean([r["weak16_early_rmse"] ** 2 for r in rows]))) if "weak16_early_rmse" in rows[0] else None,
                        "fast_recovery_rate": float(np.mean([r["fast_recovery_rate"] for r in rows])),
                        "j_sync": float(np.mean([r["j_sync"] for r in rows])),
                        "j_sync_early": float(np.mean([r["j_sync_early"] for r in rows])),
                        "switch_rate": float(np.mean([r["switch_rate"] for r in rows])),
                    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    fish_reports = {fish: run_fish(args.cache, fish, idx) for idx, fish in enumerate(z1p.FISH)}
    report = {
        "schema": "magi_v2.z1_x_budget_and_sync.v1",
        "scope": "Palieri two-fish X-A/X-B/X-C cross-rate observation budget audit with continuous J_sync; taxis sealed",
        "regimes": {r.name: {"dt_s": r.dt_s, "budget": r.budget, "ref_budget": r.ref_budget,
                             "rate_ch_per_s": r.rate_ch_per_s, "gaps": list(r.gaps),
                             "early": r.early, "restore": r.restore, "streak": r.streak, "burst_len": r.burst_len}
                    for r in REGIMES},
        "fish": fish_reports,
        "summary": _aggregate(fish_reports),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Z1-X] wrote {args.output} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
