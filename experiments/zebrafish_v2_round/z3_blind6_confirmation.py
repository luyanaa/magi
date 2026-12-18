"""Z3 (exp/magi-v2-sync-objective): Pre-registered Blind-6 Zenodo confirmation study.

Runs strictly offline using locally verified `blind6_intake.json` HDF5 caches.
Frozen algorithms/hyperparameters from `master` (`z1_p`, `z1_x`) and `Z1-S`
(`decoder.sync_operator_selection`) are applied without modification across
the 6 untouched `temperature`-modality Palieri fish:
  - 6112020_f2_ok (T=7560, 2.0 Hz)
  - short_fish_0 .. short_fish_4 (T=4800, 2.0 Hz)

Never touches `short_trials/*/imaging/salt/` or ZAPBench `taxis`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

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

BLIND6_FISH: tuple[str, ...] = (
    "6112020_f2_ok",
    "short_fish_0",
    "short_fish_1",
    "short_fish_2",
    "short_fish_3",
    "short_fish_4",
)
CAUSAL_ARMS: tuple[str, ...] = ("raw_slow_drift", "causal_ewma")

BLIND6_SEED = 20261400
RANDOM_SEEDS: tuple[int, ...] = tuple(BLIND6_SEED + 100 + i for i in range(8))

DEFAULT_CACHE = Path("/Users/yanlu/Library/Caches/magi-zebrafish-crossfish/palieri-10281421-blind6")
DEFAULT_OUT = ROUND_DIR / "z3_blind6_confirmation_results.json"

XB_SPEC = next(r for r in zx.REGIMES if r.name == "X-B_2hz_70")
XA_SPEC = next(r for r in zx.REGIMES if r.name == "X-A_2hz_128")


def split_for_length(n_frames: int) -> dict[str, int]:
    """Return pre-registered 3:1:2 causal splits and causality cut for known Palieri lengths."""
    if n_frames == 7560:
        return {
            "n_frames": 7560,
            "train_end": 3780,
            "val_end": 5040,
            "eval_end": 7560,
            "n_windows": (7560 - 5040) // z1p.WINDOW,  # 16
            "causality_cut": 5140,
        }
    if n_frames == 4800:
        return {
            "n_frames": 4800,
            "train_end": 2400,
            "val_end": 3200,
            "eval_end": 4800,
            "n_windows": (4800 - 3200) // z1p.WINDOW,  # 10
            "causality_cut": 3300,
        }
    raise ValueError(f"Unsupported blind-6 frame count {n_frames}; expected 7560 or 4800.")


def exact_sign_test_p(wins: int, n: int) -> float:
    """Exact one-sided Binomial(n, 0.5) upper-tail probability P(X >= wins)."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if wins < 0 or wins > n:
        raise ValueError(f"wins={wins} out of range [0, {n}]")
    return float(sum(math.comb(n, k) for k in range(wins, n + 1)) / (2**n))


def load_blind6_fish(cache_root: Path, fish_key: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify SHA-256 against `blind6_intake.json` and load `(T, N_ROI)` float32 traces."""
    try:
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass
    import h5py

    intake_path = cache_root / "blind6_intake.json"
    intake = json.loads(intake_path.read_text(encoding="utf-8"))
    matches = [entry for entry in intake["fish"] if entry["fish_key"] == fish_key]
    if len(matches) != 1:
        raise KeyError(f"Fish {fish_key!r} not uniquely found in {intake_path}")
    entry = matches[0]
    if entry.get("trial_type") not in ("long_trials", "short_trials"):
        raise ValueError(f"Unexpected trial_type for {fish_key}: {entry.get('trial_type')}")
    if entry.get("modality") != "temperature":
        raise ValueError(f"Forbidden modality for blind-6: {entry.get('modality')}")

    traces_path = cache_root / fish_key / "traces.h5"
    expected_sha = entry["trace_fingerprint"]["sha256"]
    with traces_path.open("rb") as fh:
        actual_sha = hashlib.file_digest(fh, "sha256").hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"SHA256 mismatch for {traces_path}: {actual_sha} != {expected_sha}")

    audit = entry["hdf5_audit"]
    ds_path = audit["selected_dataset"]
    if ds_path != "/traces" or audit["orientation"] != "roi_by_time":
        raise ValueError(f"Unexpected HDF5 layout for {fish_key}: {ds_path}, {audit['orientation']}")

    with h5py.File(traces_path, "r") as handle:
        raw_t = np.asarray(handle[ds_path][()], dtype=np.float32).T
    return np.ascontiguousarray(raw_t), entry


def _switch_rate(plan: np.ndarray) -> float:
    return sum(sos._switched(plan[t - 1], plan[t]) for t in range(1, len(plan))) / float(
        plan.shape[1] * max(1, len(plan) - 1)
    )


def _score_panel_walk(
    reg: zx.RegimeSpec,
    design: z1p.RecoveryDesign,
    decay: np.ndarray,
    H: np.ndarray,
    inv_r: np.ndarray,
    obs_eval: np.ndarray,
    init_pairs: dict[int, tuple[np.ndarray, np.ndarray]],
    ro_unseen: np.ndarray,
    truth_unseen: np.ndarray,
    ro_task: np.ndarray,
    truth_task: np.ndarray,
    plans_by_seed: list[np.ndarray],
    *,
    per_gap_plan: bool = False,
    arrivals: np.ndarray | None = None,
    advance_on_ack: bool = False,
    gaps_to_run: tuple[int, ...] | None = None,
) -> dict[str, dict[str, Any]]:
    """Score both unseen (primary) and task (secondary) panels under `walk_with_arrivals`."""
    run_gaps = reg.gaps if gaps_to_run is None else gaps_to_run
    weak_unseen = np.argsort(np.sum(ro_unseen**2, axis=1), kind="stable")[:16]
    weak_task = np.argsort(np.sum(ro_task**2, axis=1), kind="stable")[:16]

    acc = {
        "unseen": {"early": [], "full": [], "weak": [], "paired": [], "fast": []},
        "task": {"early": [], "full": [], "weak": [], "paired": [], "fast": []},
    }
    switches: list[float] = []
    for plan in plans_by_seed:
        for g in run_gaps:
            g_idx = reg.gaps.index(g)
            p_g = plan[g_idx] if per_gap_plan else np.broadcast_to(plan, (reg.restore, plan.shape[-1]))
            init_m, init_c = init_pairs[g]
            path, _, sw = zx.walk_with_arrivals(
                design,
                decay,
                H,
                inv_r,
                obs_eval,
                init_m,
                init_c,
                p_g,
                arrivals=arrivals,
                advance_on_ack=advance_on_ack,
            )
            switches.append(sw)
            for pname, ro, tr, w_idx in (
                ("unseen", ro_unseen, truth_unseen, weak_unseen),
                ("task", ro_task, truth_task, weak_task),
            ):
                err_cells = (path[0] @ ro.T - tr) ** 2
                err = err_cells.mean(axis=-1)
                acc[pname]["early"].append(float(err[:, :reg.early].mean()))
                acc[pname]["full"].append(float(err.mean()))
                acc[pname]["weak"].append(float(err_cells[:, :reg.early, w_idx].mean()))
                paired = np.sqrt(np.mean(((path[0] - path[1]) @ ro.T) ** 2, axis=-1))
                acc[pname]["paired"].append(paired)
                for tr_p in paired:
                    onset = z1p.recover_onset(tr_p, threshold=z1p.RECOVERY_RMS, streak=reg.streak)
                    acc[pname]["fast"].append(onset is not None and onset < reg.early)

    sw_mean = float(np.mean(switches))
    out: dict[str, dict[str, Any]] = {}
    for pname in ("unseen", "task"):
        sync = p2.continuous_sync_metrics(np.concatenate(acc[pname]["paired"], axis=0), reg.dt_s, reg.early)
        out[pname] = {
            "early_rmse": float(np.sqrt(np.mean(acc[pname]["early"]))),
            "full_rmse": float(np.sqrt(np.mean(acc[pname]["full"]))),
            "weak16_early_rmse": float(np.sqrt(np.mean(acc[pname]["weak"]))),
            "fast_recovery_rate": float(np.mean(acc[pname]["fast"])),
            "switch_rate": sw_mean,
            "j_sync": float(sync["j_sync"]),
            "j_sync_early": float(sync["j_sync_early"]),
        }
    return out


def _score_gap88_decomp(
    reg: zx.RegimeSpec,
    decay: np.ndarray,
    Q: np.ndarray,
    H: np.ndarray,
    inv_r: np.ndarray,
    white: np.ndarray,
    W: np.ndarray,
    obs_eval: np.ndarray,
    init_m: np.ndarray,
    init_c: np.ndarray,
    ro_unseen: np.ndarray,
    truth_unseen: np.ndarray,
    ro_task: np.ndarray,
    truth_task: np.ndarray,
    plan_list: list[np.ndarray],
    *,
    dropout: bool,
) -> dict[str, dict[str, Any]]:
    """Evaluate `gap=88` strategies with exact M_T & DeltaK empirical decomposition."""
    profiles = zx.TWO_SEC_SLOTS if dropout else ((),)
    weak_unseen = np.argsort(np.sum(ro_unseen**2, axis=1), kind="stable")[:16]
    weak_task = np.argsort(np.sum(ro_task**2, axis=1), kind="stable")[:16]

    acc = {
        "unseen": {"early": [], "full": [], "weak": [], "paired": [], "fast": [], "nom_op": [], "nom_ex": [], "inj": []},
        "task": {"early": [], "full": [], "weak": [], "paired": [], "fast": [], "nom_op": [], "nom_ex": [], "inj": []},
    }
    for p in plan_list:
        for slots in profiles:
            arr = zx.build_arrivals(reg.restore, reg.burst_len, slots) if slots else None
            # Run exact recursion decomposition once using unseen_ro for path_gap/path_ref, then score task_ro on identical paths
            emp_u = sos.decompose_empirical_sync_step(
                decay,
                Q,
                H,
                inv_r,
                obs_eval,
                init_m,
                init_c,
                p,
                ro_unseen,
                arrivals=arr,
                verify_recursion=True,
            )
            emp_t = sos.decompose_empirical_sync_step(
                decay,
                Q,
                H,
                inv_r,
                obs_eval,
                init_m,
                init_c,
                p,
                ro_task,
                arrivals=arr,
                verify_recursion=False,
            )
            for pname, emp, ro, tr, w_idx in (
                ("unseen", emp_u, ro_unseen, truth_unseen, weak_unseen),
                ("task", emp_t, ro_task, truth_task, weak_task),
            ):
                err_cells = (emp["path_gap"] @ ro.T - tr) ** 2
                err = err_cells.mean(axis=-1)
                acc[pname]["early"].append(float(err[:, :reg.early].mean()))
                acc[pname]["full"].append(float(err.mean()))
                acc[pname]["weak"].append(float(err_cells[:, :reg.early, w_idx].mean()))
                paired = np.sqrt(np.mean(((emp["path_gap"] - emp["path_ref"]) @ ro.T) ** 2, axis=-1))
                acc[pname]["paired"].append(paired)
                for tr_p in paired:
                    onset = z1p.recover_onset(tr_p, threshold=z1p.RECOVERY_RMS, streak=reg.streak)
                    acc[pname]["fast"].append(onset is not None and onset < reg.early)
                acc[pname]["nom_op"].append(float(reg.dt_s * emp["nominal_sync_op_sq"].sum()))
                acc[pname]["inj"].append(float(reg.dt_s * emp["empirical_gain_inj_sq"].sum()))
                if arr is None:
                    acc[pname]["nom_ex"].append(float(reg.dt_s * emp["nominal_exact_sq"].sum()))

    sw_rate = float(np.mean([_switch_rate(p) for p in plan_list]))
    out: dict[str, dict[str, Any]] = {}
    nom = sos.rollout_filter_operators(decay, Q, white, W, init_c[0], init_c[1], plan_list[0]) if not dropout else None
    for pname in ("unseen", "task"):
        sync = p2.continuous_sync_metrics(np.concatenate(acc[pname]["paired"], axis=0), reg.dt_s, reg.early)
        row = {
            "early_rmse": float(np.sqrt(np.mean(acc[pname]["early"]))),
            "full_rmse": float(np.sqrt(np.mean(acc[pname]["full"]))),
            "weak16_early_rmse": float(np.sqrt(np.mean(acc[pname]["weak"]))),
            "fast_recovery_rate": float(np.mean(acc[pname]["fast"])),
            "j_sync": float(sync["j_sync"]),
            "j_sync_early": float(sync["j_sync_early"]),
            "nominal_j_sync_op": float(np.mean(acc[pname]["nom_op"])),
            "empirical_j_gain_inj": float(np.mean(acc[pname]["inj"])),
            "switch_rate": sw_rate,
        }
        if acc[pname]["nom_ex"]:
            nom_ex = float(np.mean(acc[pname]["nom_ex"]))
            row["nominal_j_sync_exact"] = nom_ex
            row["mismatch_excess_j"] = float(sync["j_sync"] - nom_ex)
        if nom is not None:
            row["model_j_est"] = float(nom["J_est"])
            row["model_j_sync_op"] = float(nom["J_sync_op"])
            row["model_j_worst"] = float(nom["J_worst"])
        out[pname] = row
    return out


def _evaluate_regime_for_arm(
    reg: zx.RegimeSpec,
    proc_d: np.ndarray,
    proc_u: np.ndarray,
    fit: dict[str, Any],
    eligible_local: np.ndarray,
    task_probe_local: np.ndarray,
    splits: dict[str, int],
    *,
    include_dropout_and_z1s: bool,
) -> dict[str, Any]:
    """Run frozen master & (for X-B) Z1-S policies for one fish/arm/regime."""
    train_end, val_end, eval_end = splits["train_end"], splits["val_end"], splits["eval_end"]
    center, scale, V, noise, z_train, model = (
        fit["center"], fit["scale"], fit["V"], fit["noise"], fit["z_train"], fit["model"]
    )
    eval_std = (proc_d[val_end:eval_end] - center) / scale
    u_train = proc_u[:train_end]
    u_center = u_train.mean(axis=0)
    u_scale = np.maximum(u_train.std(axis=0), 1e-6)
    unseen_ro = np.linalg.lstsq(z_train, (u_train - u_center) / u_scale, rcond=None)[0].T
    u_eval_std = (proc_u[val_end:eval_end] - u_center) / u_scale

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
    prior_by_gap: dict[int, np.ndarray] = {}
    for step, P in enumerate(
        z1p.posterior_path(scale_mat, model.innovation, model.stationary, info_full, max(before)),
        start=1,
    ):
        if step in before:
            g = before[step]
            dg = decay**g
            og = dg[:, None] * dg
            prior_by_gap[g] = 0.5 * ((og * P + model.stationary * (1.0 - og)) + (og * P + model.stationary * (1.0 - og)).T)
    priors = np.stack([prior_by_gap[g] for g in reg.gaps])

    # Frozen master policies (Riccati fixed & scheduled)
    obj = z1p.OUTraceObjective(decay, model.innovation, priors, W, reg.early)
    ric_cells = np.sort(z1p.select_nested(obj, white, reg.budget, z1p.SHORTLIST)[0])
    design = z1p.RecoveryDesign(decay, model.innovation, white, W)
    fixed_plan = np.broadcast_to(ric_cells, (reg.restore, reg.budget))
    online_plans = np.stack([design.rollout(P, reg.restore, reg.budget) for P in priors])
    menu_master = np.concatenate((fixed_plan[None], online_plans))
    weights_sched = np.r_[
        np.full(reg.early, 0.5 / reg.early),
        np.full(reg.restore - reg.early, 0.5 / (reg.restore - reg.early)),
    ]
    sched_plans = np.stack(
        [z1p.optimize(design, P[None], plan, menu_master, weights_sched) for P, plan in zip(priors, online_plans, strict=True)]
    )

    # Dedicated blind-6 random baselines (fixed random, rotating random, 2x reference random)
    rand_fixed, rand_rot, rand_ref = [], [], []
    for s in RANDOM_SEEDS:
        perm = np.random.default_rng(s).permutation(z1p.ELIGIBLE_CELLS)
        rand_fixed.append(np.broadcast_to(np.sort(perm[:reg.budget]), (reg.restore, reg.budget)))
        rand_ref.append(np.broadcast_to(np.sort(perm[:reg.ref_budget]), (reg.restore, reg.ref_budget)))
        rot_perm = np.random.default_rng(s + 1000).permutation(z1p.ELIGIBLE_CELLS)
        if reg.restore * reg.budget <= len(rot_perm):
            rot = np.sort(rot_perm[: reg.restore * reg.budget].reshape(reg.restore, reg.budget), axis=1)
        else:
            rot_rng = np.random.default_rng(s + 1999)
            rot = np.stack(
                [np.sort(rot_rng.choice(z1p.ELIGIBLE_CELLS, size=reg.budget, replace=False)) for _ in range(reg.restore)]
            )
        rand_rot.append(rot)

    # Eval window priors & observations
    proj = z1p._projection(V, noise, eligible_local)
    unit_noise = np.ones(z1p.RANK)
    all_active = np.ones(z1p.RANK, dtype=bool)
    n_win = len(eval_std) // reg.window
    assert n_win == splits["n_windows"], f"Window count mismatch: {n_win} vs {splits['n_windows']}"
    obs_eval = np.empty((n_win, reg.restore, z1p.ELIGIBLE_CELLS), dtype=np.float64)
    truth_unseen = np.empty((n_win, reg.restore, z1p.UNSEEN_PROBES), dtype=np.float64)
    truth_task = np.empty((n_win, reg.restore, z1p.TASK_PROBES), dtype=np.float64)
    ng_means = np.empty((n_win, z1p.RANK), dtype=np.float64)
    ng_cov = None
    gap_means = {g: np.empty((n_win, z1p.RANK), dtype=np.float64) for g in reg.gaps}
    gap_covs: dict[int, np.ndarray] = {}

    for w_idx in range(n_win):
        lo = w_idx * reg.window
        win_std = eval_std[lo:lo + reg.window]
        compact, _, _ = proj.reduce(win_std[:reg.restore_start])
        m, C = np.zeros(z1p.RANK), model.stationary.copy()
        wanted = {reg.restore_start, *(reg.restore_start - g for g in reg.gaps)}
        prefix = {}
        for t in range(reg.restore_start):
            m, C, _, _ = update_latent_blocks(
                decay * m,
                scale_mat * C + model.innovation,
                [(proj.loading, compact[t], unit_noise, all_active)],
            )
            if t + 1 in wanted:
                prefix[t + 1] = (m.copy(), C.copy())
        ng_means[w_idx], cov_ng = prefix[reg.restore_start]
        if ng_cov is None:
            ng_cov = 0.5 * (cov_ng + cov_ng.T)
        for g in reg.gaps:
            m0, C0 = prefix[reg.restore_start - g]
            dg = decay**g
            og = dg[:, None] * dg
            gap_means[g][w_idx] = dg * m0
            if g not in gap_covs:
                P_g = 0.5 * ((og * C0 + model.stationary * (1.0 - og)) + (og * C0 + model.stationary * (1.0 - og)).T)
                diff_eig, diff_vec = np.linalg.eigh(0.5 * ((P_g - ng_cov) + (P_g - ng_cov).T))
                if diff_eig.min() < 0.0:
                    P_g = ng_cov + (diff_vec * np.maximum(diff_eig, 0.0)) @ diff_vec.T
                gap_covs[g] = P_g
        obs_eval[w_idx] = eval_std[lo + reg.restore_start:lo + reg.window, eligible_local]
        truth_task[w_idx] = eval_std[lo + reg.restore_start:lo + reg.window, task_probe_local]
        truth_unseen[w_idx] = u_eval_std[lo + reg.restore_start:lo + reg.window]

    init_pairs = {g: (np.stack((gap_means[g], ng_means)), np.stack((gap_covs[g], ng_cov))) for g in reg.gaps}

    # Built-in runtime isolation audit on longest gap (NaN drop isolation + nominal ACK equivalence)
    g_max = reg.max_gap
    test_arr = zx.build_arrivals(reg.restore, reg.burst_len, zx.TWO_SEC_SLOTS[0])
    obs_nan = obs_eval.copy()
    obs_nan[:, ~test_arr, :] = np.nan
    p_clean, u_clean, _ = zx.walk_with_arrivals(
        design, decay, H, inv_r, obs_eval, *init_pairs[g_max], sched_plans[-1], arrivals=test_arr, advance_on_ack=True
    )
    p_nan, u_nan, _ = zx.walk_with_arrivals(
        design, decay, H, inv_r, obs_nan, *init_pairs[g_max], sched_plans[-1], arrivals=test_arr, advance_on_ack=True
    )
    np.testing.assert_array_equal(p_clean[0], p_nan[0])
    np.testing.assert_array_equal(u_clean, u_nan)
    p_nom, u_nom, _ = zx.walk_with_arrivals(
        design, decay, H, inv_r, obs_eval, *init_pairs[g_max], sched_plans[-1], arrivals=None, advance_on_ack=False
    )
    p_ack, u_ack, _ = zx.walk_with_arrivals(
        design, decay, H, inv_r, obs_eval, *init_pairs[g_max], sched_plans[-1], arrivals=None, advance_on_ack=True
    )
    np.testing.assert_array_equal(p_nom, p_ack)
    np.testing.assert_array_equal(u_nom, u_ack)

    strat_inputs = {
        "fixed_random": (rand_fixed, False, False),
        "rotating_random": (rand_rot, False, False),
        "fixed_riccati": ([fixed_plan], False, False),
        "scheduled_riccati": ([sched_plans], True, False),
        "scheduled_ack_cursor": ([sched_plans], True, True),
        "fixed_random_ref": (rand_ref, False, False),
    }

    nominal_all = {
        s: _score_panel_walk(
            reg,
            design,
            decay,
            H,
            inv_r,
            obs_eval,
            init_pairs,
            unseen_ro,
            truth_unseen,
            task_ro,
            truth_task,
            pl,
            per_gap_plan=pgp,
            advance_on_ack=ack,
        )
        for s, (pl, pgp, ack) in strat_inputs.items()
    }
    nominal_longest = {
        s: _score_panel_walk(
            reg,
            design,
            decay,
            H,
            inv_r,
            obs_eval,
            init_pairs,
            unseen_ro,
            truth_unseen,
            task_ro,
            truth_task,
            pl,
            per_gap_plan=pgp,
            advance_on_ack=ack,
            gaps_to_run=(g_max,),
        )
        for s, (pl, pgp, ack) in strat_inputs.items()
    }

    result: dict[str, Any] = {
        "n_windows": n_win,
        "nominal_all_gaps": nominal_all,
        "nominal_gap88_walk": nominal_longest,
    }

    if include_dropout_and_z1s:
        # Master strategies under 2.0 s burst dropout stress (21 combinations at gap=88)
        dropout_master = {}
        for s, (pl, pgp, ack) in strat_inputs.items():
            early_u, full_u, weak_u, paired_u, fast_u = [], [], [], [], []
            early_t, full_t, weak_t, paired_t, fast_t = [], [], [], [], []
            switches = []
            weak_u_idx = np.argsort(np.sum(unseen_ro**2, axis=1), kind="stable")[:16]
            weak_t_idx = np.argsort(np.sum(task_ro**2, axis=1), kind="stable")[:16]
            for plan in pl:
                p_g = plan[-1] if pgp else np.broadcast_to(plan, (reg.restore, plan.shape[-1]))
                for slots in zx.TWO_SEC_SLOTS:
                    arr = zx.build_arrivals(reg.restore, reg.burst_len, slots)
                    path, _, sw = zx.walk_with_arrivals(
                        design, decay, H, inv_r, obs_eval, *init_pairs[g_max], p_g, arrivals=arr, advance_on_ack=ack
                    )
                    switches.append(sw)
                    for ro, tr, w_i, e_l, f_l, wk_l, pr_l, fs_l in (
                        (unseen_ro, truth_unseen, weak_u_idx, early_u, full_u, weak_u, paired_u, fast_u),
                        (task_ro, truth_task, weak_t_idx, early_t, full_t, weak_t, paired_t, fast_t),
                    ):
                        err_c = (path[0] @ ro.T - tr) ** 2
                        err = err_c.mean(axis=-1)
                        e_l.append(float(err[:, :reg.early].mean()))
                        f_l.append(float(err.mean()))
                        wk_l.append(float(err_c[:, :reg.early, w_i].mean()))
                        pr = np.sqrt(np.mean(((path[0] - path[1]) @ ro.T) ** 2, axis=-1))
                        pr_l.append(pr)
                        for tr_p in pr:
                            onset = z1p.recover_onset(tr_p, threshold=z1p.RECOVERY_RMS, streak=reg.streak)
                            fs_l.append(onset is not None and onset < reg.early)
            sw_mean = float(np.mean(switches))
            su = p2.continuous_sync_metrics(np.concatenate(paired_u, axis=0), reg.dt_s, reg.early)
            st = p2.continuous_sync_metrics(np.concatenate(paired_t, axis=0), reg.dt_s, reg.early)
            dropout_master[s] = {
                "unseen": {
                    "early_rmse": float(np.sqrt(np.mean(early_u))),
                    "full_rmse": float(np.sqrt(np.mean(full_u))),
                    "weak16_early_rmse": float(np.sqrt(np.mean(weak_u))),
                    "fast_recovery_rate": float(np.mean(fast_u)),
                    "switch_rate": sw_mean,
                    "j_sync": float(su["j_sync"]),
                    "j_sync_early": float(su["j_sync_early"]),
                },
                "task": {
                    "early_rmse": float(np.sqrt(np.mean(early_t))),
                    "full_rmse": float(np.sqrt(np.mean(full_t))),
                    "weak16_early_rmse": float(np.sqrt(np.mean(weak_t))),
                    "fast_recovery_rate": float(np.mean(fast_t)),
                    "switch_rate": sw_mean,
                    "j_sync": float(st["j_sync"]),
                    "j_sync_early": float(st["j_sync_early"]),
                },
            }
        result["dropout_2s_stress_gap88_master"] = dropout_master

        # Z1-S candidates at gap=88 (nominal & 2.0 s dropout stress) with exact DeltaK decomposition
        init_m88, init_c88 = init_pairs[g_max]
        p0_gap88, p0_ref88 = init_c88[0], init_c88[1]
        z1s_plans: dict[str, np.ndarray] = {}
        fixed_est_c = sos.select_static_mask(decay, model.innovation, white, W, p0_gap88, p0_ref88, reg.early, reg.budget, mode="est", shortlist=8)
        fixed_op_c = sos.select_static_mask(decay, model.innovation, white, W, p0_gap88, p0_ref88, reg.early, reg.budget, mode="sync_op", shortlist=8)
        z1s_fixed_est = np.broadcast_to(fixed_est_c, (reg.restore, reg.budget))
        z1s_fixed_op = np.broadcast_to(fixed_op_c, (reg.restore, reg.budget))
        z1s_sched_est = sos.rollout_policy_schedule(decay, model.innovation, white, W, p0_gap88, p0_ref88, reg.restore, reg.budget, mode="est")
        z1s_sched_op = sos.rollout_policy_schedule(decay, model.innovation, white, W, p0_gap88, p0_ref88, reg.restore, reg.budget, mode="sync_op")
        z1s_sched_worst = sos.rollout_policy_schedule(decay, model.innovation, white, W, p0_gap88, p0_ref88, reg.restore, reg.budget, mode="sync_worst")
        z1s_plans["scheduled_riccati"] = sched_plans[-1]
        z1s_plans["fixed_riccati"] = fixed_plan
        z1s_plans["sched_est_sos"] = z1s_sched_est
        z1s_plans["sched_sync_op"] = z1s_sched_op
        z1s_plans["sched_joint_a0.50"] = sos.rollout_policy_schedule(
            decay, model.innovation, white, W, p0_gap88, p0_ref88, reg.restore, reg.budget, mode="joint", alpha=0.50
        )
        menu_z1s = np.stack([z1s_fixed_est, z1s_fixed_op, z1s_sched_est, z1s_sched_op, z1s_sched_worst])
        z1s_plans["pareto_a0.50_sw0.05"] = sos.optimize_pareto_schedule(
            decay,
            model.innovation,
            white,
            W,
            p0_gap88,
            p0_ref88,
            z1s_sched_op,
            menu_z1s,
            weights_sched,
            alpha=0.50,
            switch_weight=0.05,
            max_sweeps=3,
        )

        z1s_nom = {
            name: _score_gap88_decomp(
                reg, decay, model.innovation, H, inv_r, white, W, obs_eval, init_m88, init_c88,
                unseen_ro, truth_unseen, task_ro, truth_task, [plan], dropout=False
            )
            for name, plan in z1s_plans.items()
        }
        z1s_nom["fixed_random"] = _score_gap88_decomp(
            reg, decay, model.innovation, H, inv_r, white, W, obs_eval, init_m88, init_c88,
            unseen_ro, truth_unseen, task_ro, truth_task, rand_fixed, dropout=False
        )
        z1s_nom["fixed_random_ref"] = _score_gap88_decomp(
            reg, decay, model.innovation, H, inv_r, white, W, obs_eval, init_m88, init_c88,
            unseen_ro, truth_unseen, task_ro, truth_task, rand_ref, dropout=False
        )

        drop_keys = ("scheduled_riccati", "sched_joint_a0.50", "pareto_a0.50_sw0.05", "sched_sync_op", "fixed_riccati")
        z1s_drop = {
            name: _score_gap88_decomp(
                reg, decay, model.innovation, H, inv_r, white, W, obs_eval, init_m88, init_c88,
                unseen_ro, truth_unseen, task_ro, truth_task, [z1s_plans[name]], dropout=True
            )
            for name in drop_keys
        }
        z1s_drop["fixed_random"] = _score_gap88_decomp(
            reg, decay, model.innovation, H, inv_r, white, W, obs_eval, init_m88, init_c88,
            unseen_ro, truth_unseen, task_ro, truth_task, rand_fixed, dropout=True
        )
        result["z1s_nominal_gap88"] = z1s_nom
        result["z1s_dropout_2s_gap88"] = z1s_drop

    return result


def run_blind6_fish(cache_root: Path, fish_key: str, fish_idx: int) -> dict[str, Any]:
    """Run the complete frozen blind-6 confirmation pipeline on one fish."""
    t0 = time.perf_counter()
    raw_all, intake_entry = load_blind6_fish(cache_root, fish_key)
    splits = split_for_length(raw_all.shape[0])
    train_end = splits["train_end"]

    valid_cols = z1p.filter_train_rois(raw_all, train_end)
    if len(valid_cols) < z1p.DESIGN_CELLS + z1p.UNSEEN_PROBES:
        raise ValueError(f"Insufficient valid train ROIs for {fish_key}: {len(valid_cols)}")

    rng = np.random.default_rng(BLIND6_SEED + fish_idx)
    perm = rng.permutation(valid_cols)
    design_cols = np.sort(perm[:z1p.DESIGN_CELLS])
    unseen_cols = np.sort(perm[z1p.DESIGN_CELLS:z1p.DESIGN_CELLS + z1p.UNSEEN_PROBES])
    task_probe_local = np.zeros(z1p.DESIGN_CELLS, dtype=bool)
    task_probe_local[rng.permutation(z1p.DESIGN_CELLS)[:z1p.TASK_PROBES]] = True
    eligible_local = ~task_probe_local

    selected_cols = np.concatenate((design_cols, unseen_cols))
    raw_sel = np.ascontiguousarray(raw_all[:, selected_cols], dtype=np.float32)
    del raw_all
    gc.collect()

    # Gate: zero NaNs/Infs anywhere in the full selected 4,608-cell matrix
    if not bool(np.all(np.isfinite(raw_sel))):
        raise ValueError(f"Non-finite values survived ROI filtering in {fish_key}")

    # Prefix-invariance causality audit under massive future perturbation
    causality_sub = z1p.verify_causality(raw_sel[:, :64], train_end, cut=splits["causality_cut"], dt_s=z1p.DT_S)
    for arm in CAUSAL_ARMS:
        if not causality_sub[arm]["strictly_causal"]:
            raise RuntimeError(f"Causal arm {arm} leaked future information on {fish_key}: {causality_sub[arm]}")
    if causality_sub["published_centered"]["strictly_causal"]:
        raise RuntimeError(f"Published centered arm unexpectedly showed 0 leakage on {fish_key}")

    arms_out: dict[str, Any] = {}
    for arm in CAUSAL_ARMS:
        t_arm = time.perf_counter()
        proc = z1p.preprocess_arm(raw_sel, arm, train_end, dt_s=z1p.DT_S)
        proc_d, proc_u = proc[:, :z1p.DESIGN_CELLS], proc[:, z1p.DESIGN_CELLS:]
        fit = z1p.fit_arm_chart_and_ou(proc_d, arm, train_end, dt_s=z1p.DT_S, seed=BLIND6_SEED + fish_idx)

        taus = np.sort(np.asarray(fit["model"].fitted_decay_s[0], dtype=np.float64))
        xb_res = _evaluate_regime_for_arm(
            XB_SPEC, proc_d, proc_u, fit, eligible_local, task_probe_local, splits, include_dropout_and_z1s=True
        )
        xa_res = _evaluate_regime_for_arm(
            XA_SPEC, proc_d, proc_u, fit, eligible_local, task_probe_local, splits, include_dropout_and_z1s=False
        )
        arms_out[arm] = {
            "elapsed_s": round(time.perf_counter() - t_arm, 2),
            "ou_tau_summary_s": {
                "min": float(taus[0]),
                "p10": float(np.percentile(taus, 10)),
                "median": float(np.median(taus)),
                "p90": float(np.percentile(taus, 90)),
                "max": float(taus[-1]),
                "slow_subspace_taus_s": [float(v) for v in np.asarray(fit["model"].fitted_decay_s[0][:z1p.SLOW_RANK])]
                if arm == "raw_slow_drift"
                else None,
            },
            "XB_2hz_70": xb_res,
            "XA_2hz_128": xa_res,
        }
        print(
            f"[Z3 blind6 {fish_key}] {arm}: X-B sched_70 early={xb_res['nominal_all_gaps']['scheduled_riccati']['unseen']['early_rmse']:.4f} "
            f"vs rand70={xb_res['nominal_all_gaps']['fixed_random']['unseen']['early_rmse']:.4f} "
            f"| Z1-S joint_a0.50 J={xb_res['z1s_nominal_gap88']['sched_joint_a0.50']['unseen']['j_sync']:.4f} "
            f"({arms_out[arm]['elapsed_s']}s)",
            flush=True,
        )

    return {
        "fish_key": fish_key,
        "trial_type": intake_entry["trial_type"],
        "fish_id": intake_entry["metadata"]["fish_id"],
        "acquisition_date": intake_entry["metadata"]["acquisition_date"],
        "session_id": intake_entry["metadata"]["session_id"],
        "splits": splits,
        "n_valid_train_rois": int(len(valid_cols)),
        "causality_audit": {k: causality_sub[k] for k in ("published_centered", *CAUSAL_ARMS)},
        "arms": arms_out,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    keys = rows[0].keys()
    for k in keys:
        if k in ("early_rmse", "full_rmse", "weak16_early_rmse"):
            out[k] = float(np.sqrt(np.mean([r[k] ** 2 for r in rows])))
        else:
            out[k] = float(np.mean([r[k] for r in rows]))
    return out


def _aggregate_cohort(fish_reports: dict[str, dict[str, Any]], fish_subset: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_fish": len(fish_subset), "fish_keys": list(fish_subset), "arms": {}}
    f0 = fish_subset[0]
    for arm in CAUSAL_ARMS:
        arm_agg: dict[str, Any] = {}
        for reg_key, blocks in (
            ("XB_2hz_70", ("nominal_all_gaps", "nominal_gap88_walk", "dropout_2s_stress_gap88_master", "z1s_nominal_gap88", "z1s_dropout_2s_gap88")),
            ("XA_2hz_128", ("nominal_all_gaps", "nominal_gap88_walk")),
        ):
            reg_agg: dict[str, Any] = {}
            for blk in blocks:
                blk_agg: dict[str, Any] = {}
                for strat in fish_reports[f0]["arms"][arm][reg_key][blk]:
                    blk_agg[strat] = {
                        panel: _aggregate_metrics(
                            [fish_reports[fk]["arms"][arm][reg_key][blk][strat][panel] for fk in fish_subset]
                        )
                        for panel in ("unseen", "task")
                    }
                reg_agg[blk] = blk_agg
            arm_agg[reg_key] = reg_agg
        out["arms"][arm] = arm_agg
    return out


def evaluate_hypotheses(fish_reports: dict[str, dict[str, Any]], cohort_agg: dict[str, Any]) -> dict[str, Any]:
    """Evaluate pre-registered hypotheses H1–H5 deterministically with exact binomial sign-test p-values."""
    n = len(BLIND6_FISH)
    out: dict[str, Any] = {}

    def _wins(arm: str, reg: str, blk: str, strat_a: str, strat_b: str, metric: str, *, lower_is_better: bool = True) -> dict[str, Any]:
        w = 0
        per_fish = {}
        for fk in BLIND6_FISH:
            va = fish_reports[fk]["arms"][arm][reg][blk][strat_a]["unseen"][metric]
            vb = fish_reports[fk]["arms"][arm][reg][blk][strat_b]["unseen"][metric]
            won = (va < vb) if lower_is_better else (va > vb)
            w += int(won)
            per_fish[fk] = {"a": va, "b": vb, "won": won}
        return {"wins": w, "n": n, "sign_test_p": exact_sign_test_p(w, n), "per_fish": per_fish}

    for arm in CAUSAL_ARMS:
        agg_xb = cohort_agg["arms"][arm]["XB_2hz_70"]
        agg_xa = cohort_agg["arms"][arm]["XA_2hz_128"]

        # H1: scheduled_riccati vs fixed_random (6/6 + >=5% early_rmse reduction) & rotating_random (>=5/6)
        h1_fix_e = _wins(arm, "XB_2hz_70", "nominal_all_gaps", "scheduled_riccati", "fixed_random", "early_rmse")
        h1_fix_j = _wins(arm, "XB_2hz_70", "nominal_all_gaps", "scheduled_riccati", "fixed_random", "j_sync")
        h1_rot_e = _wins(arm, "XB_2hz_70", "nominal_all_gaps", "scheduled_riccati", "rotating_random", "early_rmse")
        h1_rot_j = _wins(arm, "XB_2hz_70", "nominal_all_gaps", "scheduled_riccati", "rotating_random", "j_sync")
        red_pct = 100.0 * (
            1.0
            - agg_xb["nominal_all_gaps"]["scheduled_riccati"]["unseen"]["early_rmse"]
            / agg_xb["nominal_all_gaps"]["fixed_random"]["unseen"]["early_rmse"]
        )
        h1_pass = (
            h1_fix_e["wins"] == 6
            and h1_fix_j["wins"] == 6
            and red_pct >= 5.0
            and h1_rot_e["wins"] >= 5
            and h1_rot_j["wins"] >= 5
        )

        # H2: 2x bandwidth equivalence (scheduled_riccati k < fixed_random_ref 2k on >=5/6 fish in both XB & XA)
        h2_xb = _wins(arm, "XB_2hz_70", "nominal_all_gaps", "scheduled_riccati", "fixed_random_ref", "early_rmse")
        h2_xa = _wins(arm, "XA_2hz_128", "nominal_all_gaps", "scheduled_riccati", "fixed_random_ref", "early_rmse")
        h2_pass = h2_xb["wins"] >= 5 and h2_xa["wins"] >= 5

        # H3: 2.0s burst drop stress in XB (ACK beats fixed_random 6/6, and beats non-ACK scheduled_riccati on J_sync & fast_recovery)
        h3_rand_e = _wins(arm, "XB_2hz_70", "dropout_2s_stress_gap88_master", "scheduled_ack_cursor", "fixed_random", "early_rmse")
        h3_rand_j = _wins(arm, "XB_2hz_70", "dropout_2s_stress_gap88_master", "scheduled_ack_cursor", "fixed_random", "j_sync")
        ack_j = agg_xb["dropout_2s_stress_gap88_master"]["scheduled_ack_cursor"]["unseen"]["j_sync"]
        nonack_j = agg_xb["dropout_2s_stress_gap88_master"]["scheduled_riccati"]["unseen"]["j_sync"]
        ack_fast = agg_xb["dropout_2s_stress_gap88_master"]["scheduled_ack_cursor"]["unseen"]["fast_recovery_rate"]
        nonack_fast = agg_xb["dropout_2s_stress_gap88_master"]["scheduled_riccati"]["unseen"]["fast_recovery_rate"]
        h3_pass = h3_rand_e["wins"] == 6 and h3_rand_j["wins"] == 6 and ack_j < nonack_j and ack_fast >= nonack_fast

        # H4: Z1-S generalization
        h4a_e = _wins(arm, "XB_2hz_70", "z1s_nominal_gap88", "sched_joint_a0.50", "scheduled_riccati", "early_rmse")
        h4a_j = _wins(arm, "XB_2hz_70", "z1s_nominal_gap88", "sched_joint_a0.50", "scheduled_riccati", "j_sync")
        h4a_pass = h4a_e["wins"] >= 5 and h4a_j["wins"] >= 5

        sw_pareto = agg_xb["z1s_dropout_2s_gap88"]["pareto_a0.50_sw0.05"]["unseen"]["switch_rate"]
        sw_sched = agg_xb["z1s_dropout_2s_gap88"]["scheduled_riccati"]["unseen"]["switch_rate"]
        sw_red_pct = 100.0 * (1.0 - sw_pareto / max(sw_sched, 1e-12))
        par_e = agg_xb["z1s_dropout_2s_gap88"]["pareto_a0.50_sw0.05"]["unseen"]["early_rmse"]
        sch_e = agg_xb["z1s_dropout_2s_gap88"]["scheduled_riccati"]["unseen"]["early_rmse"]
        par_f = agg_xb["z1s_dropout_2s_gap88"]["pareto_a0.50_sw0.05"]["unseen"]["fast_recovery_rate"]
        sch_f = agg_xb["z1s_dropout_2s_gap88"]["scheduled_riccati"]["unseen"]["fast_recovery_rate"]
        h4b_pass = sw_red_pct >= 40.0 and par_e <= sch_e and par_f >= sch_f - 0.01

        h4c_inj = _wins(
            arm, "XB_2hz_70", "z1s_dropout_2s_gap88", "sched_sync_op", "scheduled_riccati", "empirical_j_gain_inj", lower_is_better=False
        )
        h4c_pass = h4c_inj["wins"] >= 5

        # H5: Causality
        causal_ok = all(fish_reports[fk]["causality_audit"][arm]["strictly_causal"] for fk in BLIND6_FISH)
        out[arm] = {
            "H1_xb_vs_random": {
                "pass": h1_pass,
                "early_rmse_reduction_pct": red_pct,
                "vs_fixed_early_rmse": h1_fix_e,
                "vs_fixed_j_sync": h1_fix_j,
                "vs_rotating_early_rmse": h1_rot_e,
                "vs_rotating_j_sync": h1_rot_j,
            },
            "H2_2x_bandwidth": {
                "pass": h2_pass,
                "xb_70_vs_140": h2_xb,
                "xa_128_vs_256": h2_xa,
            },
            "H3_2s_dropout_ack": {
                "pass": h3_pass,
                "vs_fixed_early_rmse": h3_rand_e,
                "vs_fixed_j_sync": h3_rand_j,
                "ack_j_sync": ack_j,
                "nonack_j_sync": nonack_j,
                "ack_fast_recovery": ack_fast,
                "nonack_fast_recovery": nonack_fast,
            },
            "H4_z1s_generalization": {
                "H4a_joint_nominal": {"pass": h4a_pass, "early_rmse": h4a_e, "j_sync": h4a_j},
                "H4b_pareto_switch_drop": {
                    "pass": h4b_pass,
                    "switch_reduction_pct": sw_red_pct,
                    "pareto_early_rmse": par_e,
                    "sched_early_rmse": sch_e,
                    "pareto_fast_recovery": par_f,
                    "sched_fast_recovery": sch_f,
                },
                "H4c_sync_op_gain_inj": {"pass": h4c_pass, "gain_inj": h4c_inj},
            },
            "H5_strict_level2_causality": {"pass": causal_ok},
        }
    return out


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    t0 = time.perf_counter()
    ckpt_dir = args.out.parent / f".{args.out.stem}_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    fish_reports: dict[str, dict[str, Any]] = {}
    pending: list[tuple[str, int]] = []
    for idx, fkey in enumerate(BLIND6_FISH):
        ckpt = ckpt_dir / f"{fkey}.json"
        if ckpt.exists():
            fish_reports[fkey] = json.loads(ckpt.read_text(encoding="utf-8"))
            print(f"[Z3 blind6] loaded cached checkpoint for {fkey}", flush=True)
        else:
            pending.append((fkey, idx))

    if pending:
        workers = max(1, min(args.workers, len(pending)))
        if workers == 1:
            for fkey, idx in pending:
                res = run_blind6_fish(args.cache, fkey, idx)
                (ckpt_dir / f"{fkey}.json").write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                fish_reports[fkey] = res
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(run_blind6_fish, args.cache, fkey, idx): fkey for fkey, idx in pending}
                for fut in as_completed(futs):
                    fkey = futs[fut]
                    res = fut.result()
                    (ckpt_dir / f"{fkey}.json").write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                    fish_reports[fkey] = res

    ordered = {fk: fish_reports[fk] for fk in BLIND6_FISH}
    cohort_all = _aggregate_cohort(ordered, BLIND6_FISH)
    cohort_long = _aggregate_cohort(ordered, ("6112020_f2_ok",))
    cohort_short = _aggregate_cohort(ordered, BLIND6_FISH[1:])
    hypotheses = evaluate_hypotheses(ordered, cohort_all)

    report = {
        "schema": "magi_v2.z3_blind6_confirmation.v1",
        "branch": "exp/magi-v2-sync-objective",
        "preregistration": "docs/MAGI_V2_Z3_BLIND6_PREREGISTRATION.zh-CN.md",
        "scope": "6 untouched Zenodo Palieri temperature fish; ZAPBench taxis sealed; short_trials/salt untouched",
        "seed_stream": {"base": BLIND6_SEED, "random_seeds": list(RANDOM_SEEDS)},
        "total_eval_windows": sum(ordered[fk]["splits"]["n_windows"] for fk in BLIND6_FISH),
        "fish": ordered,
        "summary_cohort_6": cohort_all,
        "summary_long_trials_1": cohort_long,
        "summary_short_trials_5": cohort_short,
        "hypotheses": hypotheses,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    _assert_all_finite(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Z3 blind6] wrote {args.out} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
