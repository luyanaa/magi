"""Z1-P: Preprocessing Causality Audit on real raw lightsheet fluorescence (Palieri).

Evaluates whether non-causal centered quantile dF/F normalization (as in ZAPBench's
centered +-400-frame window) alters OU timescales, effective prediction rank, process
noise, Riccati channel selection, and blackout recovery compared with strictly causal
alternatives and raw fluorescence with an explicit slow-drift subspace.

Scope: temporal baseline causality on Suite2p-extracted raw ROIs (F_t^{raw-ROI});
ZAPBench taxis remain strictly sealed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if __package__:
    from . import zapbench_z1_data as data
    from .z1_calcium_models import DECAY_GRID_S, Model, _discrete, _fit_grid, _moments
    from .z1_calcium_occlusion import Projection
    from .z1_dimension_scan import _basis, _fit_dynamics, _mean_dict
    from .z1_recovery_riccati import OUTraceObjective, posterior_path, select_nested
    from .z1_recovery_schedule import RecoveryDesign, optimize
else:
    import zapbench_z1_data as data
    from z1_calcium_models import DECAY_GRID_S, Model, _discrete, _fit_grid, _moments
    from z1_calcium_occlusion import Projection
    from z1_dimension_scan import _basis, _fit_dynamics, _mean_dict
    from z1_recovery_riccati import OUTraceObjective, posterior_path, select_nested
    from z1_recovery_schedule import RecoveryDesign, optimize

SEED = 20261290
FISH = ("5112020_f0_ok", "5112020_f1_ok")
ARMS = ("published_centered", "train_fixed", "causal_quantile", "causal_ewma", "raw_slow_drift")

DT_S = 0.50
N_FRAMES = 7560
TRAIN_END = 3780
VAL_END = 5040
EVAL_END = 7560

DESIGN_CELLS = 4096
TASK_PROBES = 512
ELIGIBLE_CELLS = DESIGN_CELLS - TASK_PROBES
UNSEEN_PROBES = 512
BUDGET = 128
REFERENCE = 256
SHORTLIST = 8
RANDOM_SEEDS = tuple(SEED + 100 + i for i in range(8))

WARM = 30
GAPS = (6, 11, 22, 44, 88)
GAP = max(GAPS)
EARLY = 10
RESTORE = 37
RESTORE_START = WARM + GAP
WINDOW = RESTORE_START + RESTORE  # 155 frames
RECOVERY_RMS = 0.10
RECOVERY_STREAK = 5

RANK = 64
SLOW_RANK = 4
RANKS = (3, 8, 16, 24, 32, 64)
HORIZON_FRAMES = (9, 27, 55)
RISK_TOL = 0.03
MAX_ORIGINS = 8

QUANTILE = 0.08
QUANTILE_HALF_WIN = 731  # ~365.5 s matching ZAPBench 400 * 0.9141 s
QUANTILE_STRIDE = 8
EWMA_TAU_S = 180.0
BASELINE_FLOOR = 1e-3

MOMENT_LAGS_2HZ = (0, 1, 2, 4, 6, 10, 15, 22, 36)
SLOW_DECAY_GRID_S = np.unique(np.r_[DECAY_GRID_S, np.geomspace(64.0, 1024.0, 17)])


def _fast_quantile_axis0(arr: np.ndarray, q: float) -> np.ndarray:
    n = arr.shape[0]
    if n == 1:
        return arr[0].astype(np.float64, copy=True)
    pos = q * (n - 1)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    if lo == hi:
        return np.partition(arr, lo, axis=0)[lo].astype(np.float64, copy=False)
    part = np.partition(arr, (lo, hi), axis=0)
    frac = pos - lo
    return (1.0 - frac) * part[lo].astype(np.float64) + frac * part[hi].astype(np.float64)


def _centered_quantile_baseline(raw: np.ndarray, radius: int, stride: int, q: float) -> np.ndarray:
    t_len, n_cols = raw.shape
    if t_len == 0:
        return np.empty_like(raw, dtype=np.float64)
    knots = np.unique(np.r_[np.arange(0, t_len, stride, dtype=np.int64), t_len - 1])
    k_vals = np.empty((len(knots), n_cols), dtype=np.float64)
    span = 2 * radius + 1
    for i, t in enumerate(knots):
        if t_len <= span:
            lo, hi = 0, t_len
        else:
            lo = int(max(0, min(t - radius, t_len - span)))
            hi = int(lo + span)
        k_vals[i] = _fast_quantile_axis0(raw[lo:hi], q)
    if len(knots) == 1:
        return np.repeat(k_vals, t_len, axis=0)
    out = np.empty((t_len, n_cols), dtype=np.float64)
    t_idx = np.arange(t_len, dtype=np.float64)
    for idx in range(len(knots) - 1):
        a, b = int(knots[idx]), int(knots[idx + 1])
        w = ((t_idx[a:b] - a) / (b - a))[:, None]
        out[a:b] = (1.0 - w) * k_vals[idx] + w * k_vals[idx + 1]
    out[int(knots[-1])] = k_vals[-1]
    return out


def _causal_quantile_baseline(raw: np.ndarray, lookback: int, stride: int, q: float) -> np.ndarray:
    t_len, n_cols = raw.shape
    out = np.empty((t_len, n_cols), dtype=np.float64)
    knots = np.arange(0, t_len, stride, dtype=np.int64)
    for i, t in enumerate(knots):
        lo = int(max(0, t - lookback + 1))
        hi = int(t + 1)
        val = _fast_quantile_axis0(raw[lo:hi], q)
        end = int(knots[i + 1]) if i + 1 < len(knots) else t_len
        out[int(t):end] = val
    return out


def _ewma_weight(dt_s: float, tau_s: float) -> float:
    return 1.0 - float(np.exp(-dt_s / tau_s))


def _relative_fluorescence(raw: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    return (raw - baseline) / np.maximum(np.abs(baseline), BASELINE_FLOOR)


def _causal_ewma_baseline(arr: np.ndarray, dt_s: float, tau_s: float) -> np.ndarray:
    alpha = _ewma_weight(dt_s, tau_s)
    one_minus = 1.0 - alpha
    out = np.empty_like(arr, dtype=np.float64)
    state = arr[0].astype(np.float64, copy=True)
    out[0] = state
    for t in range(1, arr.shape[0]):
        state = alpha * arr[t] + one_minus * state
        out[t] = state
    return out


def preprocess_arm(raw_txc: np.ndarray, arm: str, train_end: int, dt_s: float = DT_S) -> np.ndarray:
    """Transform dense ROI histories for calibration or offline comparison, without mutating input."""
    if arm not in ARMS:
        raise ValueError(f"Unknown Z1-P arm: {arm}")
    raw = np.asarray(raw_txc, dtype=np.float64)
    if arm == "raw_slow_drift":
        return raw.copy()
    if arm == "published_centered":
        base = _centered_quantile_baseline(raw, QUANTILE_HALF_WIN, QUANTILE_STRIDE, QUANTILE)
    elif arm == "train_fixed":
        fixed = _fast_quantile_axis0(raw[:train_end], QUANTILE)
        base = np.broadcast_to(fixed, raw.shape)
    elif arm == "causal_quantile":
        base = _causal_quantile_baseline(raw, QUANTILE_HALF_WIN, QUANTILE_STRIDE, QUANTILE)
    elif arm == "causal_ewma":
        base = _causal_ewma_baseline(raw, dt_s, EWMA_TAU_S)
    else:
        raise AssertionError(arm)
    return _relative_fluorescence(raw, base)


def verify_causality(raw_subset: np.ndarray, train_end: int, cut: int, dt_s: float = DT_S) -> dict:
    """Verify prefix invariance when future frames raw[cut+1:] receive a massive spike."""
    base = np.asarray(raw_subset, dtype=np.float64).copy()
    pert = base.copy()
    pert[cut + 1:] += 1e5
    report = {}
    for arm in ARMS:
        a = preprocess_arm(base, arm, train_end, dt_s=dt_s)
        b = preprocess_arm(pert, arm, train_end, dt_s=dt_s)
        diff = np.max(np.abs(a[:cut + 1] - b[:cut + 1]), axis=1)
        max_before = float(diff.max())
        leaked = np.flatnonzero(diff > 1e-12)
        earliest = int(leaked[0]) if leaked.size else None
        report[arm] = {
            "strictly_causal": max_before == 0.0,
            "max_abs_diff_up_to_cut": max_before,
            "earliest_leaked_frame": earliest,
            "leaked_frames_before_cut": int(leaked.size),
            "lookahead_frames": int(cut - earliest + 1) if earliest is not None else 0,
        }
    return report


def filter_train_rois(raw_txc: np.ndarray, train_end: int) -> np.ndarray:
    """Filter non-finite, zero/constant, and exact-duplicate columns strictly on raw[:train_end]."""
    tr = np.asarray(raw_txc[:train_end])
    finite = np.all(np.isfinite(tr), axis=0)
    nonconst = np.std(tr, axis=0, dtype=np.float64) > 1e-6
    seen = set()
    keep = []
    for col in np.flatnonzero(finite & nonconst):
        digest = hashlib.blake2b(np.ascontiguousarray(tr[:, col]).tobytes(), digest_size=16).digest()
        if digest not in seen:
            seen.add(digest)
            keep.append(int(col))
    return np.asarray(keep, dtype=np.int64)


def _orthonorm_split(V_slow: np.ndarray, V_dyn: np.ndarray) -> np.ndarray:
    raw = np.hstack((V_slow, V_dyn))
    Q, R = np.linalg.qr(raw, mode="reduced")
    signs = np.where(np.diag(R) < 0.0, -1.0, 1.0)
    return Q * signs


def _fit_custom_ou(z_train: list[np.ndarray], projected_r: np.ndarray, dt_s: float,
                   arm: str, slow_rank: int = SLOW_RANK) -> Model:
    lags = np.asarray(MOMENT_LAGS_2HZ, dtype=np.int64)
    out = []
    for lag in lags:
        sum_prod = sum(np.einsum("td,td->d", z[:len(z) - lag], z[lag:]) for z in z_train)
        out.append(sum_prod / sum(len(z) - lag for z in z_train))
    moments = np.stack(out)
    moments[0] -= projected_r
    t = dt_s * lags
    if arm != "raw_slow_drift":
        a, _, amp, err = _fit_grid(moments, t, 1.0 / DECAY_GRID_S, None)
        return _discrete("direct_ou", a, None, amp, dt_s, None, err)
    a_slow, _, amp_slow, err_slow = _fit_grid(moments[:, :slow_rank], t, 1.0 / SLOW_DECAY_GRID_S, None)
    a_dyn, _, amp_dyn, err_dyn = _fit_grid(moments[:, slow_rank:], t, 1.0 / DECAY_GRID_S, None)
    a = np.concatenate((a_slow, a_dyn))
    amp = np.concatenate((amp_slow, amp_dyn))
    err = float(np.sqrt((slow_rank * err_slow ** 2 + (moments.shape[1] - slow_rank) * err_dyn ** 2) / moments.shape[1]))
    return _discrete("direct_ou_slow_drift", a, None, amp, dt_s, None, err)


def fit_arm_chart_and_ou(design_txc: np.ndarray, arm: str, train_end: int,
                         rank: int = RANK, slow_rank: int = SLOW_RANK,
                         dt_s: float = DT_S, seed: int = SEED) -> dict:
    """Fit train-only standardization, orthonormal basis V, diagonal noise r, and direct OU."""
    train = np.asarray(design_txc[:train_end], dtype=np.float64)
    center = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0), 1e-6)
    y_train = (train - center) / scale
    if arm == "raw_slow_drift":
        trend = _causal_ewma_baseline(y_train, dt_s, EWMA_TAU_S)
        V_slow = _basis(trend, slow_rank, np.random.default_rng(seed + 11))
        y_rem = y_train - (y_train @ V_slow) @ V_slow.T
        V_dyn = _basis(y_rem, rank - slow_rank, np.random.default_rng(seed + 13))
        V = _orthonorm_split(V_slow, V_dyn)
    else:
        V = _basis(y_train, rank, np.random.default_rng(seed + 17))
    z_train = y_train @ V
    resid = y_train - z_train @ V.T
    noise = np.maximum(np.einsum("tc,tc->c", resid, resid) / len(y_train), 1e-4)
    projected_r = (V ** 2).T @ noise
    model = _fit_custom_ou([z_train], projected_r, dt_s, arm=arm, slow_rank=slow_rank)
    return {
        "center": center,
        "scale": scale,
        "V": V,
        "noise": noise,
        "z_train": z_train,
        "model": model,
    }


def _scan_prediction_rank(z_train: np.ndarray, val_std: np.ndarray, eval_std: np.ndarray,
                          V: np.ndarray) -> dict:
    """Measure effective prediction rank d_predict* on validation using horizon leads matched to 2 Hz."""
    stop = len(val_std) - max(HORIZON_FRAMES) - 1
    val_idx = np.linspace(0, stop, min(MAX_ORIGINS, stop + 1), dtype=int)
    stop_ev = len(eval_std) - max(HORIZON_FRAMES) - 1
    eval_idx = np.linspace(0, stop_ev, min(MAX_ORIGINS, stop_ev + 1), dtype=int)
    curve = []
    for d in RANKS:
        A, _ = _fit_dynamics([z_train], d)
        Vd = V[:, :d]
        v_mse = []
        e_mse = []
        for h in HORIZON_FRAMES:
            Ah = np.linalg.matrix_power(A, h)
            pred_v = (val_std[val_idx] @ Vd) @ Ah @ Vd.T
            v_mse.append(float(np.mean((pred_v - val_std[val_idx + h]) ** 2)))
            pred_e = (eval_std[eval_idx] @ Vd) @ Ah @ Vd.T
            e_mse.append(float(np.mean((pred_e - eval_std[eval_idx + h]) ** 2)))
        curve.append({"d": int(d), "val_mse": float(np.mean(v_mse)), "eval_mse": float(np.mean(e_mse)),
                      "val_by_lead": v_mse, "eval_by_lead": e_mse})
    best_val = min(row["val_mse"] for row in curve)
    d_pred = next(row["d"] for row in curve if row["val_mse"] <= (1.0 + RISK_TOL) * best_val)
    selected_row = next(row for row in curve if row["d"] == d_pred)
    return {"d_predict": int(d_pred), "selected_eval_mse": selected_row["eval_mse"], "curve": curve}


def recover_onset(rms: np.ndarray, threshold: float = RECOVERY_RMS,
                  streak: int = RECOVERY_STREAK) -> int | None:
    """Return earliest frame index where rms <= threshold holds for `streak` consecutive frames."""
    ok = rms <= threshold
    if streak <= 1:
        hits = np.flatnonzero(ok)
        return int(hits[0]) if hits.size else None
    if len(ok) < streak:
        return None
    window_sum = np.convolve(ok.astype(np.int64), np.ones(streak, dtype=np.int64), mode="valid")
    hits = np.flatnonzero(window_sum == streak)
    return int(hits[0]) if hits.size else None


def _projection(V: np.ndarray, r: np.ndarray, mask: np.ndarray) -> Projection:
    cells = np.flatnonzero(mask)
    inv_sd = 1.0 / np.sqrt(r[cells])
    U, B = np.linalg.qr(inv_sd[:, None] * V[cells], mode="reduced")
    return Projection(cells, inv_sd, U, B)


def _walk_window(design: RecoveryDesign, decay: np.ndarray, loading: np.ndarray,
                 inverse_noise: np.ndarray, obs_window: np.ndarray,
                 init_means: np.ndarray, init_covs: np.ndarray, plan: np.ndarray) -> np.ndarray:
    """Run paired (gap, no_gap) Kalman filter rollout over RESTORE frames."""
    mean = init_means.copy()  # (2, n_events, d)
    P = init_covs.copy()      # (2, d, d)
    n_events, d = mean.shape[1], len(decay)
    path = np.empty((2, n_events, RESTORE, d), dtype=np.float64)
    for t in range(RESTORE):
        cells = plan[t]
        H = loading[cells]
        P = design.update(P, design.information(cells))
        K = P @ (H.T * inverse_noise[cells])  # (2, d, c)
        mean = mean * decay
        innov = obs_window[:, t, cells][None, :, :] - (mean @ H.T)  # (2, n, c)
        mean = mean + np.einsum("gdc,gnc->gnd", K, innov)
        path[:, :, t, :] = mean
    return path


def _score_plan(design: RecoveryDesign, decay: np.ndarray, H: np.ndarray, inv_r: np.ndarray,
                obs_eval: np.ndarray, init_pairs: dict[int, tuple[np.ndarray, np.ndarray]],
                readout: np.ndarray, truth: np.ndarray, plans_by_seed: list[np.ndarray],
                *, per_gap_plan: bool = False) -> dict:
    """Evaluate recovery MSE (EARLY/RESTORE) and 5-frame streak fast-recovery on Eval windows."""
    n_events = obs_eval.shape[0]
    early_mses = []
    full_mses = []
    gap88_onsets = []
    gap88_early = []
    gap88_full = []
    all_onsets = []
    for plan in plans_by_seed:
        for g_idx, g in enumerate(GAPS):
            p_g = plan[g_idx] if per_gap_plan else np.broadcast_to(plan, (RESTORE, plan.shape[-1]))
            init_means, init_covs = init_pairs[g]
            path = _walk_window(design, decay, H, inv_r, obs_eval, init_means, init_covs, p_g)
            err = np.mean((path[0] @ readout.T - truth) ** 2, axis=-1)
            e_m = float(err[:, :EARLY].mean())
            f_m = float(err.mean())
            early_mses.append(e_m)
            full_mses.append(f_m)
            paired = np.sqrt(np.mean(((path[0] - path[1]) @ readout.T) ** 2, axis=-1))
            onsets = [recover_onset(trace) for trace in paired]
            fast = [o is not None and o < EARLY for o in onsets]
            all_onsets.extend(fast)
            if g == GAP:
                gap88_onsets.extend(fast)
                gap88_early.append(e_m)
                gap88_full.append(f_m)
    return {
        "early_rmse": float(np.sqrt(np.mean(early_mses))),
        "full_rmse": float(np.sqrt(np.mean(full_mses))),
        "all_gap_fast_recovery_rate": float(np.mean(all_onsets)),
        "gap88_early_rmse": float(np.sqrt(np.mean(gap88_early))),
        "gap88_full_rmse": float(np.sqrt(np.mean(gap88_full))),
        "gap88_fast_recovery_count": f"{sum(gap88_onsets)}/{len(gap88_onsets)}",
        "gap88_fast_recovery_rate": float(np.mean(gap88_onsets)),
        "n_windows": int(n_events),
    }


def load_palieri_fish(cache_root: Path, fish: str) -> tuple[np.ndarray, dict]:
    """Verify intake.json SHA256 and load raw (T, N_ROI) fluorescence matrix lazily with h5py."""
    import hdf5plugin  # noqa: F401
    import h5py

    intake_path = cache_root / "intake.json"
    intake = json.loads(intake_path.read_text(encoding="utf-8"))
    meta_entry = intake["fish"][fish]
    expected_sha = meta_entry["release_members"]["traces.h5"]["sha256"]
    traces_path = cache_root / fish / "traces.h5"
    with traces_path.open("rb") as fh:
        actual_sha = hashlib.file_digest(fh, "sha256").hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"SHA256 mismatch for {traces_path}: {actual_sha} != {expected_sha}")
    with h5py.File(traces_path, "r") as handle:
        raw_t = np.asarray(handle["traces"][()], dtype=np.float32).T
    return np.ascontiguousarray(raw_t), meta_entry


def run_fish(cache_root: Path, fish: str, fish_idx: int) -> dict:
    t0 = time.perf_counter()
    raw_all, intake_entry = load_palieri_fish(cache_root, fish)
    if raw_all.shape[0] != N_FRAMES:
        raise ValueError(f"Expected {N_FRAMES} frames for {fish}, got {raw_all.shape}")
    valid_cols = filter_train_rois(raw_all, TRAIN_END)
    if len(valid_cols) < DESIGN_CELLS + UNSEEN_PROBES:
        raise ValueError(f"Insufficient valid ROIs for {fish}: {len(valid_cols)}")

    rng = np.random.default_rng(SEED + fish_idx)
    perm = rng.permutation(valid_cols)
    design_cols = np.sort(perm[:DESIGN_CELLS])
    unseen_cols = np.sort(perm[DESIGN_CELLS:DESIGN_CELLS + UNSEEN_PROBES])
    task_probe_local = np.zeros(DESIGN_CELLS, dtype=bool)
    task_probe_local[rng.permutation(DESIGN_CELLS)[:TASK_PROBES]] = True
    eligible_local = ~task_probe_local

    # Restrict raw array once to the selected 4,608 disjoint cells for preprocessing audit.
    selected_cols = np.concatenate((design_cols, unseen_cols))
    raw_selected = np.ascontiguousarray(raw_all[:, selected_cols], dtype=np.float32)
    del raw_all

    causality = verify_causality(raw_selected[:, :64], TRAIN_END, cut=4500, dt_s=DT_S)

    arm_outputs = {}
    riccati_sets = {}
    published_cells = None
    weights_sched = np.r_[np.full(EARLY, 0.5 / EARLY), np.full(RESTORE - EARLY, 0.5 / (RESTORE - EARLY))]

    for arm in ARMS:
        t_arm = time.perf_counter()
        proc = preprocess_arm(raw_selected, arm, TRAIN_END, dt_s=DT_S)
        proc_design = proc[:, :DESIGN_CELLS]
        proc_unseen = proc[:, DESIGN_CELLS:]

        fit = fit_arm_chart_and_ou(proc_design, arm, TRAIN_END, rank=RANK, slow_rank=SLOW_RANK, dt_s=DT_S, seed=SEED + fish_idx)
        center, scale, V, noise, z_train, model = (
            fit["center"], fit["scale"], fit["V"], fit["noise"], fit["z_train"], fit["model"]
        )
        val_std = (proc_design[TRAIN_END:VAL_END] - center) / scale
        eval_std = (proc_design[VAL_END:EVAL_END] - center) / scale
        dim_scan = _scan_prediction_rank(z_train, val_std, eval_std, V)

        # Unseen probe OLS readout fit STRICTLY on Train.
        unseen_train = proc_unseen[:TRAIN_END]
        u_center = unseen_train.mean(axis=0)
        u_scale = np.maximum(unseen_train.std(axis=0), 1e-6)
        u_train_std = (unseen_train - u_center) / u_scale
        unseen_readout = np.linalg.lstsq(z_train, u_train_std, rcond=None)[0].T
        u_eval_std = (proc_unseen[VAL_END:EVAL_END] - u_center) / u_scale

        # Direct OU parameter diagnostics
        taus = np.sort(np.asarray(model.fitted_decay_s[0], dtype=np.float64))
        q_diag = model.innovation.diagonal()
        p0_diag = model.stationary.diagonal()
        decay = model.transition.diagonal()

        # Sensor selection inputs (eligible design cells only)
        H = V[eligible_local]
        r = noise[eligible_local]
        inv_r = 1.0 / r
        white = H / np.sqrt(r[:, None])
        task_readout = V[task_probe_local]
        W = task_readout.T @ task_readout / len(task_readout)

        # Gap priors from full-eligible prefix
        a = decay
        scale_mat = a[:, None] * a
        info_full = white.T @ white
        before = {RESTORE_START - g: g for g in GAPS}
        prior_by_gap = {}
        for count, P in enumerate(posterior_path(scale_mat, model.innovation, model.stationary, info_full, max(before)), start=1):
            if count in before:
                g = before[count]
                d_g = decay ** g
                o_g = d_g[:, None] * d_g
                prior_by_gap[g] = o_g * P + model.stationary * (1.0 - o_g)
        priors = np.stack([prior_by_gap[g] for g in GAPS])

        # Fixed Riccati 128 on task probe W over EARLY frames
        obj = OUTraceObjective(decay, model.innovation, priors, W, EARLY)
        ric_order, _ = select_nested(obj, white, BUDGET, SHORTLIST)
        fixed_riccati_cells = np.sort(ric_order)
        if arm == "published_centered":
            published_cells = fixed_riccati_cells.copy()
        riccati_sets[arm] = set(fixed_riccati_cells.tolist())

        # Scheduled Riccati 128 (per-gap forward rollout + backward refine on online+fixed menu)
        design = RecoveryDesign(decay, model.innovation, white, W)
        fixed_plan = np.broadcast_to(fixed_riccati_cells, (RESTORE, BUDGET))
        online_plans = np.stack([design.rollout(P, RESTORE, BUDGET) for P in priors])
        menu = np.concatenate((fixed_plan[None], online_plans))
        sched_plans = np.stack([optimize(design, P[None], plan, menu, weights_sched)
                                for P, plan in zip(priors, online_plans, strict=True)])

        # Random baselines (shared RNG seeds across all arms!)
        rand128_plans = []
        rand256_plans = []
        for s in RANDOM_SEEDS:
            perm_r = np.random.default_rng(s).permutation(ELIGIBLE_CELLS)
            rand128_plans.append(np.sort(perm_r[:BUDGET])[None, :])
            rand256_plans.append(np.sort(perm_r[:REFERENCE])[None, :])

        # Prepare Eval windows (16 windows of 155 frames)
        eval_eligible = eval_std[:, eligible_local]
        proj_all = _projection(V, noise, eligible_local)
        d_full = RANK
        unit_noise = np.ones(d_full)
        all_active = np.ones(d_full, dtype=bool)
        from decoder.zebrafish_observation_filter import update_latent_blocks
        n_win = len(eval_std) // WINDOW
        obs_eval = np.empty((n_win, RESTORE, ELIGIBLE_CELLS), dtype=np.float64)
        truth_unseen = np.empty((n_win, RESTORE, UNSEEN_PROBES), dtype=np.float64)
        truth_task = np.empty((n_win, RESTORE, TASK_PROBES), dtype=np.float64)
        no_gap_means = np.empty((n_win, d_full), dtype=np.float64)
        no_gap_covs = None
        gap_means = {g: np.empty((n_win, d_full), dtype=np.float64) for g in GAPS}
        gap_covs = {}

        for w_idx in range(n_win):
            lo = w_idx * WINDOW
            win_std = eval_std[lo:lo + WINDOW]
            compact, _, _ = proj_all.reduce(win_std[:RESTORE_START])
            m = np.zeros(d_full, dtype=np.float64)
            C = model.stationary.copy()
            wanted = {RESTORE_START, *(RESTORE_START - g for g in GAPS)}
            prefix = {}
            for t in range(RESTORE_START):
                m_p = decay * m
                C_p = scale_mat * C + model.innovation
                obs_t = (proj_all.loading, compact[t], unit_noise, all_active)
                m, C, _, _ = update_latent_blocks(m_p, C_p, [obs_t])
                if t + 1 in wanted:
                    prefix[t + 1] = (m.copy(), C.copy())
            no_gap_means[w_idx], ng_cov = prefix[RESTORE_START]
            if no_gap_covs is None:
                no_gap_covs = ng_cov
            for g in GAPS:
                m0, C0 = prefix[RESTORE_START - g]
                dg = decay ** g
                og = dg[:, None] * dg
                gap_means[g][w_idx] = dg * m0
                if g not in gap_covs:
                    gap_covs[g] = og * C0 + model.stationary * (1.0 - og)
            obs_eval[w_idx] = eval_eligible[lo + RESTORE_START:lo + WINDOW]
            truth_task[w_idx] = eval_std[lo + RESTORE_START:lo + WINDOW, task_probe_local]
            truth_unseen[w_idx] = u_eval_std[lo + RESTORE_START:lo + WINDOW]

        init_pairs = {
            g: (np.stack((gap_means[g], no_gap_means)), np.stack((gap_covs[g], no_gap_covs)))
            for g in GAPS
        }

        panels = {"unseen": (unseen_readout, truth_unseen), "task": (task_readout, truth_task)}
        recovery = {}
        for pname, (ro, tr_truth) in panels.items():
            rec_p = {
                "fixed_random_128": _score_plan(design, decay, H, inv_r, obs_eval, init_pairs, ro, tr_truth, rand128_plans),
                "fixed_random_256": _score_plan(design, decay, H, inv_r, obs_eval, init_pairs, ro, tr_truth, rand256_plans),
                "fixed_riccati_128": _score_plan(design, decay, H, inv_r, obs_eval, init_pairs, ro, tr_truth, [fixed_plan]),
                "scheduled_riccati_128": _score_plan(design, decay, H, inv_r, obs_eval, init_pairs, ro, tr_truth, [sched_plans], per_gap_plan=True),
            }
            if published_cells is not None and arm != "published_centered":
                pub_plan = np.broadcast_to(published_cells, (RESTORE, BUDGET))
                rec_p["published_riccati_transfer_128"] = _score_plan(
                    design, decay, H, inv_r, obs_eval, init_pairs, ro, tr_truth, [pub_plan]
                )
            recovery[pname] = rec_p

        arm_outputs[arm] = {
            "elapsed_s": round(time.perf_counter() - t_arm, 2),
            "ou_timescale_spectrum": {
                "min_tau_s": float(taus.min()),
                "median_tau_s": float(np.median(taus)),
                "p90_tau_s": float(np.percentile(taus, 90)),
                "max_tau_s": float(taus.max()),
                "n_slow_ge_32s": int(np.sum(taus >= 32.0)),
                "n_slow_gt_64s": int(np.sum(taus > 64.0)),
                "top8_taus_s": [float(v) for v in taus[-8:][::-1]],
                "slow_block_taus_s": [float(v) for v in model.fitted_decay_s[0][:SLOW_RANK]] if arm == "raw_slow_drift" else None,
            },
            "ou_covariance": {
                "moment_rmse": float(model.moment_rmse),
                "trace_Q": float(np.sum(q_diag)),
                "trace_P0": float(np.sum(p0_diag)),
                "innovation_to_stationary_ratio": float(np.sum(q_diag) / np.sum(p0_diag)),
                "mean_obs_noise_r": float(np.mean(noise)),
            },
            "dimension_scan": dim_scan,
            "riccati_selected_trace_ids": design_cols[eligible_local][fixed_riccati_cells].tolist(),
            "recovery": recovery,
        }
        print(
            f"[Z1-P {fish}] {arm}: med_tau={arm_outputs[arm]['ou_timescale_spectrum']['median_tau_s']:.2f}s "
            f"d_pred={dim_scan['d_predict']} Q/P0={arm_outputs[arm]['ou_covariance']['innovation_to_stationary_ratio']:.3f} "
            f"unseen_Ric_early={recovery['unseen']['fixed_riccati_128']['early_rmse']:.4f} "
            f"unseen_Sched_gap88={recovery['unseen']['scheduled_riccati_128']['gap88_fast_recovery_count']} "
            f"({arm_outputs[arm]['elapsed_s']}s)",
            flush=True,
        )

    # Pairwise Jaccard overlap of 128-channel Fixed Riccati selections across arms
    jaccard = {}
    for a in ARMS:
        jaccard[a] = {}
        sa = riccati_sets[a]
        for b in ARMS:
            sb = riccati_sets[b]
            jaccard[a][b] = round(len(sa & sb) / len(sa | sb), 4)

    return {
        "fish": fish,
        "fish_id": intake_entry["release_members"]["traces.h5"]["member"],
        "n_valid_train_rois": int(len(valid_cols)),
        "design_roi_count": int(DESIGN_CELLS),
        "unseen_probe_count": int(UNSEEN_PROBES),
        "n_eval_windows": int(EVAL_END - VAL_END) // WINDOW,
        "causality_perturbation_cut4500": causality,
        "riccati_128_jaccard": jaccard,
        "arms": arm_outputs,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _aggregate(fish_reports: dict[str, dict]) -> dict:
    summary = {}
    for arm in ARMS:
        rows = [rep["arms"][arm] for rep in fish_reports.values()]
        summary[arm] = {
            "median_tau_s_mean": float(np.mean([r["ou_timescale_spectrum"]["median_tau_s"] for r in rows])),
            "max_tau_s_mean": float(np.mean([r["ou_timescale_spectrum"]["max_tau_s"] for r in rows])),
            "d_predict_by_fish": {f: fish_reports[f]["arms"][arm]["dimension_scan"]["d_predict"] for f in FISH},
            "eval_pred_mse_mean": float(np.mean([r["dimension_scan"]["selected_eval_mse"] for r in rows])),
            "q_over_p0_mean": float(np.mean([r["ou_covariance"]["innovation_to_stationary_ratio"] for r in rows])),
            "jaccard_vs_published_mean": float(np.mean([
                fish_reports[f]["riccati_128_jaccard"]["published_centered"][arm] for f in FISH
            ])),
            "unseen_recovery": {
                strat: {
                    "early_rmse_mean": float(np.sqrt(np.mean([r["recovery"]["unseen"][strat]["early_rmse"] ** 2 for r in rows]))),
                    "full_rmse_mean": float(np.sqrt(np.mean([r["recovery"]["unseen"][strat]["full_rmse"] ** 2 for r in rows]))),
                    "gap88_fast_recovery_rate_mean": float(np.mean([r["recovery"]["unseen"][strat]["gap88_fast_recovery_rate"] for r in rows])),
                    "all_gap_fast_recovery_rate_mean": float(np.mean([r["recovery"]["unseen"][strat]["all_gap_fast_recovery_rate"] for r in rows])),
                }
                for strat in rows[0]["recovery"]["unseen"]
            },
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    started = time.perf_counter()
    fish_reports = {fish: run_fish(args.cache, fish, idx) for idx, fish in enumerate(FISH)}
    report = {
        "schema": "magi_v2.z1_p_preprocessing_causality.v1",
        "scope": "Palieri two-fish raw fluorescence baseline causality audit; ZAPBench taxis sealed",
        "clock": {
            "dt_s": DT_S,
            "train_frames": [0, TRAIN_END],
            "val_frames": [TRAIN_END, VAL_END],
            "eval_frames": [VAL_END, EVAL_END],
            "warm": WARM,
            "gaps": list(GAPS),
            "early": EARLY,
            "restore": RESTORE,
            "recovery_rms": RECOVERY_RMS,
            "recovery_streak": RECOVERY_STREAK,
            "horizon_frames": list(HORIZON_FRAMES),
        },
        "fish": fish_reports,
        "summary": _aggregate(fish_reports),
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Z1-P] wrote {args.output} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
