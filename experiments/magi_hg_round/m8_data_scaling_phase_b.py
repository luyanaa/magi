"""M8 data-scaling phase B: GLM/PLDS scaling fits, U0/U1/U3 scoring, gates,
endpoints and sensitivity layer.  Protocol is frozen and read-only:
results/magi_hg/m8_scaling_protocol.json (SHA pinned below).  scored=false,
promotion=none.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import math
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import m6_plds  # noqa: E402
from experiments.magi_hg_round import m7_input_driven as m70  # noqa: E402
from experiments.magi_hg_round import m7_input_forecast as m7f  # noqa: E402
from experiments.magi_hg_round import m8_data_scaling as m8a  # noqa: E402

PROTOCOL_PATH = ROOT / "results/magi_hg/m8_scaling_protocol.json"
PROTOCOL_SHA = "c6df6545e42c390fb3f864b469668180fa6fd73bdf381c7186391bea2a50af10"
MANIFEST_PATH = ROOT / "artifacts/magi_hg/m8/manifest.json"
GEOMETRY_PATH = ROOT / "results/magi_hg/m8_geometry_recon.json"
M7_1_PROTOCOL_PATH = ROOT / "results/magi_hg/m7_1_protocol.json"
CELLS_DIR = ROOT / "results/magi_hg/m8_scaling_cells"
SCORE_OUT = ROOT / "results/magi_hg/m8_scaling_score.json"
VALIDATION_OUT = ROOT / "results/magi_hg/m8_scaling_validation.json"

COHORT = ["CSH_ZAD_025", "PL050", "KS043", "UCLA048", "DY_016", "PL033", "DY_009"]
T_LATTICE = [110, 220, 440, 880, 1760]
N_LATTICE = ["8", "16", "32", "all"]
PLDS_K = [2, 4]
PLDS_T = [440, 1760]
DT = 0.05
HORIZON_BINS = 20
ORIGIN0_BIN = 2400
ORIGIN_STRIDE = 20
N_ORIGINS = 48
N_GRID = 200
MC_DRAWS = 256
MC_SEED_BASE = 90601
SENS_COHORT = ["PL033", "PL050", "UCLA048"]

_CACHE: dict = {}
_SHA_CACHE: dict = {}


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def load_protocol():
    blob = PROTOCOL_PATH.read_bytes()
    sha = sha256_bytes(blob)
    require(sha == PROTOCOL_SHA,
            f"M8 protocol SHA drift: {sha} != {PROTOCOL_SHA}")
    return json.loads(blob), sha


def load_manifest():
    return json.loads(MANIFEST_PATH.read_text())


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def verify_file_sha(path: Path, expected: str) -> str:
    key = (str(path), expected)
    if key in _SHA_CACHE:
        return _SHA_CACHE[key]
    got = sha256_file(path)
    require(got == expected, f"SHA mismatch for {path}: {got} != {expected}")
    _SHA_CACHE[key] = got
    return got


def isfinite_recursive(obj) -> bool:
    if isinstance(obj, dict):
        return all(isfinite_recursive(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(isfinite_recursive(v) for v in obj)
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, np.integer)):
        return True
    if isinstance(obj, (float, np.floating)):
        return math.isfinite(float(obj))
    return True


# ------------------------------------------------------------------ unit tables / nesting

def selected_units(proto: dict, man: dict, subject: str, n_label: str):
    unit_ids = [int(u) for u in man["animals"][subject]["unit_ids"]]
    if n_label == "all":
        ids = list(unit_ids)
    else:
        ids = [int(u) for u in proto["animals"][subject]["unit_subsets"][n_label]]
    require(all(u in unit_ids for u in ids), f"{subject} selected unit outside manifest unit_ids")
    require(len(set(ids)) == len(ids), f"{subject} duplicate selected unit ids")
    cols = [unit_ids.index(u) for u in ids]
    return ids, cols


def nested_chain_check(proto: dict, man: dict, subject: str) -> dict:
    unit_ids = [int(u) for u in man["animals"][subject]["unit_ids"]]
    sub = proto["animals"][subject]["unit_subsets"]
    s8, s16, s32 = set(map(int, sub["8"])), set(map(int, sub["16"])), set(map(int, sub["32"]))
    allset = set(unit_ids)
    chain = bool(s8 < s16 < s32 < allset and len(s8) == 8 and len(s16) == 16
                 and len(s32) == 32 and len(allset) == proto["animals"][subject]["n_units"])
    # protocol subsets are sorted prefix sets of a single sequential legacy RandomState(888001)
    # stream in the m8_data_scaling cohort order; verified deterministically here.
    return {
        "protocol_subsets_nested": chain,
        "sizes": {"8": len(s8), "16": len(s16), "32": len(s32), "all": len(allset)},
        "subset_of_all": bool(s8 <= allset and s16 <= allset and s32 <= allset),
    }


def seed_prefix_verification(proto: dict, man: dict) -> dict:
    rng = np.random.RandomState(888001)
    out = {}
    ok_all = True
    for s in COHORT:
        u = [int(x) for x in man["animals"][s]["unit_ids"]]
        order = [u[i] for i in rng.permutation(len(u))]
        sub = proto["animals"][s]["unit_subsets"]
        ok8 = set(order[:8]) == set(map(int, sub["8"]))
        ok16 = set(order[:16]) == set(map(int, sub["16"]))
        ok32 = set(order[:32]) == set(map(int, sub["32"]))
        out[s] = {
            "sequential_randomstate_seed": 888001,
            "prefix_8_set_match": bool(ok8),
            "prefix_16_set_match": bool(ok16),
            "prefix_32_set_match": bool(ok32),
            "prefix_sets_all_match": bool(ok8 and ok16 and ok32),
            "derived_order_prefix8": order[:8],
            "protocol_subset8_sorted": sorted(map(int, sub["8"])),
        }
        ok_all = ok_all and ok8 and ok16 and ok32
    return {"pass": bool(ok_all), "per_animal": out,
            "method": "single np.random.RandomState(888001) stream; sequential permutation of sorted unit_ids in COHORT order; protocol unit_subsets recorded as sorted prefix sets",
            "manifest_note": "phase-A manifest nested_unit_order/nested_subsets used default_rng(888001) independently per animal and DIFFER from frozen protocol unit_subsets; protocol unit_subsets are authoritative for execution"}


# ------------------------------------------------------------------ data loading caches

def load_eval_data(subject: str) -> dict:
    key = ("eval", subject)
    if key in _CACHE:
        return _CACHE[key]
    man = load_manifest()
    arts = man["animals"][subject]["artifacts"]
    ec_art = arts["eval_counts"]
    ei_art = arts["eval_inputs"]
    ec_path = ROOT / ec_art["path"]
    ei_path = ROOT / ei_art["path"]
    ec_file_sha = verify_file_sha(ec_path, ec_art["sha256"])
    ei_file_sha = verify_file_sha(ei_path, ei_art["sha256"])
    eval_counts = np.load(ec_path, allow_pickle=False)
    z = np.load(ei_path, allow_pickle=False)
    F = z["F"]
    U = z["U"]
    rollout_raw = z["rollout"].tobytes()
    meta = json.loads(rollout_raw.decode())
    require(eval_counts.shape[0] == 3600, f"{subject} eval_counts rows wrong")
    require(F.shape == (3600, 13) and U.shape == (3600, 7), f"{subject} eval input shapes wrong")
    require(len(meta["origins"]) == N_ORIGINS, f"{subject} eval origin count wrong")
    out = {
        "eval_counts": eval_counts,
        "F_eval": F,
        "U_eval": U,
        "meta": meta,
        "counts_file_sha256": ec_file_sha,
        "inputs_file_sha256": ei_file_sha,
        "counts_array_sha256": sha256_array(eval_counts),
        "F_array_sha256": sha256_array(F),
        "U_array_sha256": sha256_array(U),
        "meta_sha256": sha256_bytes(rollout_raw),
        "counts_path": str(ec_path.relative_to(ROOT)),
        "inputs_path": str(ei_path.relative_to(ROOT)),
        "manifest_hashes": {"eval_counts": ec_art["sha256"], "eval_inputs": ei_art["sha256"],
                            "rollout_sha256": ei_art.get("rollout_sha256")},
    }
    _CACHE[key] = out
    return out


def load_world(subject: str) -> dict:
    key = ("world", subject)
    if key in _CACHE:
        return _CACHE[key]
    tr = m70.read_trials(m8a.sidecar(subject, "trial"))
    valid = m70.complete_mask(tr)
    ev, stim_c, c_sorted = m70.trial_event_streams(tr, valid)
    wheel_t = np.load(m8a.sidecar(subject, "wheel_t"), allow_pickle=False)
    wheel_x = np.load(m8a.sidecar(subject, "wheel_x"), allow_pickle=False)
    out = {"tr": tr, "valid": valid, "ev": ev, "stim_c": stim_c, "c_sorted": c_sorted,
           "wheel_t": wheel_t, "wheel_x": wheel_x}
    _CACHE[key] = out
    return out


def load_fit_artifacts(subject: str, T: int):
    man = load_manifest()
    arts = man["animals"][subject]["artifacts"]
    fc_art = arts[f"fit_counts_T{T}"]
    fi_art = arts[f"fit_inputs_T{T}"]
    fc_path = ROOT / fc_art["path"]
    fi_path = ROOT / fi_art["path"]
    fc_sha = verify_file_sha(fc_path, fc_art["sha256"])
    fi_sha = verify_file_sha(fi_path, fi_art["sha256"])
    counts = np.load(fc_path, allow_pickle=False)
    z = np.load(fi_path, allow_pickle=False)
    F = z["F"]
    U = z["U"]
    require(counts.shape[0] == int(round(T / DT)), f"{subject} T{T} counts rows wrong")
    require(F.shape == (counts.shape[0], 13) and U.shape == (counts.shape[0], 7),
            f"{subject} T{T} input shapes wrong")
    win = fc_art.get("window_s_half_open") or fi_art.get("window_s_half_open")
    require(win is not None and len(win) == 2, f"missing window metadata {subject} T{T}")
    return {"counts": counts, "F": F, "U": U, "window": [float(win[0]), float(win[1])],
            "counts_sha256": fc_sha, "inputs_sha256": fi_sha,
            "counts_path": fc_art["path"], "inputs_path": fi_art["path"]}


def trial_covariates(world: dict, lo: float, hi: float, T_s: int, geom_rec: dict, subject: str, T: int):
    tr = world["tr"]
    valid = world["valid"]
    a0 = tr["intervals_0"]
    b1 = tr["intervals_1"]
    contained = int(np.sum(valid & np.isfinite(a0) & np.isfinite(b1) & (a0 >= lo) & (b1 <= hi)))
    onset_in = int(np.sum(valid & np.isfinite(a0) & (a0 >= lo) & (a0 < hi)))
    overlap = int(np.sum(valid & np.isfinite(a0) & np.isfinite(b1) & (a0 < hi) & (b1 > lo)))
    density = float(contained / (T_s / 60.0))
    g = geom_rec["animals"][subject]["fit_windows"][str(T)]
    return {
        "wall_length_s": float(T_s),
        "n_complete_trials_contained": contained,
        "n_complete_trials_onset_in": onset_in,
        "n_complete_trials_overlapping": overlap,
        "trial_density_per_min": density,
        "geometry_recon_contained": int(g["complete_trials_contained"]),
        "geometry_recon_density_per_min": float(g["trial_density_per_min"]),
        "matches_geometry_recon": bool(
            contained == int(g["complete_trials_contained"])
            and onset_in == int(g["complete_trials_onset_in"])
            and abs(density - float(g["trial_density_per_min"])) < 1e-9),
    }


# ------------------------------------------------------------------ predictor stats & GLM fit

def compute_predictor_stats_window(t0: float, n_bins: int, F_span: np.ndarray,
                                   span_start_t0: float, tr: dict) -> dict:
    """Causal U1 predictor statistics estimated strictly from [t0, t0+n_bins*DT).

    F_span rows start at span_start_t0 and are sliced to the fit window first;
    any rows outside the window are never read.  Trial pairs are filtered so
    both endpoints lie inside the fit window.
    """
    off = int(round((t0 - span_start_t0) / DT))
    require(abs((t0 - span_start_t0) / DT - off) < 1e-6, "span start not aligned to bins")
    require(0 <= off and off + n_bins <= F_span.shape[0], "fit window outside supplied span")
    v = np.asarray(F_span[off:off + n_bins, 0], dtype=np.float64)
    num = float(np.dot(v[:-1], v[1:]))
    den = float(np.dot(v[:-1], v[:-1]))
    require(den > 0.0, "AR(1) speed variance is zero on the fit window")
    phi = num / den
    valid = m70.complete_mask(tr)
    idx = np.where(valid)[0]
    order = idx[np.argsort(tr["intervals_0"][idx], kind="stable")]
    a0 = tr["intervals_0"][order]
    st = tr["stimOn_times"][order]
    go = tr["goCue_times"][order]
    fb = tr["feedback_times"][order]
    lo = float(t0)
    hi = float(t0 + n_bins * DT)

    def med_pairs(x, y):
        m = np.isfinite(x) & np.isfinite(y) & (x >= lo) & (y < hi)
        vals = (y - x)[m]
        require(len(vals) > 0, "no fit-window interval pairs for predictor median")
        return float(np.median(vals)), int(len(vals))

    m_ts, n_ts = med_pairs(a0, st)
    m_sg, n_sg = med_pairs(st, go)
    m_gf, n_gf = med_pairs(go, fb)
    if len(fb) > 1:
        x_ft = fb[:-1]
        y_ft = a0[1:]
        m = np.isfinite(x_ft) & np.isfinite(y_ft) & (x_ft >= lo) & (y_ft < hi)
        vals_ft = (y_ft - x_ft)[m]
    else:
        vals_ft = np.array([], dtype=float)
    require(len(vals_ft) > 0, "no fit-window feedback->next trialstart pairs")
    m_ft = float(np.median(vals_ft))
    n_ft = int(len(vals_ft))
    return {
        "fit_window_s": [lo, hi],
        "fit_window_bins": int(n_bins),
        "ar_phi": float(phi),
        "ar_numerator": num,
        "ar_denominator": den,
        "ar_n_speed_pairs": int(len(v) - 1),
        "m_sg": m_sg, "m_gf": m_gf, "m_ft": m_ft, "m_ts": m_ts,
        "pair_counts": {"m_ts": n_ts, "m_sg": n_sg, "m_gf": n_gf, "m_ft": n_ft},
        "n_valid_complete_trials": int(valid.sum()),
    }


def folds_for_bins(T_bins: int, fold_rule: dict):
    fracs = fold_rule["train_end_fracs"]
    vfrac = fold_rule["validation_len_frac"]
    folds = []
    for f in fracs:
        tr_end = int(round(float(f) * T_bins))
        val_len = int(round(float(vfrac) * T_bins))
        val_end = min(tr_end + val_len, T_bins)
        folds.append((0, tr_end, val_end))
    return folds


def fit_glm_panel_m8(Ffit: np.ndarray, counts_fit: np.ndarray, unit_ids: list,
                     folds: list, lambda_grid: list) -> dict:
    """Exact pure-function copy of m7_input_driven.fit_glm_panel with explicit
    per-cell folds rather than the module-level v1 FOLDS constant."""
    mu = Ffit.mean(axis=0)
    sd = Ffit.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (Ffit - mu) / sd
    units = []
    for j in range(counts_fit.shape[1]):
        y = counts_fit[:, j].astype(np.float64)
        fold_scores = {}
        for lam in lambda_grid:
            nlls = []
            for (tr0, tr1, v1) in folds:
                beta = m70.ridge_poisson_fit(Z[tr0:tr1], y[tr0:tr1], lam)
                rate = m70.glm_rates(Z[tr1:v1], beta)
                yv = y[tr1:v1]
                nlls.append(float(np.mean(m70.poisson_nll(rate, yv))))
            fold_scores[str(lam)] = float(np.mean(nlls))
        lam_best = min(lambda_grid,
                       key=lambda lam: (fold_scores[str(lam)], -math.log10(lam)))
        beta = m70.ridge_poisson_fit(Z, y, lam_best)
        units.append({"unit": int(unit_ids[j]), "lambda": float(lam_best),
                      "fold_mean_nll": fold_scores, "beta": beta.tolist()})
    return {"standardize_mean": mu.tolist(), "standardize_std": sd.tolist(),
            "i0_mean_counts_per_bin": (counts_fit.sum(axis=0) / counts_fit.shape[0]).tolist(),
            "units": units}


def build_rollouts_for_T(subject: str, T: int, proto: dict) -> dict:
    """Per (animal,T): U0/U1/U3 rollout rows and origin states (independent of N)."""
    key = ("rollouts", subject, T)
    if key in _CACHE:
        return _CACHE[key]
    world = load_world(subject)
    fit = load_fit_artifacts(subject, T)
    evd = load_eval_data(subject)
    F_fit = fit["F"]
    lo, hi = fit["window"]
    T_bins = F_fit.shape[0]
    require(abs((hi - lo) - T) < 1e-6, f"{subject} T{T} window length mismatch")
    pstats = compute_predictor_stats_window(lo, T_bins, F_fit, lo, world["tr"])
    meta = evd["meta"]
    F_eval = evd["F_eval"]
    wheel_t, wheel_x = world["wheel_t"], world["wheel_x"]
    eval_start = proto["animals"][subject]["eval_window"]["start_s"]
    rows = {s: np.zeros((N_ORIGINS, HORIZON_BINS, 13), dtype=np.float64)
            for s in ("U0", "U1", "U3")}
    origin_states = []
    u0_max_diff = 0.0
    u0_bitwise = True
    origin_time_max_diff = 0.0
    for oi, o in enumerate(meta["origins"]):
        require(int(o["origin_index"]) == oi, "origin_index ordering drift")
        require(int(o["origin_bin"]) == ORIGIN0_BIN + oi * ORIGIN_STRIDE,
                "origin_bin lattice drift")
        origin_time_max_diff = max(
            origin_time_max_diff,
            abs(float(o["origin_time_s"]) - (eval_start + int(o["origin_bin"]) * DT)))
        ob = int(o["origin_bin"])
        row0 = F_eval[ob].copy()
        os_state = m7f.build_origin_state(o, row0, wheel_t, wheel_x)
        origin_states.append(os_state)
        traj0 = {
            "kind": "U0", "wheel_mode": "frozen", "events": m7f._make_empty_events(),
            "stim_times": np.empty(0, dtype=np.float64),
            "stim_contrasts": np.empty(0, dtype=np.float64), "contrast_mode": "frozen",
        }
        r0 = m7f.strategy_rollout(os_state, traj0)
        r0_ref = m70.rollout_rows(o, row0, HORIZON_BINS)
        diff = float(np.max(np.abs(r0 - r0_ref)))
        u0_max_diff = max(u0_max_diff, diff)
        if not np.array_equal(r0, r0_ref):
            u0_bitwise = False
        rows["U0"][oi] = r0
        end = float(o["origin_time_s"]) + HORIZON_BINS * DT
        t1 = m7f.predict_u1_trajectory(os_state, pstats, end)
        rows["U1"][oi] = m7f.strategy_rollout(os_state, t1)
        t3 = {"kind": "U3", "wheel_mode": "direct",
              "direct_rows": F_eval[ob:ob + HORIZON_BINS].copy()}
        require(t3["direct_rows"].shape[0] == HORIZON_BINS, "U3 horizon rows out of range")
        rows["U3"][oi] = m7f.strategy_rollout(os_state, t3)
    out = {
        "subject": subject, "T_s": int(T), "T_bins": int(T_bins),
        "fit_window": [float(lo), float(hi)],
        "pstats": pstats,
        "rows": rows,
        "origin_states": origin_states,
        "eval_start_s": float(eval_start),
        "origin_time_max_abs_diff_vs_eval_start": float(origin_time_max_diff),
        "u0_max_abs_diff_vs_rollout_rows": float(u0_max_diff),
        "u0_bitwise_equal_rollout_rows": bool(u0_bitwise),
        "fit_counts_sha256": fit["counts_sha256"],
        "fit_inputs_sha256": fit["inputs_sha256"],
    }
    _CACHE[key] = out
    return out


def score_panel_m8(panel: dict, eval_counts_sel: np.ndarray, meta: dict,
                   rows_by_strategy: dict) -> dict:
    """Isomorphic to m7_input_forecast.score_strategy_set; M8 eval rows are
    indexed directly by eval-window-relative origin_bin (origin_base=0)."""
    mu_z = np.array(panel["standardize_mean"])
    sd_z = np.array(panel["standardize_std"])
    i0_mean = np.array(panel["i0_mean_counts_per_bin"])
    n_units = eval_counts_sel.shape[1]
    strats = list(rows_by_strategy.keys())
    nll1_sum = {s: 0.0 for s in strats}
    nll0_sum = 0.0
    n_obs = 0
    require(len(panel["units"]) == n_units, "panel units != eval_counts columns")
    for oi, origin in enumerate(meta["origins"]):
        ob = int(origin["origin_bin"])
        yrows = eval_counts_sel[ob:ob + HORIZON_BINS]
        require(yrows.shape[0] == HORIZON_BINS, "horizon rows out of range")
        Zs = {}
        for s in strats:
            fro = rows_by_strategy[s][oi]
            require(fro.shape == (HORIZON_BINS, 13), "rollout rows shape wrong")
            Zs[s] = (fro - mu_z) / sd_z
        for j in range(n_units):
            beta = np.array(panel["units"][j]["beta"])
            y = yrows[:, j].astype(np.float64)
            nll0_sum += float(m70.poisson_nll(np.full(HORIZON_BINS, i0_mean[j]), y).sum())
            for s in strats:
                rate = m70.glm_rates(Zs[s], beta)
                nll1_sum[s] += float(m70.poisson_nll(rate, y).sum())
            n_obs += HORIZON_BINS
    r_i0 = nll0_sum / n_obs
    out = {"n_units": int(n_units), "n_scored_bins": int(n_obs),
           "R_I0": float(r_i0), "R": {}, "E_input": {}}
    for s in strats:
        r = nll1_sum[s] / n_obs
        out["R"][s] = float(r)
        out["E_input"][s] = float(r - r_i0)
    return out


# ------------------------------------------------------------------ U1 causality gates

def u1_stats_perturbation_test(subject: str, T: int, roll: dict, proto: dict) -> dict:
    world = load_world(subject)
    fit = load_fit_artifacts(subject, T)
    evd = load_eval_data(subject)
    F_fit = fit["F"]
    T_bins = F_fit.shape[0]
    lo, hi = fit["window"]
    tr = world["tr"]
    rng = np.random.default_rng(2026121700 + int(T) + len(subject))
    n_before = 137
    n_after = 211
    F_before = rng.normal(0.0, 100.0, size=(n_before, 13))
    F_after = rng.normal(0.0, 100.0, size=(n_after, 13))
    F_ext = np.vstack([F_before, F_fit, F_after])
    span_start = lo - n_before * DT
    tr_pert = {k: np.array(v, copy=True) for k, v in tr.items()}
    valid = m70.complete_mask(tr_pert)
    a0 = tr_pert["intervals_0"]
    b1 = tr_pert["intervals_1"]
    before = valid & np.isfinite(b1) & (b1 < lo)
    after = valid & np.isfinite(a0) & (a0 >= hi)
    for col in ("intervals_0", "intervals_1", "stimOn_times", "feedback_times", "goCue_times"):
        arr = tr_pert[col].copy()
        arr[before] -= 1e6
        arr[after] += 1e6
        tr_pert[col] = arr
    pstats_pert = compute_predictor_stats_window(lo, T_bins, F_ext, span_start, tr_pert)
    base_stats = roll["pstats"]
    stats_equal = bool(json.dumps(base_stats, sort_keys=True) ==
                       json.dumps(pstats_pert, sort_keys=True))
    max_diff = 0.0
    bitwise = True
    n_origins = 0
    for oi, o in enumerate(evd["meta"]["origins"]):
        os_state = roll["origin_states"][oi]
        end = float(o["origin_time_s"]) + HORIZON_BINS * DT
        r = m7f.strategy_rollout(os_state,
                                 m7f.predict_u1_trajectory(os_state, pstats_pert, end))
        d = float(np.max(np.abs(r - roll["rows"]["U1"][oi])))
        max_diff = max(max_diff, d)
        if not np.array_equal(r, roll["rows"]["U1"][oi]):
            bitwise = False
        n_origins += 1
    return {
        "type": "stats_sources_outside_fit_window_perturbed",
        "padding_rows_before": n_before,
        "padding_rows_after": n_after,
        "outside_trials_perturbed_before": int(before.sum()),
        "outside_trials_perturbed_after": int(after.sum()),
        "pstats_bitwise_equal": stats_equal,
        "u1_rollout_max_abs_diff": float(max_diff),
        "u1_rollout_bitwise_equal": bool(bitwise),
        "n_origins_checked": int(n_origins),
        "pass": bool(stats_equal and bitwise and max_diff == 0.0),
    }


def u1_future_perturbation_test(subject: str, T: int, roll: dict) -> dict:
    world = load_world(subject)
    evd = load_eval_data(subject)
    pstats = roll["pstats"]
    ev, stim_c, c_sorted = world["ev"], world["stim_c"], world["c_sorted"]
    wheel_t, wheel_x = world["wheel_t"], world["wheel_x"]
    meta = evd["meta"]
    full_world = {"ev": ev, "stim_c": stim_c, "c_sorted": c_sorted,
                  "wheel_t": wheel_t, "wheel_x": wheel_x}
    max_trunc = 0.0
    max_shuffle = 0.0
    max_live_arch = 0.0
    bitwise_all = True
    n_wheel_mut_min = 10**9
    n_wheel_mut_max = 0
    n_ev_mut_min = 10**9
    n_ev_mut_max = 0
    for oi, o in enumerate(meta["origins"]):
        ot = float(o["origin_time_s"])
        end = ot + HORIZON_BINS * DT
        os_live = m7f.origin_state_from_world(full_world, ot, oi, int(o["origin_bin"]))
        u1_base = roll["rows"]["U1"][oi]
        u1_live = m7f.strategy_rollout(
            os_live, m7f.predict_u1_trajectory(os_live, pstats, end))
        d_lv = float(np.max(np.abs(u1_live - u1_base)))
        max_live_arch = max(max_live_arch, d_lv)
        if not np.array_equal(u1_live, u1_base):
            bitwise_all = False
        wtr = m7f._truncate_world(ev, stim_c, c_sorted, wheel_t, wheel_x, ot,
                                  keep_script_stim=False)
        os_tr = m7f.origin_state_from_world(wtr, ot, oi, int(o["origin_bin"]))
        u1_tr = m7f.strategy_rollout(
            os_tr, m7f.predict_u1_trajectory(os_tr, pstats, end))
        d_tr = float(np.max(np.abs(u1_tr - u1_base)))
        max_trunc = max(max_trunc, d_tr)
        if not np.array_equal(u1_tr, u1_base):
            bitwise_all = False
        rng = np.random.default_rng(20261230 + oi)
        wm = m7f._mutate_future_world(ev, stim_c, c_sorted, wheel_t, wheel_x, ot, rng,
                                      keep_script_stim=False)
        n_wheel_mut_min = min(n_wheel_mut_min, wm["n_wheel_mut"])
        n_wheel_mut_max = max(n_wheel_mut_max, wm["n_wheel_mut"])
        n_ev_mut_min = min(n_ev_mut_min, wm["n_event_mut"])
        n_ev_mut_max = max(n_ev_mut_max, wm["n_event_mut"])
        os_mu = m7f.origin_state_from_world(wm, ot, oi, int(o["origin_bin"]))
        u1_mu = m7f.strategy_rollout(
            os_mu, m7f.predict_u1_trajectory(os_mu, pstats, end))
        d_mu = float(np.max(np.abs(u1_mu - u1_base)))
        max_shuffle = max(max_shuffle, d_mu)
        if not np.array_equal(u1_mu, u1_base):
            bitwise_all = False
    return {
        "type": "future_eval_inputs_truncated_and_mutated_after_origin",
        "live_vs_archived_u1_max_abs_diff": float(max_live_arch),
        "trunc_future_u1_max_abs_diff": float(max_trunc),
        "shuffle_future_u1_max_abs_diff": float(max_shuffle),
        "min_future_wheel_mutated": int(n_wheel_mut_min),
        "max_future_wheel_mutated": int(n_wheel_mut_max),
        "min_future_events_mutated": int(n_ev_mut_min),
        "max_future_events_mutated": int(n_ev_mut_max),
        "n_origins_checked": len(meta["origins"]),
        "bitwise_all": bool(bitwise_all),
        "pass": bool(bitwise_all and max_live_arch == 0.0 and max_trunc == 0.0
                     and max_shuffle == 0.0),
    }


# ------------------------------------------------------------------ cell computations

def cell_path_glm(subject: str, T: int, n_label: str) -> Path:
    return CELLS_DIR / f"glm_{subject}_T{T}_N{n_label}.json"


def cell_path_plds(subject: str, T: int, k: int) -> Path:
    return CELLS_DIR / f"plds_{subject}_T{T}_k{k}_N32.json"


def compute_glm_cell(subject: str, T: int, n_label: str) -> dict:
    t_start = time.perf_counter()
    proto, psha = load_protocol()
    man = load_manifest()
    geom = json.loads(GEOMETRY_PATH.read_text())
    unit_ids = [int(u) for u in man["animals"][subject]["unit_ids"]]
    sel_ids, cols = selected_units(proto, man, subject, n_label)
    fit = load_fit_artifacts(subject, T)
    F_fit = fit["F"]
    T_bins = F_fit.shape[0]
    lo, hi = fit["window"]
    require(abs((hi - lo) - T) < 1e-6, "fit window length drift")
    fold_rule = proto["constants"]["fold_rule"]
    folds = folds_for_bins(T_bins, fold_rule)
    lambda_grid = list(proto["constants"]["lambda_grid"])
    if T_bins == 2200:
        require(folds == m70.FOLDS, "T=110 scaled folds must reproduce v1 FOLDS bit-exact")
    counts_sel = fit["counts"][:, cols]
    require(counts_sel.shape[1] == len(sel_ids), "selected counts width wrong")
    columns_match = bool(np.array_equal(counts_sel, fit["counts"][:, cols]))
    t_fit = time.perf_counter()
    panel = fit_glm_panel_m8(F_fit, counts_sel.astype(np.float64), sel_ids,
                             folds, lambda_grid)
    fit_s = time.perf_counter() - t_fit
    roll = build_rollouts_for_T(subject, T, proto)
    pstats = roll["pstats"]
    evd = load_eval_data(subject)
    eval_sel = evd["eval_counts"][:, cols]
    t_score = time.perf_counter()
    score = score_panel_m8(panel, eval_sel, evd["meta"],
                           {"U0": roll["rows"]["U0"],
                            "U1": roll["rows"]["U1"],
                            "U3": roll["rows"]["U3"]})
    score_s = time.perf_counter() - t_score
    world = load_world(subject)
    cov = trial_covariates(world, lo, hi, T, geom, subject, T)
    g_u1r_stats = u1_stats_perturbation_test(subject, T, roll, proto)
    g_u1r_future = None
    if n_label == "all":
        g_u1r_future = u1_future_perturbation_test(subject, T, roll)
    chain = nested_chain_check(proto, man, subject)
    sub = proto["animals"][subject]["unit_subsets"]
    n_size = len(unit_ids) if n_label == "all" else int(n_label)
    if n_label == "all":
        cell_nest_ok = True
    elif n_label == "8":
        cell_nest_ok = set(map(int, sub["8"])) < set(map(int, sub["16"])) < set(map(int, sub["32"])) < set(unit_ids)
    elif n_label == "16":
        cell_nest_ok = set(map(int, sub["16"])) < set(map(int, sub["32"])) < set(unit_ids)
    else:
        cell_nest_ok = set(map(int, sub["32"])) < set(unit_ids)
    all_fold_vals = [v for u in panel["units"] for v in u["fold_mean_nll"].values()]
    fin_ok = bool(
        all(math.isfinite(x) for x in all_fold_vals)
        and all(math.isfinite(float(u["lambda"])) for u in panel["units"])
        and all(math.isfinite(x) for x in np.asarray(panel["standardize_mean"]).ravel())
        and all(math.isfinite(x) for x in np.asarray(panel["standardize_std"]).ravel())
        and all(math.isfinite(float(x)) for x in panel["i0_mean_counts_per_bin"])
        and math.isfinite(score["R_I0"])
        and all(math.isfinite(v) for v in score["R"].values())
        and all(math.isfinite(v) for v in score["E_input"].values())
        and all(math.isfinite(float(v)) for v in pstats.values() if isinstance(v, (int, float)))
        and all(math.isfinite(float(x)) for x in roll["rows"]["U0"].ravel())
        and all(math.isfinite(float(x)) for x in roll["rows"]["U1"].ravel())
        and all(math.isfinite(float(x)) for x in roll["rows"]["U3"].ravel())
    )
    cell = {
        "schema": "magi_hg.m8.cell.glm.v1",
        "protocol_sha256": psha,
        "cell_type": "glm",
        "status": "ok",
        "subject": subject,
        "T_s": int(T),
        "T_bins": int(T_bins),
        "N_label": str(n_label),
        "N_units": int(n_size),
        "selected_unit_ids": [int(u) for u in sel_ids],
        "selected_column_indices": [int(c) for c in cols],
        "column_projection_exact": bool(columns_match),
        "fit_window": {"start_s": float(lo), "end_s": float(hi), "length_s": float(hi - lo),
                       "bins": int(T_bins)},
        "fold_bins": [[int(a), int(b), int(c)] for (a, b, c) in folds],
        "fold_rule": fold_rule,
        "lambda_grid": [float(x) for x in lambda_grid],
        "fit_panel": {
            "standardize_mean": panel["standardize_mean"],
            "standardize_std": panel["standardize_std"],
            "i0_mean_counts_per_bin": panel["i0_mean_counts_per_bin"],
            "units": [{"unit": u["unit"], "lambda": u["lambda"],
                       "fold_mean_nll": u["fold_mean_nll"],
                       "beta": u["beta"]} for u in panel["units"]],
        },
        "pstats": pstats,
        "trial_covariates": cov,
        "eval_artifact": {
            "counts_path": evd["counts_path"], "inputs_path": evd["inputs_path"],
            "counts_file_sha256": evd["counts_file_sha256"],
            "inputs_file_sha256": evd["inputs_file_sha256"],
            "counts_array_sha256": evd["counts_array_sha256"],
            "F_array_sha256": evd["F_array_sha256"],
            "U_array_sha256": evd["U_array_sha256"],
            "meta_sha256": evd["meta_sha256"],
        },
        "fit_artifact": {
            "counts_sha256": fit["counts_sha256"],
            "inputs_sha256": fit["inputs_sha256"],
            "counts_path": fit["counts_path"],
            "inputs_path": fit["inputs_path"],
        },
        "rollout": {
            "u0_max_abs_diff_vs_rollout_rows": roll["u0_max_abs_diff_vs_rollout_rows"],
            "u0_bitwise_equal_rollout_rows": roll["u0_bitwise_equal_rollout_rows"],
            "origin_time_max_abs_diff_vs_eval_start": roll["origin_time_max_abs_diff_vs_eval_start"],
            "meta_origin_count": N_ORIGINS,
        },
        "score": score,
        "gates": {
            "G_NEST": {
                "animal_protocol_subsets_nested": chain["protocol_subsets_nested"],
                "cell_subset_nesting_ok": bool(cell_nest_ok),
                "column_index_mapping_ok": bool(all(u in unit_ids for u in sel_ids)
                                                and cols == [unit_ids.index(u) for u in sel_ids]),
                "column_projection_exact": bool(columns_match),
                "pass": bool(chain["protocol_subsets_nested"] and cell_nest_ok and columns_match),
            },
            "G_EVAL_same_artifact": {
                "counts_file_sha256": evd["counts_file_sha256"],
                "inputs_file_sha256": evd["inputs_file_sha256"],
                "counts_array_sha256": evd["counts_array_sha256"],
                "F_array_sha256": evd["F_array_sha256"],
                "U_array_sha256": evd["U_array_sha256"],
                "meta_sha256": evd["meta_sha256"],
            },
            "G_FIN": {"pass": bool(fin_ok)},
            "G_U1r_stats": g_u1r_stats,
            "G_U1r_future": g_u1r_future,
        },
        "timing": {"fit_s": float(fit_s), "score_s": float(score_s),
                   "wall_s": float(time.perf_counter() - t_start)},
    }
    return cell


def compute_plds_cell(subject: str, T: int, k: int) -> dict:
    t_start = time.perf_counter()
    proto, psha = load_protocol()
    man = load_manifest()
    geom = json.loads(GEOMETRY_PATH.read_text())
    unit_ids = [int(u) for u in man["animals"][subject]["unit_ids"]]
    sel_ids, cols = selected_units(proto, man, subject, "32")
    fit = load_fit_artifacts(subject, T)
    Y_fit = fit["counts"][:, cols].astype(np.float64)
    T_bins = Y_fit.shape[0]
    lo, hi = fit["window"]
    m71 = json.loads(M7_1_PROTOCOL_PATH.read_text())
    est = m71["estimation"]
    cfg = {
        "max_iterations": int(est["em_max_iterations"]),
        "rel_tol": float(est["em_rel_tol"]),
        "ridge": float(est["ridge"]),
        "spectral_cap": float(est["spectral_cap"]),
        "m_inner": int(est["m_inner"]),
        "m_tol": float(est["m_tol"]),
        "max_newton": int(est["max_newton"]),
        "newton_tol": float(est["newton_tol"]),
    }
    jb = int(est["jitter_seed_base"])
    n_inits = int(est["n_inits"])
    fits = []
    init_rows = []
    for init_idx in range(n_inits):
        rng = np.random.default_rng(jb + init_idx) if init_idx else None
        t0 = time.perf_counter()
        res = m6_plds.fit_plds(Y_fit, int(k), DT, "poisson", cfg, rng)
        wall = time.perf_counter() - t0
        fits.append(res)
        params = res["params"]
        rho = float(np.abs(np.linalg.eigvals(np.asarray(params["A"]))).max())
        init_rows.append({
            "init_index": int(init_idx),
            "init_rule": "moment" if init_idx == 0 else f"jitter(seed={jb + init_idx})",
            "seed": None if init_idx == 0 else int(jb + init_idx),
            "wall_s": float(wall),
            "em_iterations": int(res["em_iterations"]),
            "converged": bool(res["converged"]),
            "fit_loglik_laplace": float(res["fit_loglik_laplace"]),
            "spectral_radius_A": rho,
        })
    best_idx = int(max(range(len(fits)), key=lambda i: fits[i]["fit_loglik_laplace"]))
    res_best = fits[best_idx]
    params_best = {kk: np.asarray(vv, dtype=np.float64) for kk, vv in res_best["params"].items()}
    require(isinstance(res_best["params"], dict), "PLDS params missing")
    evd = load_eval_data(subject)
    world = load_world(subject)
    cov = trial_covariates(world, lo, hi, T, geom, subject, T)
    meta = evd["meta"]
    eval_sel = evd["eval_counts"][:, cols]
    origins = meta["origins"]
    max_origin_bin = max(int(o["origin_bin"]) for o in origins)
    hist_full = np.vstack([Y_fit, eval_sel[:max_origin_bin].astype(np.float64)])
    t_filt = time.perf_counter()
    _mend, _Pend, sm, sP = m6_plds._filter_history(
        hist_full, params_best, "poisson", DT, return_series=True)
    filt_s = time.perf_counter() - t_filt
    n_units = eval_sel.shape[1]
    idx = np.arange(n_units)
    nll2 = 0.0
    nll0 = 0.0
    nll2_per_origin = []
    cap_hits = 0
    i0_mean = Y_fit.sum(axis=0) / float(T_bins)
    t_pred = time.perf_counter()
    for oi, o in enumerate(origins):
        ob = int(o["origin_bin"])
        state_idx = T_bins + ob - 1
        require(0 <= state_idx < len(sm), "state index out of range")
        seed = MC_SEED_BASE + oi * 7919
        pmf = m6_plds.predictive_count_pmf(
            {"params": params_best, "z_mean": sm[state_idx][None, :],
             "z_var": sP[state_idx][None, :, :], "arm": "poisson", "dt": DT},
            None, HORIZON_BINS, N_GRID, seed, MC_DRAWS)
        require(pmf.shape == (HORIZON_BINS, n_units, N_GRID + 1), "PLDS pmf shape wrong")
        yrows = eval_sel[ob:ob + HORIZON_BINS].astype(np.float64)
        require(yrows.shape[0] == HORIZON_BINS, "PLDS horizon rows out of range")
        for b in range(HORIZON_BINS):
            obs = yrows[b]
            cap_hits += int((obs >= N_GRID).sum())
            capped = np.minimum(obs, N_GRID).astype(np.int64)
            v = -np.log(np.maximum(pmf[b][idx, capped], 1e-300))
            nll2 += float(v.sum())
            nll2_per_origin.append(float(v.sum() / (HORIZON_BINS * n_units)))
            nll0 += float(m70.poisson_nll(np.full(n_units, i0_mean), obs).sum())
    pred_s = time.perf_counter() - t_pred
    denom = float(len(origins) * HORIZON_BINS * n_units)
    R_I2 = nll2 / denom
    R_I0 = nll0 / denom
    params_json = {kk: np.asarray(vv).tolist() for kk, vv in params_best.items()}
    params_finite = all(isfinite_recursive(vv) for vv in params_json.values())
    fin_ok = bool(params_finite and math.isfinite(R_I2) and math.isfinite(R_I0)
                  and math.isfinite(nll2) and math.isfinite(nll0)
                  and all(math.isfinite(x) for x in nll2_per_origin)
                  and all(math.isfinite(x) for x in sm.ravel())
                  and all(math.isfinite(x) for x in sP.ravel())
                  and isfinite_recursive(init_rows))
    chain = nested_chain_check(proto, man, subject)
    cell = {
        "schema": "magi_hg.m8.cell.plds.v1",
        "protocol_sha256": psha,
        "cell_type": "plds",
        "status": "ok",
        "subject": subject,
        "T_s": int(T),
        "T_bins": int(T_bins),
        "k": int(k),
        "N_label": "32",
        "N_units": int(n_units),
        "selected_unit_ids": [int(u) for u in sel_ids],
        "selected_column_indices": [int(c) for c in cols],
        "column_projection_exact": bool(np.array_equal(Y_fit, fit["counts"][:, cols].astype(np.float64))),
        "fit_window": {"start_s": float(lo), "end_s": float(hi), "length_s": float(hi - lo),
                       "bins": int(T_bins)},
        "trial_covariates": cov,
        "fit_em_config": cfg,
        "n_inits": int(n_inits),
        "init_results": init_rows,
        "selected_init_index": best_idx,
        "fit_loglik_laplace": float(res_best["fit_loglik_laplace"]),
        "em_iterations": int(res_best["em_iterations"]),
        "converged": bool(res_best["converged"]),
        "spectral_radius_A": float(np.abs(np.linalg.eigvals(params_best["A"])).max()),
        "params": params_json,
        "eval_artifact": {
            "counts_path": evd["counts_path"], "inputs_path": evd["inputs_path"],
            "counts_file_sha256": evd["counts_file_sha256"],
            "inputs_file_sha256": evd["inputs_file_sha256"],
            "counts_array_sha256": evd["counts_array_sha256"],
            "F_array_sha256": evd["F_array_sha256"],
            "U_array_sha256": evd["U_array_sha256"],
            "meta_sha256": evd["meta_sha256"],
        },
        "fit_artifact": {
            "counts_sha256": fit["counts_sha256"],
            "inputs_sha256": fit["inputs_sha256"],
            "counts_path": fit["counts_path"],
            "inputs_path": fit["inputs_path"],
        },
        "scoring": {
            "convention": "m7_1 I2: filter over concatenated fit+eval rows through origin-1; m6_plds.predictive_count_pmf h=20; seeds 90601+7919*oi; mc_draws=256; n_grid=200",
            "hist_full_length": int(len(hist_full)),
            "filter_state_index_formula": "T_bins + origin_bin - 1",
            "n_origins": len(origins),
            "mc_draws": MC_DRAWS,
            "mc_seed_base": MC_SEED_BASE,
            "n_grid_max": N_GRID,
            "cap_hits": int(cap_hits),
            "n_scored_bins": int(denom),
            "nll2_per_origin": nll2_per_origin,
        },
        "score": {"R_I2": float(R_I2), "R_I0": float(R_I0),
                  "E_I2_minus_I0": float(R_I2 - R_I0),
                  "n_units": int(n_units), "n_scored_bins": int(denom),
                  "cap_hits": int(cap_hits)},
        "gates": {
            "G_NEST": {
                "animal_protocol_subsets_nested": chain["protocol_subsets_nested"],
                "cell_subset_nesting_ok": bool(set(map(int, proto["animals"][subject]["unit_subsets"]["32"])) < set(unit_ids)),
                "column_index_mapping_ok": bool(cols == [unit_ids.index(u) for u in sel_ids]),
                "pass": bool(chain["protocol_subsets_nested"]
                             and set(map(int, proto["animals"][subject]["unit_subsets"]["32"])) < set(unit_ids)
                             and cols == [unit_ids.index(u) for u in sel_ids]),
            },
            "G_EVAL_same_artifact": {
                "counts_file_sha256": evd["counts_file_sha256"],
                "inputs_file_sha256": evd["inputs_file_sha256"],
                "counts_array_sha256": evd["counts_array_sha256"],
                "F_array_sha256": evd["F_array_sha256"],
                "U_array_sha256": evd["U_array_sha256"],
                "meta_sha256": evd["meta_sha256"],
            },
            "G_FIN": {"pass": bool(fin_ok)},
            "G_U1r": "not_applicable_input_free",
        },
        "timing": {"fits_wall_s": float(sum(r["wall_s"] for r in init_rows)),
                   "filter_history_s": float(filt_s),
                   "prediction_s": float(pred_s),
                   "wall_s": float(time.perf_counter() - t_start)},
    }
    return cell


def run_cell_safe(kind: str, subject: str, T: int, narg, force: bool = False) -> dict:
    out_path = cell_path_glm(subject, T, narg) if kind == "glm" else cell_path_plds(subject, T, narg)
    if not force and out_path.is_file():
        try:
            old = json.loads(out_path.read_text())
            if old.get("protocol_sha256") == PROTOCOL_SHA and old.get("status") == "ok":
                return {"status": "skipped", "path": str(out_path.relative_to(ROOT)),
                        "subject": subject, "T": T, "arg": narg}
        except Exception:
            pass
    t0 = time.perf_counter()
    try:
        if kind == "glm":
            cell = compute_glm_cell(subject, T, narg)
        else:
            cell = compute_plds_cell(subject, T, int(narg))
        cell["status"] = "ok"
        write_json(out_path, cell)
        return {"status": "ok", "path": str(out_path.relative_to(ROOT)),
                "subject": subject, "T": T, "arg": narg,
                "wall_s": float(time.perf_counter() - t0)}
    except Exception as exc:
        err = {"schema": "magi_hg.m8.cell.fail.v1", "protocol_sha256": PROTOCOL_SHA,
               "cell_type": kind, "status": "fail", "subject": subject, "T_s": int(T),
               "arg": narg, "error": repr(exc),
               "traceback": traceback.format_exc(),
               "wall_s": float(time.perf_counter() - t0)}
        write_json(out_path, err)
        return {"status": "fail", "path": str(out_path.relative_to(ROOT)),
                "subject": subject, "T": T, "arg": narg, "error": repr(exc)}


def build_task_list(phase: str):
    tasks = []
    if phase in ("glm", "all"):
        for s in COHORT:
            for T in T_LATTICE:
                for n_label in N_LATTICE:
                    tasks.append(("glm", s, T, n_label))
    if phase in ("plds", "all"):
        # long tasks first: T=1760 k=4, T=1760 k=2, T=440 k=4, T=440 k=2
        order = [(1760, 4), (1760, 2), (440, 4), (440, 2)]
        for (T, k) in order:
            for s in COHORT:
                tasks.append(("plds", s, T, k))
    return tasks


def _worker_init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def action_run(phase: str, workers: int, force: bool):
    proto, psha = load_protocol()
    CELLS_DIR.mkdir(parents=True, exist_ok=True)
    tasks = build_task_list(phase)
    results = []
    if workers <= 1:
        _worker_init()
        for kind, s, T, arg in tasks:
            r = run_cell_safe(kind, s, T, arg, force)
            results.append(r)
            print(json.dumps(r), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
            futs = {ex.submit(run_cell_safe, kind, s, T, arg, force): (kind, s, T, arg)
                    for (kind, s, T, arg) in tasks}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                print(json.dumps(r), flush=True)
    ok = sum(1 for r in results if r["status"] in ("ok", "skipped"))
    fail = [r for r in results if r["status"] == "fail"]
    print(f"run phase={phase} total={len(results)} ok={ok} fail={len(fail)}", flush=True)
    return results


# ------------------------------------------------------------------ aggregation helpers

def slope_stats(x, y) -> dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = int(len(x))
    require(n == len(y) and n >= 2, "slope requires >=2 paired values")
    xm = float(x.mean())
    ym = float(y.mean())
    sxx = float(np.sum((x - xm) ** 2))
    require(sxx > 0.0, "zero predictor variance")
    b = float(np.sum((x - xm) * (y - ym)) / sxx)
    a = float(ym - b * xm)
    resid = y - (a + b * x)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - ym) ** 2))
    return {"slope": b, "intercept": a, "n": n,
            "r2": (None if ss_tot == 0 else float(1.0 - ss_res / ss_tot)),
            "x": [float(v) for v in x], "y": [float(v) for v in y]}


def cohort_summary(values: dict) -> dict:
    arr = np.asarray([v for v in values.values() if v is not None and math.isfinite(float(v))],
                     dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None,
                "std": None, "negative_count": 0, "positive_count": 0,
                "per_animal": values}
    return {
        "n": int(len(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr)),
        "negative_count": int(np.sum(arr < 0)),
        "positive_count": int(np.sum(arr > 0)),
        "zero_count": int(np.sum(arr == 0)),
        "per_animal": values,
    }


def load_cells():
    proto, psha = load_protocol()
    man = load_manifest()
    cells = {"glm": {}, "plds": {}}
    fails = []
    missing = []
    for s in COHORT:
        for T in T_LATTICE:
            for nl in N_LATTICE:
                p = cell_path_glm(s, T, nl)
                if not p.is_file():
                    missing.append(str(p.relative_to(ROOT)))
                    continue
                c = json.loads(p.read_text())
                if c.get("status") != "ok":
                    fails.append({"path": str(p.relative_to(ROOT)), "error": c.get("error"),
                                  "type": "glm"})
                else:
                    cells["glm"][(s, T, nl)] = c
        for T in PLDS_T:
            for k in PLDS_K:
                p = cell_path_plds(s, T, k)
                if not p.is_file():
                    missing.append(str(p.relative_to(ROOT)))
                    continue
                c = json.loads(p.read_text())
                if c.get("status") != "ok":
                    fails.append({"path": str(p.relative_to(ROOT)), "error": c.get("error"),
                                  "type": "plds"})
                else:
                    cells["plds"][(s, T, k)] = c
    return proto, psha, man, cells, fails, missing


# ------------------------------------------------------------------ E_TRIAL statistics

def rankdata(x):
    from scipy.stats import rankdata as rd
    return rd(np.asarray(x, dtype=np.float64), method="average")


def spearman_pair(x, y):
    from scipy.stats import spearmanr
    res = spearmanr(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    rho = float(res.statistic)
    p = float(res.pvalue) if res.pvalue is not None and math.isfinite(float(res.pvalue)) else None
    return {"rho": rho if math.isfinite(rho) else None, "pvalue": p, "n": int(len(x))}


def partial_spearman(x, y, controls):
    """Partial Spearman = Pearson correlation of rank residuals after regressing
    each rank on the control ranks (with intercept), multiple controls allowed.
    Returns defined=False when a residual has ~zero variance (perfect rank collinearity)."""
    rx = rankdata(x)
    ry = rankdata(y)
    ctrl = np.column_stack([rankdata(c) for c in controls] + [np.ones(len(rx))])
    bx, *_ = np.linalg.lstsq(ctrl, rx, rcond=None)
    by, *_ = np.linalg.lstsq(ctrl, ry, rcond=None)
    ex = rx - ctrl @ bx
    ey = ry - ctrl @ by
    if np.std(ex) < 1e-10 or np.std(ey) < 1e-10:
        return {"defined": False, "rho": None, "pvalue": None,
                "reason": "rank residual variance is zero (perfect rank collinearity with control)"}
    r = float(np.corrcoef(ex, ey)[0, 1])
    n = len(rx)
    df = n - len(controls) - 2
    if df > 0 and abs(r) < 1.0:
        from scipy.stats import t as tdist
        tstat = r * math.sqrt(df / max(1e-300, 1.0 - r * r))
        p = float(2.0 * tdist.sf(abs(tstat), df))
    else:
        p = None
    return {"defined": True, "rho": r, "pvalue": p, "df": int(df),
            "partial_rank_corr": True, "n": int(n),
            "resid_std_x": float(np.std(ex)), "resid_std_y": float(np.std(ey))}


def ols_with_fe(y, X_cols, group_ids):
    """OLS y ~ predictors + animal fixed effects (one dummy per animal, no
    separate intercept); returns coefficients, cond number, r2."""
    names = list(X_cols.keys())
    X = np.column_stack([np.asarray(X_cols[k], dtype=np.float64) for k in names])
    groups = sorted(set(group_ids))
    dummies = np.column_stack([(np.asarray(group_ids) == g).astype(np.float64) for g in groups])
    Z = np.hstack([X, dummies])
    cond = float(np.linalg.cond(Z))
    beta, *_ = np.linalg.lstsq(Z, np.asarray(y, dtype=np.float64), rcond=None)
    yhat = Z @ beta
    yv = np.asarray(y, dtype=np.float64)
    ss_res = float(np.sum((yv - yhat) ** 2))
    ss_tot = float(np.sum((yv - yv.mean()) ** 2))
    return {"n": int(len(yv)), "names": names + [f"animal_{g}" for g in groups],
            "coef_predictors": {names[i]: float(beta[i]) for i in range(len(names))},
            "condition_number": cond,
            "r2": None if ss_tot == 0 else float(1.0 - ss_res / ss_tot),
            "note": "descriptive observational regression with animal fixed effects; high condition number indicates collinearity between log T and log N_trials"}


# ------------------------------------------------------------------ endpoint computation

def compute_endpoints(proto: dict, cells: dict):
    glm = cells["glm"]
    plds = cells["plds"]
    dropout = proto["dropout_sensitivity"]["fractions_frozen"]
    man = load_manifest()
    n_units_animal = {s: int(man["animals"][s]["n_units"]) for s in COHORT}

    def gv(s, T, nl, key):
        c = glm.get((s, T, nl))
        if c is None:
            return None
        if key == "R_I0":
            return float(c["score"]["R_I0"])
        if key in ("U0", "U1", "U3"):
            return float(c["score"]["R"][key])
        if key in ("E_U0", "E_U1", "E_U3"):
            return float(c["score"]["E_input"][key[2:]])
        raise ValueError(key)

    def pv(s, T, k, key):
        c = plds.get((s, T, k))
        if c is None:
            return None
        if key == "R_I2":
            return float(c["score"]["R_I2"])
        if key == "R_I0":
            return float(c["score"]["R_I0"])
        if key == "E_I2":
            return float(c["score"]["E_I2_minus_I0"])
        raise ValueError(key)

    # ---------------- E_T ----------------
    E_T = {"definition": proto["endpoints"]["E_T"],
           "primary_metric": "mean eval NLL = per-unit marginal mean NLL; GLM U1 primary (U0/U3 reported), PLDS I2",
           "note": "protocol literal linear slope vs log2(T); also report log2(NLL) log-log slope and excess (NLL-NLL_I0) slope",
           "glm": {}, "plds": {}}
    Ts = list(T_LATTICE)
    x_full = [math.log2(T) for T in Ts]
    for strat in ("U1", "U0", "U3"):
        vals_nll, vals_exc, vals_log = {}, {}, {}
        for s in COHORT:
            y = [gv(s, T, "all", strat) for T in Ts]
            i0 = [gv(s, T, "all", "R_I0") for T in Ts]
            if any(v is None for v in y) or any(v is None for v in i0):
                vals_nll[s] = vals_exc[s] = vals_log[s] = None
                continue
            exc = [float(a - b) for a, b in zip(y, i0)]
            row_lin = slope_stats(x_full, y)
            row_exc = slope_stats(x_full, exc)
            row_log = slope_stats(x_full, [math.log2(v) for v in y]) if all(v > 0 for v in y) else {"slope": None}
            vals_nll[s] = row_lin["slope"]
            vals_exc[s] = row_exc["slope"]
            vals_log[s] = row_log.get("slope")
        E_T["glm"][strat] = {
            "N_label": "all",
            "slope_nll_vs_log2T": {"cohort": cohort_summary(vals_nll),
                                   "per_animal_regression": {
                                       s: slope_stats(x_full, [gv(s, T, "all", strat) for T in Ts])
                                       for s in COHORT if all(gv(s, T, "all", strat) is not None for T in Ts)}},
            "slope_excess_vs_log2T": cohort_summary(vals_exc),
            "slope_log2_nll_vs_log2T": cohort_summary(vals_log),
        }
    # PLDS per k
    Tp = list(PLDS_T)
    xp = [math.log2(T) for T in Tp]
    for k in PLDS_K:
        vals_nll, vals_exc, vals_log, vals_i0 = {}, {}, {}, {}
        per_animal = {}
        for s in COHORT:
            y = [pv(s, T, k, "R_I2") for T in Tp]
            i0 = [pv(s, T, k, "R_I0") for T in Tp]
            if any(v is None for v in y) or any(v is None for v in i0):
                vals_nll[s] = vals_exc[s] = vals_log[s] = vals_i0[s] = None
                continue
            exc = [float(a - b) for a, b in zip(y, i0)]
            r_nll = slope_stats(xp, y)
            r_exc = slope_stats(xp, exc)
            r_log = slope_stats(xp, [math.log2(v) for v in y]) if all(v > 0 for v in y) else {"slope": None}
            r_i0 = slope_stats(xp, i0)
            vals_nll[s] = r_nll["slope"]
            vals_exc[s] = r_exc["slope"]
            vals_log[s] = r_log.get("slope")
            vals_i0[s] = r_i0["slope"]
            per_animal[s] = {"R_I2_by_T": y, "R_I0_by_T": i0, "excess_by_T": exc,
                             "slope_nll_vs_log2T": r_nll, "slope_excess_vs_log2T": r_exc,
                             "slope_log2_nll": r_log, "slope_i0": r_i0}
        E_T["plds"][f"k{k}"] = {
            "role": "primary" if k == 4 else "secondary",
            "N_label": "32",
            "slope_nll_vs_log2T": {"cohort": cohort_summary(vals_nll), "per_animal": per_animal},
            "slope_excess_vs_log2T": cohort_summary(vals_exc),
            "slope_log2_nll_vs_log2T": cohort_summary(vals_log),
            "slope_I0_vs_log2T": cohort_summary(vals_i0),
        }

    # ---------------- E_N (GLM; PLDS not applicable) ----------------
    E_N = {"definition": proto["endpoints"]["E_N"],
           "primary_metric": "mean eval NLL GLM U1 at T=1760 vs log2(N) over N lattice {8,16,32,all}; U0/U3 reported",
           "glm": {}, "plds": {}}
    nl_x = [math.log2(8), math.log2(16), math.log2(32), None]
    for strat in ("U1", "U0", "U3"):
        vals_nll, vals_exc, vals_log = {}, {}, {}
        per_animal = {}
        for s in COHORT:
            n_all = n_units_animal[s]
            xs = [math.log2(8), math.log2(16), math.log2(32), math.log2(n_all)]
            y, i0 = [], []
            ok = True
            for nl in N_LATTICE:
                a = gv(s, 1760, nl, strat)
                b = gv(s, 1760, nl, "R_I0")
                if a is None or b is None:
                    ok = False
                    break
                y.append(a)
                i0.append(b)
            if not ok:
                vals_nll[s] = vals_exc[s] = vals_log[s] = None
                continue
            exc = [float(a - b) for a, b in zip(y, i0)]
            rr = slope_stats(xs, y)
            re = slope_stats(xs, exc)
            rl = slope_stats(xs, [math.log2(v) for v in y]) if all(v > 0 for v in y) else {"slope": None}
            vals_nll[s] = rr["slope"]
            vals_exc[s] = re["slope"]
            vals_log[s] = rl.get("slope")
            per_animal[s] = {"N_values": [8, 16, 32, n_all], "R_by_N": y, "R_I0_by_N": i0,
                             "excess_by_N": exc, "slope_nll_vs_log2N": rr,
                             "slope_excess_vs_log2N": re, "slope_log2_nll": rl}
        E_N["glm"][strat] = {
            "T_s": 1760,
            "slope_nll_vs_log2N": {"cohort": cohort_summary(vals_nll), "per_animal": per_animal},
            "slope_excess_vs_log2N": cohort_summary(vals_exc),
            "slope_log2_nll_vs_log2N": cohort_summary(vals_log),
        }
    # secondary T=440 N slope for GLM (supplementary)
    E_N["glm"]["supplementary_T440"] = {}
    for strat in ("U1",):
        vals = {}
        for s in COHORT:
            n_all = n_units_animal[s]
            xs = [math.log2(8), math.log2(16), math.log2(32), math.log2(n_all)]
            y = [gv(s, 440, nl, strat) for nl in N_LATTICE]
            vals[s] = None if any(v is None for v in y) else slope_stats(xs, y)["slope"]
        E_N["glm"]["supplementary_T440"][strat] = cohort_summary(vals)
    # PLDS diagnostic k contrast (no N axis)
    kdiag = {}
    for s in COHORT:
        row = {}
        for T in PLDS_T:
            v2 = pv(s, T, 2, "R_I2")
            v4 = pv(s, T, 4, "R_I2")
            row[f"T{T}"] = {"R_I2_k2": v2, "R_I2_k4": v4,
                            "k4_minus_k2": None if (v2 is None or v4 is None) else float(v4 - v2),
                            "slope_vs_log2k": None if (v2 is None or v4 is None) else float(v4 - v2)}
        kdiag[s] = row
    E_N["plds"] = {
        "status": "not_applicable",
        "reason": "PLDS arm has N fixed at 32 (no N lattice); k in {2,4} is latent dimension d_latent, not N_units. Protocol E_N text mentions T=440,1760 (PLDS) which are E_T T-grid values; E_N computed for GLM only and PLDS k-diagnostic reported separately.",
        "k_diagnostic": kdiag,
        "k_diagnostic_note": "slope_vs_log2k over k in {2,4}: (R_k4 - R_k2)/log2(2) = R_k4 - R_k2; diagnostic only, not the frozen E_N endpoint",
    }

    # ---------------- E_TXN ----------------
    E_TXN = {"definition": proto["endpoints"]["E_TXN"],
             "corner_cells": {"T_s": [110, 1760], "N_labels": ["8", "all"]},
             "definition_impl": "interaction contrast per log2(T): [R(1760,all)-R(110,all)]/log2(16) - [R(1760,8)-R(110,8)]/log2(16), primary U1 raw NLL",
             "glm": {}, "plds": {"status": "not_applicable", "reason": "PLDS N fixed at 32; no 2x2 N corner"}}
    log2_ratio = math.log2(1760.0 / 110.0)  # = 4.0
    for strat in ("U1", "U0", "U3"):
        vals_int, vals_slope_all, vals_slope_8 = {}, {}, {}
        per_animal = {}
        for s in COHORT:
            c = {(T, nl): gv(s, T, nl, strat) for T in (110, 1760) for nl in ("8", "all")}
            if any(v is None for v in c.values()):
                vals_int[s] = vals_slope_all[s] = vals_slope_8[s] = None
                continue
            slope_all = (c[(1760, "all")] - c[(110, "all")]) / log2_ratio
            slope_8 = (c[(1760, "8")] - c[(110, "8")]) / log2_ratio
            inter = float(slope_all - slope_8)
            vals_int[s] = inter
            vals_slope_all[s] = float(slope_all)
            vals_slope_8[s] = float(slope_8)
            per_animal[s] = {"cells": {f"T{T}_N{nl}": float(c[(T, nl)]) for T in (110, 1760) for nl in ("8", "all")},
                             "slope_T_Nall": float(slope_all), "slope_T_N8": float(slope_8),
                             "interaction_slope_all_minus_N8": inter}
        E_TXN["glm"][strat] = {
            "cohort_interaction": cohort_summary(vals_int),
            "cohort_slope_Nall": cohort_summary(vals_slope_all),
            "cohort_slope_N8": cohort_summary(vals_slope_8),
            "per_animal": per_animal,
        }

    # ---------------- E_GLM_PLDS ----------------
    E_GLM_PLDS = {"definition": proto["endpoints"]["E_GLM_PLDS"],
                  "shared_cells": {"T_s": [440, 1760], "N_label": "32"},
                  "definition_impl": "per-animal contrast of slopes vs log2(T) over shared (T,N)=(440,32),(1760,32): GLM(U1) slope - PLDS(I2) slope; log2(1760/440)=2; PLDS k=4 primary, k=2 secondary",
                  "by_k": {}}
    for k in PLDS_K:
        contrast, contrast_exc, glm_vals, plds_vals = {}, {}, {}, {}
        per_animal = {}
        for s in COHORT:
            g440, g1760 = gv(s, 440, "32", "U1"), gv(s, 1760, "32", "U1")
            p440, p1760 = pv(s, 440, k, "R_I2"), pv(s, 1760, k, "R_I2")
            gi440, gi1760 = gv(s, 440, "32", "R_I0"), gv(s, 1760, "32", "R_I0")
            pi440, pi1760 = pv(s, 440, k, "R_I0"), pv(s, 1760, k, "R_I0")
            if any(v is None for v in (g440, g1760, p440, p1760, gi440, gi1760, pi440, pi1760)):
                contrast[s] = contrast_exc[s] = None
                continue
            b_glm = (g1760 - g440) / 2.0
            b_plds = (p1760 - p440) / 2.0
            contrast[s] = float(b_glm - b_plds)
            g_exc = [(g440 - gi440), (g1760 - gi1760)]
            p_exc = [(p440 - pi440), (p1760 - pi1760)]
            b_g_exc = (g_exc[1] - g_exc[0]) / 2.0
            b_p_exc = (p_exc[1] - p_exc[0]) / 2.0
            contrast_exc[s] = float(b_g_exc - b_p_exc)
            glm_vals[s] = float(b_glm)
            plds_vals[s] = float(b_plds)
            per_animal[s] = {
                "glm_cells": {"T440_N32": g440, "T1760_N32": g1760},
                "plds_cells": {"T440_N32_k" + str(k): p440, "T1760_N32_k" + str(k): p1760},
                "glm_slope_T": float(b_glm), "plds_slope_T": float(b_plds),
                "contrast_glm_minus_plds": float(b_glm - b_plds),
                "contrast_excess_glm_minus_plds": float(b_g_exc - b_p_exc),
            }
        E_GLM_PLDS["by_k"][f"k{k}"] = {
            "role": "primary" if k == 4 else "secondary",
            "cohort_contrast": cohort_summary(contrast),
            "cohort_contrast_excess": cohort_summary(contrast_exc),
            "cohort_glm_slope_T_shared": cohort_summary(glm_vals),
            "cohort_plds_slope_T_shared": cohort_summary(plds_vals),
            "per_animal": per_animal,
        }

    # ---------------- E_TRIAL ----------------
    E_TRIAL = {"definition": proto["endpoints"]["E_TRIAL"],
               "note": "observational decomposition only; no causal claim; trial counts are deterministic monotone functions of window length within animal, so rank-based partial Spearman of NLL vs trial count controlling T is rank-degenerate where Spearman(T,N_trials)=1",
               "per_animal_glm_Nall": {},
               "per_animal_note": "5 T levels at N=all; raw Spearman + attempted partial Spearman + trial-density decomposition + descriptive regression",
               "cross_animal_at_fixed_T_glm_Nall": {},
               "cross_animal_at_fixed_T_plds_k4": {},
               "hierarchical_descriptive_regression": {}}
    # per-animal GLM N=all over T
    for s in COHORT:
        rows = []
        for T in Ts:
            c = glm.get((s, T, "all"))
            if c is None:
                continue
            cov = c["trial_covariates"]
            rows.append({"T_s": T, "n_trials_contained": cov["n_complete_trials_contained"],
                         "trial_density_per_min": cov["trial_density_per_min"],
                         "R_U1": float(c["score"]["R"]["U1"]),
                         "R_I0": float(c["score"]["R_I0"]),
                         "E_U1": float(c["score"]["E_input"]["U1"])})
        if len(rows) < 3:
            E_TRIAL["per_animal_glm_Nall"][s] = {"status": "insufficient_cells", "rows": rows}
            continue
        Tarr = [r["T_s"] for r in rows]
        Ntr = [r["n_trials_contained"] for r in rows]
        dens = [r["trial_density_per_min"] for r in rows]
        nll = [r["R_U1"] for r in rows]
        exc = [r["E_U1"] for r in rows]
        rho_TN = spearman_pair(Tarr, Ntr)
        E_TRIAL["per_animal_glm_Nall"][s] = {
            "rows": rows,
            "spearman_nll_vs_T": spearman_pair(nll, Tarr),
            "spearman_nll_vs_Ntr": spearman_pair(nll, Ntr),
            "spearman_nll_vs_density": spearman_pair(nll, dens),
            "spearman_T_vs_Ntr": rho_TN,
            "partial_spearman_nll_vs_Ntr_given_T": partial_spearman(nll, Ntr, [Tarr]),
            "partial_spearman_nll_vs_T_given_Ntr": partial_spearman(nll, Tarr, [Ntr]),
            "partial_spearman_nll_vs_density_given_T": partial_spearman(nll, dens, [Tarr]),
            "partial_spearman_nll_vs_T_given_density": partial_spearman(nll, Tarr, [dens]),
            "log_linear_fe_fit_per_animal": ols_with_fe(
                [math.log2(v) for v in nll],
                {"log2_T": [math.log2(v) for v in Tarr],
                 "log2_Ntr": [math.log2(max(v, 1)) for v in Ntr]},
                ["a"] * len(Tarr)) if all(v > 0 for v in nll) else None,
            "excess_linear_fe_fit_per_animal": ols_with_fe(
                exc,
                {"log2_T": [math.log2(v) for v in Tarr],
                 "log2_Ntr": [math.log2(max(v, 1)) for v in Ntr]},
                ["a"] * len(Tarr)),
        }
    # cross-animal at fixed T (GLM N=all)
    for T in Ts:
        vals_N, vals_dens, vals_nll, vals_nu, vals_drop = [], [], [], [], []
        animals = []
        for s in COHORT:
            c = glm.get((s, T, "all"))
            if c is None:
                continue
            animals.append(s)
            vals_N.append(c["trial_covariates"]["n_complete_trials_contained"])
            vals_dens.append(c["trial_covariates"]["trial_density_per_min"])
            vals_nll.append(float(c["score"]["R"]["U1"]))
            vals_nu.append(int(man["animals"][s]["n_units"]))
            vals_drop.append(float(dropout[s]))
        if len(animals) < 4:
            E_TRIAL["cross_animal_at_fixed_T_glm_Nall"][str(T)] = {"status": "insufficient", "animals": animals}
            continue
        E_TRIAL["cross_animal_at_fixed_T_glm_Nall"][str(T)] = {
            "animals": animals,
            "values": {"n_trials_contained": vals_N, "trial_density_per_min": vals_dens,
                       "R_U1": vals_nll, "n_units": vals_nu, "dropout_fraction": vals_drop},
            "spearman_nll_vs_Ntr": spearman_pair(vals_nll, vals_N),
            "spearman_nll_vs_density": spearman_pair(vals_nll, vals_dens),
            "spearman_nll_vs_dropout": spearman_pair(vals_nll, vals_drop),
            "partial_nll_vs_Ntr_given_dropout": partial_spearman(vals_nll, vals_N, [vals_drop]),
            "partial_nll_vs_Ntr_given_n_units": partial_spearman(vals_nll, vals_N, [vals_nu]),
            "partial_nll_vs_Ntr_given_dropout_n_units": partial_spearman(vals_nll, vals_N, [vals_drop, vals_nu]),
            "partial_nll_vs_dropout_given_Ntr": partial_spearman(vals_nll, vals_drop, [vals_N]),
        }
    # cross-animal PLDS k=4
    for T in PLDS_T:
        animals, vals_N, vals_nll, vals_nu, vals_drop = [], [], [], [], []
        for s in COHORT:
            c = plds.get((s, T, 4))
            if c is None:
                continue
            animals.append(s)
            vals_N.append(c["trial_covariates"]["n_complete_trials_contained"])
            vals_nll.append(float(c["score"]["R_I2"]))
            vals_nu.append(int(man["animals"][s]["n_units"]))
            vals_drop.append(float(dropout[s]))
        if len(animals) >= 4:
            E_TRIAL["cross_animal_at_fixed_T_plds_k4"][str(T)] = {
                "animals": animals,
                "n_trials_contained": vals_N,
                "R_I2": vals_nll,
                "spearman_nll_vs_Ntr": spearman_pair(vals_nll, vals_N),
                "partial_nll_vs_Ntr_given_dropout": partial_spearman(vals_nll, vals_N, [vals_drop]),
                "partial_nll_vs_Ntr_given_n_units": partial_spearman(vals_nll, vals_N, [vals_nu]),
            }
    # hierarchical descriptive regression: GLM N=all (all T, all animals)
    y_log, xT, xN, xNu, groups, y_exc = [], [], [], [], [], []
    for s in COHORT:
        for T in Ts:
            c = glm.get((s, T, "all"))
            if c is None:
                continue
            ntr = max(1, int(c["trial_covariates"]["n_complete_trials_contained"]))
            r = float(c["score"]["R"]["U1"])
            if r > 0:
                y_log.append(math.log2(r))
                xT.append(math.log2(T))
                xN.append(math.log2(ntr))
                xNu.append(math.log2(int(man["animals"][s]["n_units"])))
                groups.append(s)
                y_exc.append(float(c["score"]["E_input"]["U1"]))
    E_TRIAL["hierarchical_descriptive_regression"]["glm_Nall_log2NLL"] = ols_with_fe(
        y_log, {"log2_T": xT, "log2_Ntr": xN, "log2_N_units": xNu}, groups) if y_log else None
    E_TRIAL["hierarchical_descriptive_regression"]["glm_Nall_excess_NLL"] = ols_with_fe(
        y_exc, {"log2_T": xT, "log2_Ntr": xN, "log2_N_units": xNu}, groups) if y_exc else None
    # PLDS k=4 (T=440,1760)
    y_log, xT, xN, xNu, groups, y_exc = [], [], [], [], [], []
    for s in COHORT:
        for T in PLDS_T:
            c = plds.get((s, T, 4))
            if c is None:
                continue
            ntr = max(1, int(c["trial_covariates"]["n_complete_trials_contained"]))
            r = float(c["score"]["R_I2"])
            if r > 0:
                y_log.append(math.log2(r))
                xT.append(math.log2(T))
                xN.append(math.log2(ntr))
                xNu.append(math.log2(int(man["animals"][s]["n_units"])))
                groups.append(s)
                y_exc.append(float(c["score"]["E_I2_minus_I0"]))
    E_TRIAL["hierarchical_descriptive_regression"]["plds_k4_log2NLL"] = ols_with_fe(
        y_log, {"log2_T": xT, "log2_Ntr": xN, "log2_N_units": xNu}, groups) if y_log else None
    E_TRIAL["hierarchical_descriptive_regression"]["plds_k4_excess_NLL"] = ols_with_fe(
        y_exc, {"log2_T": xT, "log2_Ntr": xN, "log2_N_units": xNu}, groups) if y_exc else None

    return {"E_T": E_T, "E_N": E_N, "E_TXN": E_TXN,
            "E_GLM_PLDS": E_GLM_PLDS, "E_TRIAL": E_TRIAL}


# ------------------------------------------------------------------ sensitivity & gates

def compute_sensitivity(proto: dict, endpoints: dict):
    sens = list(proto["dropout_sensitivity"]["sensitivity_cohort"])
    E_T = endpoints["E_T"]
    E_N = endpoints["E_N"]
    E_GP = endpoints["E_GLM_PLDS"]
    key_defs = {
        "GLM_T_slope_raw_U1_Nall": {
            "values": E_T["glm"]["U1"]["slope_nll_vs_log2T"]["cohort"]["per_animal"],
            "description": "E_T GLM U1 N=all slope of mean eval NLL vs log2(T) [protocol literal]",
            "metric": "raw_nll",
        },
        "GLM_N_slope_raw_U1_T1760": {
            "values": E_N["glm"]["U1"]["slope_nll_vs_log2N"]["cohort"]["per_animal"],
            "description": "E_N GLM U1 T=1760 slope of mean eval NLL vs log2(N) [protocol literal]",
            "metric": "raw_nll",
        },
        "GLM_vs_PLDS_slope_contrast_raw_k4": {
            "values": E_GP["by_k"]["k4"]["cohort_contrast"]["per_animal"],
            "description": "E_GLM_PLDS k=4 slope contrast GLM(U1) - PLDS(I2) on shared (440,32),(1760,32) [protocol literal]",
            "metric": "raw_nll",
        },
        "GLM_T_slope_excess_U1_Nall": {
            "values": E_T["glm"]["U1"]["slope_excess_vs_log2T"]["per_animal"],
            "description": "E_T GLM U1 N=all slope of excess NLL (NLL-NLL_I0) vs log2(T) [design sec.4 literal]",
            "metric": "excess_nll",
        },
        "GLM_N_slope_excess_U1_T1760": {
            "values": E_N["glm"]["U1"]["slope_excess_vs_log2N"]["per_animal"],
            "description": "E_N GLM U1 T=1760 slope of excess NLL (NLL-NLL_I0) vs log2(N) [design sec.4 literal]",
            "metric": "excess_nll",
        },
        "GLM_vs_PLDS_slope_contrast_excess_k4": {
            "values": E_GP["by_k"]["k4"]["cohort_contrast_excess"]["per_animal"],
            "description": "E_GLM_PLDS k=4 slope contrast (excess NLL) GLM(U1) - PLDS(I2) on shared (440,32),(1760,32) [design sec.4 literal]",
            "metric": "excess_nll",
        },
    }
    out = {"sensitivity_cohort": sens,
           "rule": proto["dropout_sensitivity"]["rule"],
           "threshold": proto["dropout_sensitivity"]["threshold"],
           "fractions_frozen": proto["dropout_sensitivity"]["fractions_frozen"],
           "endpoints": {}}
    all_pass = True
    for name, spec in key_defs.items():
        vals = spec["values"]
        full_present = {s: vals.get(s) for s in COHORT if vals.get(s) is not None}
        sens_present = {s: vals.get(s) for s in sens if vals.get(s) is not None}
        full_med = float(np.median(list(full_present.values()))) if full_present else None
        sens_med = float(np.median(list(sens_present.values()))) if sens_present else None
        def direction(v):
            if v is None:
                return None
            return "+" if v > 0 else ("-" if v < 0 else "0")
        full_dir = direction(full_med)
        sens_dir = direction(sens_med)
        sign_agree = bool(full_med is not None and sens_med is not None
                          and ((full_med > 0 and sens_med > 0) or (full_med < 0 and sens_med < 0)))
        ep_pass = bool(sign_agree and full_dir == sens_dir and full_dir in ("+", "-"))
        all_pass = all_pass and ep_pass
        out["endpoints"][name] = {
            "description": spec["description"],
            "full_cohort_per_animal": full_present,
            "sensitivity_cohort_per_animal": sens_present,
            "full_cohort_median": full_med,
            "sensitivity_cohort_median": sens_med,
            "full_cohort_mean": float(np.mean(list(full_present.values()))) if full_present else None,
            "sensitivity_cohort_mean": float(np.mean(list(sens_present.values()))) if sens_present else None,
            "full_direction": full_dir,
            "sensitivity_direction": sens_dir,
            "sign_agree": sign_agree,
            "direction_agree": bool(full_dir == sens_dir),
            "pass": ep_pass,
        }
    raw_names = [k for k, v in key_defs.items() if v["metric"] == "raw_nll"]
    excess_names = [k for k, v in key_defs.items() if v["metric"] == "excess_nll"]
    raw_pass = all(out["endpoints"][k]["pass"] for k in raw_names)
    excess_pass = all(out["endpoints"][k]["pass"] for k in excess_names)
    out["raw_protocol_literal_all_pass"] = bool(raw_pass)
    out["excess_design_literal_all_pass"] = bool(excess_pass)
    out["overall"] = "PASS" if all_pass else "INCONSISTENT"
    out["all_pass"] = bool(all_pass)
    out["metric_note"] = ("Protocol endpoints text names 'mean eval NLL' (raw); design §4 names R=NLL(model)-NLL(I0) (excess). "
                          "Both metric families are reported; overall is PASS only if all six checks agree in sign/median direction.")
    return out


def build_validation(proto, psha, man, cells, fails, missing):
    glm = cells["glm"]
    plds = cells["plds"]
    # completeness
    expected_glm = len(COHORT) * len(T_LATTICE) * len(N_LATTICE)
    expected_plds = len(COHORT) * len(PLDS_T) * len(PLDS_K)
    completeness = {
        "expected_glm": expected_glm, "completed_glm": len(glm),
        "expected_plds": expected_plds, "completed_plds": len(plds),
        "failed_cells": fails, "missing_cells": missing,
        "complete": bool(len(glm) == expected_glm and len(plds) == expected_plds
                         and not fails and not missing),
    }
    # G-NEST
    seed_ver = seed_prefix_verification(proto, man)
    nest_animals = {}
    nest_fail_cells = []
    for s in COHORT:
        unit_ids = [int(u) for u in man["animals"][s]["unit_ids"]]
        chain = nested_chain_check(proto, man, s)
        per_cell = {}
        ok = chain["protocol_subsets_nested"]
        for key, c in list(glm.items()) + list(plds.items()):
            if key[0] != s:
                continue
            cid = f"{c['cell_type']}_{s}_T{c['T_s']}_" + (f"N{c['N_label']}" if c["cell_type"] == "glm" else f"k{c['k']}_N32")
            g = c["gates"]["G_NEST"]
            good = bool(g["pass"] and g["cell_subset_nesting_ok"] and g["column_index_mapping_ok"]
                        and c["column_projection_exact"]
                        and all(int(u) in unit_ids for u in c["selected_unit_ids"])
                        and c["selected_column_indices"] == [unit_ids.index(int(u)) for u in c["selected_unit_ids"]])
            per_cell[cid] = good
            if not good:
                nest_fail_cells.append(cid)
            ok = ok and good
        nest_animals[s] = {"protocol_subsets_nested": chain["protocol_subsets_nested"],
                           "seed_prefix_sets": seed_ver["per_animal"][s]["prefix_sets_all_match"],
                           "cells_checked": len(per_cell),
                           "cell_pass_count": int(sum(per_cell.values())),
                           "cell_checks": per_cell,
                           "pass": bool(ok and seed_ver["per_animal"][s]["prefix_sets_all_match"])}
    G_NEST = {
        "criterion": proto["gates"]["G-NEST"],
        "pass": bool(seed_ver["pass"] and all(v["pass"] for v in nest_animals.values())
                     and not nest_fail_cells),
        "seed_prefix_verification": seed_ver,
        "animals": nest_animals,
        "failed_cells": nest_fail_cells,
        "manifest_note": seed_ver["manifest_note"],
    }
    # G-EVAL
    eval_animals = {}
    eval_ok_all = True
    for s in COHORT:
        evd = load_eval_data(s)
        arts = man["animals"][s]["artifacts"]
        counts_hash = evd["counts_array_sha256"]
        F_hash = evd["F_array_sha256"]
        U_hash = evd["U_array_sha256"]
        meta_hash = evd["meta_sha256"]
        cells_seen = []
        ok = True
        for key, c in list(glm.items()) + list(plds.items()):
            if key[0] != s:
                continue
            ea = c["eval_artifact"]
            good = bool(ea["counts_file_sha256"] == arts["eval_counts"]["sha256"]
                        and ea["inputs_file_sha256"] == arts["eval_inputs"]["sha256"]
                        and ea["counts_array_sha256"] == counts_hash
                        and ea["F_array_sha256"] == F_hash
                        and ea["U_array_sha256"] == U_hash
                        and ea["meta_sha256"] == meta_hash)
            cells_seen.append({"cell": f"{c['cell_type']}_{s}_T{c['T_s']}", "ok": good})
            ok = ok and good
        # live bitwise re-check across two independent loads
        ec_path = ROOT / evd["counts_path"]
        ei_path = ROOT / evd["inputs_path"]
        ec2 = np.load(ec_path, allow_pickle=False)
        z2 = np.load(ei_path, allow_pickle=False)
        live_bitwise = bool(np.array_equal(ec2, evd["eval_counts"])
                            and np.array_equal(z2["F"], evd["F_eval"])
                            and np.array_equal(z2["U"], evd["U_eval"])
                            and sha256_bytes(z2["rollout"].tobytes()) == meta_hash)
        eval_animals[s] = {
            "counts_file_sha256": evd["counts_file_sha256"],
            "inputs_file_sha256": evd["inputs_file_sha256"],
            "counts_array_sha256": counts_hash,
            "F_array_sha256": F_hash, "U_array_sha256": U_hash,
            "meta_sha256": meta_hash,
            "cells_checked": len(cells_seen),
            "all_cells_same_artifact_and_hash": bool(ok),
            "live_reload_bitwise_equal": live_bitwise,
            "pass": bool(ok and live_bitwise),
        }
        eval_ok_all = eval_ok_all and eval_animals[s]["pass"]
    G_EVAL = {
        "criterion": proto["gates"]["G-EVAL"],
        "pass": bool(eval_ok_all),
        "animals": eval_animals,
        "note": "all (T,N) cells for an animal reference the same frozen eval_counts/eval_inputs artifact; per-cell file/array hashes recorded and compared; live reload verified bitwise",
    }
    # G-FIN
    nonfinite = []
    fin_ok_cells = 0
    total_cells = len(glm) + len(plds)
    for key, c in list(glm.items()) + list(plds.items()):
        cid = f"{c['cell_type']}_{key[0]}_T{c['T_s']}_" + (f"N{c['N_label']}" if c["cell_type"] == "glm" else f"k{c['k']}")
        # explicit check key score fields + whole-cell finite scan (exclude strings)
        finite = isfinite_recursive(c)
        # scan numerics only by recursively stripping path metadata not needed: isfinite_recursive covers all floats
        if not finite or not c["gates"]["G_FIN"]["pass"]:
            nonfinite.append(cid)
        else:
            fin_ok_cells += 1
    G_FIN = {
        "criterion": proto["gates"]["G-FIN"],
        "pass": bool(fin_ok_cells == total_cells and total_cells == expected_glm + expected_plds and not nonfinite),
        "cells_checked": int(total_cells),
        "cells_finite": int(fin_ok_cells),
        "nonfinite_or_failed_cells": nonfinite,
        "failed_cells": fails,
    }
    # G-U1r
    u1r_cells = {}
    u1r_fail = []
    u1r_future_cells = {}
    u1r_future_fail = []
    for key, c in glm.items():
        cid = f"{key[0]}_T{key[1]}_N{key[2]}"
        gs = c["gates"]["G_U1r_stats"]
        u1r_cells[cid] = bool(gs["pass"] and gs["pstats_bitwise_equal"]
                              and gs["u1_rollout_bitwise_equal"]
                              and gs["u1_rollout_max_abs_diff"] == 0.0)
        if not u1r_cells[cid]:
            u1r_fail.append(cid)
        if key[2] == "all":
            gf = c["gates"].get("G_U1r_future")
            okf = bool(gf is not None and gf["pass"] and gf["bitwise_all"]
                       and gf["live_vs_archived_u1_max_abs_diff"] == 0.0
                       and gf["trunc_future_u1_max_abs_diff"] == 0.0
                       and gf["shuffle_future_u1_max_abs_diff"] == 0.0
                       and gf["min_future_wheel_mutated"] > 0
                       and gf["min_future_events_mutated"] > 0)
            u1r_future_cells[f"{key[0]}_T{key[1]}"] = okf
            if not okf:
                u1r_future_fail.append(f"{key[0]}_T{key[1]}")
    G_U1r = {
        "criterion": proto["gates"]["G-U1r"],
        "pass": bool(u1r_cells and all(u1r_cells.values())
                     and u1r_future_cells and all(u1r_future_cells.values())),
        "stats_source_perturbation": {
            "cells_checked": len(u1r_cells),
            "cells_pass": int(sum(u1r_cells.values())),
            "failed_cells": u1r_fail,
            "description": "per cell: pad F outside fit window with random rows, shift all trials wholly outside fit window away, recompute predictor stats on window slice and U1 trajectories on fixed origin states; require bitwise identity",
        },
        "future_input_perturbation": {
            "animal_T_checked": len(u1r_future_cells),
            "animal_T_pass": int(sum(u1r_future_cells.values())),
            "failed": u1r_future_fail,
            "description": "per animal x T (N=all cell): truncate and mutate all wheel/event/stimulus inputs after each origin; rebuild origin state from perturbed world; U1 rollout bitwise identical; also live-vs-archived origin state equality",
        },
        "per_cell_stats": u1r_cells,
        "per_animal_T_future": u1r_future_cells,
    }
    gates = {"G-NEST": G_NEST, "G-U1r": G_U1r, "G-EVAL": G_EVAL, "G-FIN": G_FIN}
    all_pass = bool(G_NEST["pass"] and G_U1r["pass"] and G_EVAL["pass"] and G_FIN["pass"]
                    and completeness["complete"])
    return {
        "schema": "magi_hg.m8.scaling.validation.v1",
        "protocol_sha256": psha,
        "protocol_recalculated_unchanged": bool(sha256_bytes(PROTOCOL_PATH.read_bytes()) == PROTOCOL_SHA),
        "validated_at_utc": now_utc(),
        "scored": False, "promotion": "none",
        "completeness": completeness,
        "gates": gates,
        "all_gates_pass": all_pass,
        "anomalies": [],
        "notes": {
            "protocol_unit_subsets_vs_manifest": seed_ver["manifest_note"],
        },
    }


def action_aggregate():
    proto, psha = load_protocol()
    man = load_manifest()
    cells, fails, missing = None, None, None
    proto, psha, man, cells, fails, missing = load_cells()
    endpoints = compute_endpoints(proto, cells)
    sensitivity = compute_sensitivity(proto, endpoints)
    validation = build_validation(proto, psha, man, cells, fails, missing)
    for key, c in sorted(cells["glm"].items()):
        vals = [c["score"]["R"]["U0"], c["score"]["R"]["U1"], c["score"]["R"]["U3"], c["score"]["R_I0"]]
        if max(abs(float(v)) for v in vals) > 10.0:
            validation["anomalies"].append({
                "type": "extreme_mean_nll_glm_cell",
                "cell": f"glm_{key[0]}_T{key[1]}_N{key[2]}",
                "R_I0": c["score"]["R_I0"], "R_U0": c["score"]["R"]["U0"],
                "R_U1": c["score"]["R"]["U1"], "R_U3": c["score"]["R"]["U3"],
                "note": "finite but extreme; reported as-is, no cell dropped; G-FIN only requires finite NLL",
            })
    # compact cell tables
    glm_table = {}
    for (s, T, nl), c in sorted(cells["glm"].items()):
        glm_table[f"{s}|T{T}|N{nl}"] = {
            "subject": s, "T_s": T, "N_label": nl, "N_units": c["N_units"],
            "R_I0": c["score"]["R_I0"], "R_U0": c["score"]["R"]["U0"],
            "R_U1": c["score"]["R"]["U1"], "R_U3": c["score"]["R"]["U3"],
            "E_U0": c["score"]["E_input"]["U0"], "E_U1": c["score"]["E_input"]["U1"],
            "E_U3": c["score"]["E_input"]["U3"],
            "pstats": {k: c["pstats"][k] for k in ("ar_phi", "m_ts", "m_sg", "m_gf", "m_ft")},
            "trial_covariates": {k: c["trial_covariates"][k] for k in
                                 ("n_complete_trials_contained", "trial_density_per_min")},
            "selected_lambdas": {str(u["unit"]): u["lambda"] for u in c["fit_panel"]["units"]},
            "cell_path": str(cell_path_glm(s, T, nl).relative_to(ROOT)),
        }
    plds_table = {}
    for (s, T, k), c in sorted(cells["plds"].items()):
        plds_table[f"{s}|T{T}|k{k}|N32"] = {
            "subject": s, "T_s": T, "k": k, "N_units": c["N_units"],
            "R_I2": c["score"]["R_I2"], "R_I0": c["score"]["R_I0"],
            "E_I2_minus_I0": c["score"]["E_I2_minus_I0"],
            "fit_loglik_laplace": c["fit_loglik_laplace"],
            "em_iterations": c["em_iterations"], "converged": c["converged"],
            "spectral_radius_A": c["spectral_radius_A"],
            "trial_covariates": {kk: c["trial_covariates"][kk] for kk in
                                 ("n_complete_trials_contained", "trial_density_per_min")},
            "cell_path": str(cell_path_plds(s, T, k).relative_to(ROOT)),
        }
    anomalies = []
    for key, c in sorted(cells["glm"].items()):
        vals = [c["score"]["R"]["U0"], c["score"]["R"]["U1"], c["score"]["R"]["U3"], c["score"]["R_I0"]]
        if max(abs(float(v)) for v in vals) > 10.0:
            anomalies.append({
                "type": "extreme_mean_nll_glm_cell",
                "cell": f"glm_{key[0]}_T{key[1]}_N{key[2]}",
                "path": str(cell_path_glm(key[0], key[1], key[2]).relative_to(ROOT)),
                "R_I0": c["score"]["R_I0"], "R_U0": c["score"]["R"]["U0"],
                "R_U1": c["score"]["R"]["U1"], "R_U3": c["score"]["R"]["U3"],
                "note": "finite but extreme; reported as-is, no cell dropped; G-FIN only requires finite NLL",
            })
    warnings = []
    if not validation["completeness"]["complete"]:
        warnings.append("incomplete or failed cells; see validation.completeness")
    warnings.append("protocol unit_subsets generated by sequential RandomState(888001) stream in COHORT order; phase-A manifest nested_subsets differ (default_rng) and were not used")
    warnings.append("endpoint metric ambiguity: protocol wording 'mean eval NLL' (linear slope vs log2 scale) reported primary; design §4 log-log/excess slopes also reported")
    warnings.append("E_N for PLDS not applicable (N fixed at 32); k diagnostic reported separately")
    score = {
        "schema": "magi_hg.m8.scaling.score.v1",
        "protocol_sha256": psha,
        "design_doc": proto["design_doc"],
        "generated_at_utc": now_utc(),
        "scored": False, "promotion": "none",
        "state": "phase_B_data_scaling_complete" if validation["all_gates_pass"] else "phase_B_with_gate_failures",
        "cell_counts": {"glm": len(cells["glm"]), "plds": len(cells["plds"]),
                        "failed": len(fails), "missing": len(missing)},
        "glm_cells": glm_table,
        "plds_cells": plds_table,
        "endpoints": endpoints,
        "sensitivity": sensitivity,
        "validation_summary": {
            "all_gates_pass": validation["all_gates_pass"],
            "G-NEST_pass": validation["gates"]["G-NEST"]["pass"],
            "G-U1r_pass": validation["gates"]["G-U1r"]["pass"],
            "G-EVAL_pass": validation["gates"]["G-EVAL"]["pass"],
            "G-FIN_pass": validation["gates"]["G-FIN"]["pass"],
            "completeness": validation["completeness"]["complete"],
        },
        "warnings": warnings,
        "anomalies": anomalies,
    }
    write_json(SCORE_OUT, score)
    write_json(VALIDATION_OUT, validation)
    print("aggregate: cells", score["cell_counts"], "gates_pass", validation["all_gates_pass"],
          "sensitivity", sensitivity["overall"], flush=True)
    print("E_T GLM U1 slope cohort:", endpoints["E_T"]["glm"]["U1"]["slope_nll_vs_log2T"]["cohort"]["median"],
          "E_N GLM U1 slope cohort:", endpoints["E_N"]["glm"]["U1"]["slope_nll_vs_log2N"]["cohort"]["median"],
          "E_GLM_PLDS k4 contrast cohort:", endpoints["E_GLM_PLDS"]["by_k"]["k4"]["cohort_contrast"]["median"],
          flush=True)
    return score, validation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["run", "glm", "plds", "aggregate", "check_protocol"])
    ap.add_argument("--phase", default="all", choices=["glm", "plds", "all"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.action == "check_protocol":
        proto, psha = load_protocol()
        print("protocol_sha256", psha)
        return
    if args.action in ("run", "glm", "plds"):
        phase = args.phase if args.action == "run" else args.action
        action_run(phase, args.workers, args.force)
        return
    if args.action == "aggregate":
        action_aggregate()
        return


if __name__ == "__main__":
    main()
