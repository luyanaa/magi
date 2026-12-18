"""M7-Input-Forecast runner: U0-U3 input strategy separation (magi_hg.m7.protocol.forecast.v1).

Frozen files are import-only; all new machinery lives here.
Actions: build, validate, score, all.  scored=false, promotion=none.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import m7_input_driven as v1  # noqa: E402
from experiments.magi_hg_round import m7_input_driven_v2 as v2  # noqa: E402
from experiments.magi_hg_round.m7_input_driven import (  # noqa: E402
    DT, FIT_BINS, TOT_BINS, HORIZON_BINS, ORIGIN0_BIN, N_ORIGINS, ORIGIN_STRIDE,
    N_GRID, FEATURE_CAP_S, IN_TRIAL_WINDOW_S, RECENCY_KEYS, F_CHANNELS,
    require, sha256_file, sha256_bytes, load_inputs, rollout_rows, read_trials,
    complete_mask, open_sidecar, animal_sidecar_pin, fit_glm_panel, poisson_nll,
    glm_rates, rollout_metadata, build_features, _phi, _asof_positions, _disp,
)

PROTOCOL = {
    "path": "results/magi_hg/m7_forecast_protocol.json",
    "sha256": "57435f2b9b2c45fca7d51ca5dae5114183613e270853e91bc2a6d6fdfead6cc8",
}

ART = ROOT / "artifacts/magi_hg/m7_forecast"
SCORE_OUT = ROOT / "results/magi_hg/m7_forecast_score.json"
VALIDATE_OUT = ROOT / "results/magi_hg/m7_forecast_validation.json"
V1_CUSTODIAN = ROOT / "results/magi_hg/m7_v1_custodian.json"
V2_CUSTODIAN = ROOT / "results/magi_hg/m7_v2_custodian.json"
V2_FIT = ROOT / "results/magi_hg/m7_v2_fit.json"
V2_SCORE = ROOT / "results/magi_hg/m7_v2_score.json"

STRATEGIES = ["U0", "U1", "U2", "U3"]
MAX_PREDICTED_TRIALS = 3
F_LOSS_DENOM_MIN = 1e-6
PLACEBO_THRESHOLD = -0.001
SIM_ANIMAL = "CSH_ZAD_025"
SIM_SEED = 20261217
SIM_NOISE_SEED = 20261218
SIM_SIGMAS = [0.0, 0.5, 1.0, 2.0]
WHEEL_ABS_MAX_BINS = 40  # 2 s / 0.05 s
_CACHE: dict = {}


def load_protocol() -> dict:
    blob = (ROOT / PROTOCOL["path"]).read_bytes()
    require(sha256_bytes(blob) == PROTOCOL["sha256"],
            "M7-forecast protocol bytes do not match the pinned SHA-256")
    return json.loads(blob)


# ------------------------------------------------------------------ archive verification (G-A7r)

def verify_archives(cache: Path) -> dict:
    """Verify v1 counts + v2 input/fit artifact SHAs and live v2 reconstruction."""
    proto = load_protocol()
    v1cust = json.loads(V1_CUSTODIAN.read_text())
    v2cust = json.loads(V2_CUSTODIAN.read_text())
    v2fit = json.loads(V2_FIT.read_text())
    checks = {}
    checks["v1_custodian_protocol"] = (v1cust["protocol_sha256"] == v1.PROTOCOL["sha256"])
    checks["v2_custodian_protocol"] = (v2cust["protocol_sha256"] == v2.PROTOCOL["sha256"])
    checks["v2_custodian_v1_link"] = (
        v2cust["v1_custodian_sha256"] == sha256_file(V1_CUSTODIAN))
    checks["v2_fit_protocol"] = (v2fit["protocol_sha256"] == v2.PROTOCOL["sha256"])
    checks["v2_fit_custodian_link"] = (
        v2fit["custodian_sha256"] == sha256_file(V2_CUSTODIAN))
    v1_by_sub = {a["subject"]: a for a in v1cust["animals"]}
    v2_by_sub = {a["subject"]: a for a in v2cust["animals"]}
    fit_by_sub = {a["subject"]: a for a in v2fit["animals"]}
    animals = {}
    for subject in proto["cohort"]:
        a1 = v1_by_sub[subject]
        a2 = v2_by_sub[subject]
        fitrec = fit_by_sub[subject]
        rec = {"checks": {}, "files": {}}
        for slot in ("fit_counts", "eval_counts"):
            p1 = ROOT / a1["artifacts"][slot]["path"]
            p2 = ROOT / a2["artifacts"][slot]["path"]
            sh1 = sha256_file(p1)
            ok = (sh1 == a1["artifacts"][slot]["sha256"]
                  and sh1 == a2["artifacts"][slot]["sha256"]
                  and p2 == p1)
            rec["checks"][f"v1_{slot}_sha"] = bool(ok)
            rec["files"][slot] = {"path": str(p1.relative_to(ROOT)), "sha256": sh1}
        for slot in ("fit_inputs", "eval_inputs"):
            p = ROOT / a2["artifacts"][slot]["path"]
            sh = sha256_file(p)
            rec["checks"][f"v2_{slot}_sha"] = bool(sh == a2["artifacts"][slot]["sha256"])
            rec["files"][slot] = {"path": str(p.relative_to(ROOT)), "sha256": sh}
        pfit = ROOT / fitrec["fit_path"]
        shfit = sha256_file(pfit)
        rec["checks"]["v2_i1_fit_sha"] = bool(shfit == fitrec["fit_sha256"])
        rec["files"]["i1_fit"] = {"path": fitrec["fit_path"], "sha256": shfit}
        rec["checks"]["unit_count_match"] = bool(
            a1["n_units"] == a2["n_units"] == fitrec["n_units"])
        # live reconstruction from pinned sidecars (offline)
        tr = read_trials(open_sidecar(cache, animal_sidecar_pin(subject, "trial")))
        valid = complete_mask(tr)
        ev, stim_c, c_sorted, has_c = v2.trial_event_streams_v2(tr, valid)
        wheel_t = np.load(open_sidecar(cache, animal_sidecar_pin(subject, "wheel_t")), allow_pickle=False)
        wheel_x = np.load(open_sidecar(cache, animal_sidecar_pin(subject, "wheel_x")), allow_pickle=False)
        t0 = float(a2["t0"])
        edges = t0 + np.arange(TOT_BINS) * DT
        F_live, U_live = build_features(wheel_t, wheel_x, ev, stim_c, c_sorted, edges)
        F_fit_arch, _Uf, m_fit = load_inputs(ROOT / a2["artifacts"]["fit_inputs"]["path"])
        F_eval_arch, _Ue, m_eval = load_inputs(ROOT / a2["artifacts"]["eval_inputs"]["path"])
        meta_live = rollout_metadata(ev, stim_c, c_sorted, wheel_t, wheel_x, edges)
        rec["checks"]["live_fit_inputs_bitwise"] = bool(
            np.array_equal(F_live[:FIT_BINS], F_fit_arch))
        rec["checks"]["live_eval_inputs_bitwise"] = bool(
            np.array_equal(F_live[FIT_BINS:], F_eval_arch))
        rec["checks"]["live_meta_bitwise"] = bool(
            json.dumps(meta_live, sort_keys=True) == json.dumps(m_eval, sort_keys=True)
            and json.dumps(meta_live, sort_keys=True) == json.dumps(m_fit, sort_keys=True))
        rec["checks"]["live_u_bitwise"] = bool(
            np.array_equal(U_live[:FIT_BINS], _Uf)
            and np.array_equal(U_live[FIT_BINS:], _Ue))
        rec["all_pass"] = all(rec["checks"].values())
        animals[subject] = rec
    passed = all(checks.values()) and all(r["all_pass"] for r in animals.values())
    return {"pass": bool(passed), "checks": checks, "animals": animals,
            "description": "v1 counts + v2 inputs/fit SHA and live reconstruction"}


# ------------------------------------------------------------------ contexts

def load_context(subject: str, animal: dict, cache: Path) -> dict:
    key = subject
    if key in _CACHE:
        return _CACHE[key]
    tr = read_trials(open_sidecar(cache, animal_sidecar_pin(subject, "trial")))
    valid = complete_mask(tr)
    ev, stim_c, c_sorted, _has_c = v2.trial_event_streams_v2(tr, valid)
    wheel_t = np.load(open_sidecar(cache, animal_sidecar_pin(subject, "wheel_t")), allow_pickle=False)
    wheel_x = np.load(open_sidecar(cache, animal_sidecar_pin(subject, "wheel_x")), allow_pickle=False)
    F_fit, U_fit, meta_fit = load_inputs(ROOT / animal["artifacts"]["fit_inputs"]["path"])
    F_eval, U_eval, meta_eval = load_inputs(ROOT / animal["artifacts"]["eval_inputs"]["path"])
    require(np.array_equal(F_fit, F_fit) and len(meta_eval["origins"]) == N_ORIGINS,
            "eval rollout metadata origin count wrong")
    t0 = float(animal["t0"])
    edges = t0 + np.arange(TOT_BINS) * DT
    fit_counts = np.load(ROOT / animal["artifacts"]["fit_counts"]["path"])
    eval_counts = np.load(ROOT / animal["artifacts"]["eval_counts"]["path"])
    panel = json.loads((ROOT / animal["artifacts"]["fit_info_path"]).read_text()) if "fit_info_path" in animal["artifacts"] else None
    if panel is None:
        panel = json.loads((ROOT / f"artifacts/magi_hg/m7_v2/{subject}_i1_fit.json").read_text())
    pstats = compute_predictor_stats(t0, F_fit, tr)
    ctx = {
        "subject": subject, "animal": animal, "t0": t0, "tr": tr, "valid": valid,
        "ev": ev, "stim_c": stim_c, "c_sorted": c_sorted,
        "wheel_t": wheel_t, "wheel_x": wheel_x, "edges": edges,
        "F_fit": F_fit, "F_eval": F_eval, "meta": meta_eval,
        "fit_counts": fit_counts, "eval_counts": eval_counts, "panel": panel,
        "pstats": pstats,
    }
    _CACHE[key] = ctx
    return ctx


# ------------------------------------------------------------------ predictor statistics

def compute_predictor_stats(t0: float, F_fit: np.ndarray, tr: dict) -> dict:
    v = np.asarray(F_fit[:, 0], dtype=np.float64)
    num = float(np.dot(v[:-1], v[1:]))
    den = float(np.dot(v[:-1], v[:-1]))
    require(den > 0.0, "AR(1) speed variance is zero on the fit window")
    phi = num / den
    valid = complete_mask(tr)
    idx = np.where(valid)[0]
    order = idx[np.argsort(tr["intervals_0"][idx], kind="stable")]
    a0 = tr["intervals_0"][order]
    st = tr["stimOn_times"][order]
    go = tr["goCue_times"][order]
    fb = tr["feedback_times"][order]
    lo = float(t0)
    hi = float(t0 + FIT_BINS * DT)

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
        "ar_phi": float(phi),
        "ar_numerator": num,
        "ar_denominator": den,
        "ar_n_speed_pairs": int(len(v) - 1),
        "m_sg": m_sg, "m_gf": m_gf, "m_ft": m_ft, "m_ts": m_ts,
        "pair_counts": {"m_ts": n_ts, "m_sg": n_sg, "m_gf": n_gf, "m_ft": n_ft},
        "n_valid_complete_trials": int(valid.sum()),
    }


# ------------------------------------------------------------------ origin state & unified rollout

def build_origin_state(o: dict, F_row0: np.ndarray, wheel_t: np.ndarray,
                       wheel_x: np.ndarray) -> dict:
    ot = float(o["origin_time_s"])
    k = int(np.searchsorted(wheel_t, ot, side="left"))
    return {
        "origin_index": int(o["origin_index"]),
        "origin_bin": int(o["origin_bin"]),
        "origin_time_s": ot,
        "last_event_times": [float(x) for x in o["last_event_times"]],
        "frozen_wheel_speed_signed": float(o["frozen_wheel_speed_signed"]),
        "frozen_wheel_speed_abs": float(o["frozen_wheel_speed_abs"]),
        "frozen_signed_contrast": float(o["frozen_signed_contrast"]),
        "frozen_in_trial": float(o["frozen_in_trial"]),
        "frozen_wheel_row0": np.asarray(F_row0, dtype=np.float64).copy(),
        "wheel_t_hist": wheel_t[:k],
        "wheel_x_hist": wheel_x[:k],
    }


def origin_state_from_world(world: dict, ot: float, oi: int, obin: int) -> dict:
    lt = []
    for key in RECENCY_KEYS:
        arr = world["ev"][key]
        idx = int(np.searchsorted(arr, ot, side="left") - 1)
        lt.append(float(arr[idx]) if idx >= 0 else -np.inf)
    idx = int(np.searchsorted(world["stim_c"], ot, side="left") - 1)
    cs = float(world["c_sorted"][idx]) if idx >= 0 else 0.0
    speed = float(_disp(world["wheel_t"], world["wheel_x"], np.array([ot]), DT)[0]) / DT
    k = int(np.searchsorted(world["wheel_t"], ot, side="left"))
    stim_delta = min(ot - lt[0], FEATURE_CAP_S) if np.isfinite(lt[0]) else FEATURE_CAP_S
    return {
        "origin_index": oi, "origin_bin": obin, "origin_time_s": float(ot),
        "last_event_times": lt,
        "frozen_wheel_speed_signed": speed,
        "frozen_wheel_speed_abs": abs(speed),
        "frozen_signed_contrast": cs,
        "frozen_in_trial": 1.0 if stim_delta < IN_TRIAL_WINDOW_S else 0.0,
        "frozen_wheel_row0": None,
        "wheel_t_hist": world["wheel_t"][:k],
        "wheel_x_hist": world["wheel_x"][:k],
    }


def _origin_in_trial(origin_state: dict) -> bool:
    last_stim = origin_state["last_event_times"][0]
    ot = origin_state["origin_time_s"]
    delta = min(ot - last_stim, FEATURE_CAP_S) if np.isfinite(last_stim) else FEATURE_CAP_S
    return bool(delta < IN_TRIAL_WINDOW_S)


def _ar_wheel_rows(origin_state: dict, phi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return speed_signed, speed_abs, and 5 displacement/abs vectors (cols 7..11)."""
    ot = origin_state["origin_time_s"]
    hist_t = origin_state["wheel_t_hist"]
    hist_x = origin_state["wheel_x_hist"]
    max_w = WHEEL_ABS_MAX_BINS
    ks = np.arange(-max_w, 0, dtype=np.float64)
    past_x = _asof_positions(hist_t, hist_x, ot + ks * DT)
    x0 = float(_asof_positions(hist_t, hist_x, np.array([ot]))[0])
    v0 = float(origin_state["frozen_wheel_speed_signed"])
    H = HORIZON_BINS
    xhat = np.empty(H, dtype=np.float64)
    xhat[0] = x0
    power = phi
    for h in range(1, H):
        xhat[h] = xhat[h - 1] + DT * power * v0
        power *= phi
    xnow = xhat.copy()
    xprev = np.empty(H, dtype=np.float64)
    xprev[0] = past_x[-1]
    xprev[1:] = xhat[:-1]
    speed = (xnow - xprev) / DT
    hh = np.arange(H)
    disps = []
    for wbins in (5, 20, 40):
        idx = hh - wbins
        neg = idx < 0
        xpast = np.empty(H, dtype=np.float64)
        xpast[~neg] = xhat[idx[~neg]]
        xpast[neg] = past_x[np.clip(idx[neg] + max_w, 0, max_w - 1)]
        d = xnow - xpast
        disps.append(d)
    d025, d1, d2 = disps
    return speed, np.abs(speed), d025, d1, d2


def strategy_rollout(origin_state: dict, trajectory: dict,
                     horizon_bins: int = HORIZON_BINS) -> np.ndarray:
    """Unified 13-channel horizon rollout constructor (20 bins at/after the origin)."""
    require(horizon_bins == HORIZON_BINS, "horizon_bins is frozen at 20")
    if trajectory.get("wheel_mode") == "direct":
        rows = np.asarray(trajectory["direct_rows"], dtype=np.float64)
        require(rows.shape == (horizon_bins, len(F_CHANNELS)), "direct_rows shape wrong")
        return rows.copy()
    ot = float(origin_state["origin_time_s"])
    hs = np.arange(horizon_bins) * DT
    taus = ot + hs
    F = np.zeros((horizon_bins, len(F_CHANNELS)), dtype=np.float64)
    lt = origin_state["last_event_times"]
    key_col = {"stimOn_times": 2, "feedback_times": 3, "goCue_times": 12, "intervals_0": 6}
    events = trajectory.get("events", {}) or {}
    stim_delta = None
    for ki, key in enumerate(RECENCY_KEYS):
        last_origin = float(lt[ki])
        fut = events.get(key)
        if fut is not None and len(fut) > 0:
            fut = np.asarray(fut, dtype=np.float64)
            idx = np.searchsorted(fut, taus, side="left") - 1
            last_fut = np.where(idx >= 0, fut[np.clip(idx, 0, None)], -np.inf)
            last = np.maximum(last_origin, last_fut)
            delta = np.where(np.isfinite(last), taus - last, FEATURE_CAP_S)
            delta = np.minimum(delta, FEATURE_CAP_S)
        else:
            if np.isfinite(last_origin):
                delta = np.minimum(taus - last_origin, FEATURE_CAP_S)
            else:
                delta = np.full(horizon_bins, FEATURE_CAP_S, dtype=np.float64)
        F[:, key_col[key]] = _phi(delta)
        if key == "stimOn_times":
            stim_delta = delta
    F[:, 5] = (stim_delta < IN_TRIAL_WINDOW_S).astype(np.float64)
    if trajectory.get("contrast_mode", "frozen") == "frozen":
        F[:, 4] = float(origin_state["frozen_signed_contrast"])
    else:
        st_t = np.asarray(trajectory.get("stim_times", np.empty(0)), dtype=np.float64)
        st_c = np.asarray(trajectory.get("stim_contrasts", np.empty(0)), dtype=np.float64)
        if len(st_t) > 0:
            idx = np.searchsorted(st_t, taus, side="left") - 1
            vals = np.where(idx >= 0, st_c[np.clip(idx, 0, None)],
                            float(origin_state["frozen_signed_contrast"]))
            F[:, 4] = vals
        else:
            F[:, 4] = float(origin_state["frozen_signed_contrast"])
    wm = trajectory.get("wheel_mode", "frozen")
    if wm == "frozen":
        F[:, 0] = float(origin_state["frozen_wheel_speed_signed"])
        F[:, 1] = float(origin_state["frozen_wheel_speed_abs"])
        row0 = origin_state["frozen_wheel_row0"]
        require(row0 is not None, "frozen wheel mode requires origin row0")
        F[:, 7:12] = row0[7:12]
    elif wm == "ar":
        speed, speed_abs, d025, d1, d2 = _ar_wheel_rows(origin_state, float(trajectory["phi"]))
        F[:, 0] = speed
        F[:, 1] = speed_abs
        F[:, 7] = d025
        F[:, 8] = np.abs(d025)
        F[:, 9] = d1
        F[:, 10] = np.abs(d1)
        F[:, 11] = d2
    else:
        raise ValueError(f"unknown wheel_mode {wm}")
    return F


# ------------------------------------------------------------------ event predictors

def _make_empty_events():
    return {key: np.empty(0, dtype=np.float64) for key in RECENCY_KEYS}


def predict_u1_trajectory(origin_state: dict, pstats: dict, horizon_end: float) -> dict:
    """Causal U1 predictor: AR(1) wheel + median-chain events + zero new-trial contrast.

    Reads only origin_state (strictly past real state) and fit-window predictor statistics.
    """
    ot = float(origin_state["origin_time_s"])
    lt = origin_state["last_event_times"]
    m_sg, m_gf, m_ft, m_ts = (pstats["m_sg"], pstats["m_gf"], pstats["m_ft"], pstats["m_ts"])
    streams = {key: [] for key in RECENCY_KEYS}
    stim_times = []
    stim_contrasts = []

    def add(key, t):
        if np.isfinite(t) and ot < t < horizon_end:
            streams[key].append(float(t))

    if _origin_in_trial(origin_state):
        anchor_stim = float(lt[0])
        go = anchor_stim + m_sg
        fb = go + m_gf
        ts = fb + m_ft
        add("goCue_times", go)
        add("feedback_times", fb)
        add("intervals_0", ts)
        anchor_ts = ts
    else:
        anchor_ts = float(lt[3])
    if np.isfinite(anchor_ts):
        for _ in range(MAX_PREDICTED_TRIALS):
            stim = anchor_ts + m_ts
            go = stim + m_sg
            fb = go + m_gf
            ts = fb + m_ft
            if np.isfinite(stim) and ot < stim < horizon_end:
                stim_times.append(float(stim))
                stim_contrasts.append(0.0)
                streams["stimOn_times"].append(float(stim))
            add("goCue_times", go)
            add("feedback_times", fb)
            add("intervals_0", ts)
            anchor_ts = ts
    ev_arr = {key: np.sort(np.asarray(streams[key], dtype=np.float64)) for key in RECENCY_KEYS}
    if stim_times:
        order = np.argsort(np.asarray(stim_times), kind="stable")
        st_arr = np.asarray(stim_times, dtype=np.float64)[order]
        sc_arr = np.asarray(stim_contrasts, dtype=np.float64)[order]
    else:
        st_arr = np.empty(0, dtype=np.float64)
        sc_arr = np.empty(0, dtype=np.float64)
    return {
        "kind": "U1", "wheel_mode": "ar", "phi": float(pstats["ar_phi"]),
        "events": ev_arr, "stim_times": st_arr, "stim_contrasts": sc_arr,
        "contrast_mode": "events",
    }


def predict_u2_trajectory(origin_state: dict, pstats: dict, stim_c: np.ndarray,
                          c_sorted: np.ndarray, horizon_end: float) -> dict:
    """U2: real future script stimulus times/contrast; behavior chain anchored at real stimOn.

    Behavior anchors: ongoing real last stimOn (if in_trial) + all real future stimOn in
    [origin_time, horizon_end).  Predicted behavior events <= origin are dropped.
    """
    ot = float(origin_state["origin_time_s"])
    m_sg, m_gf, m_ft = (pstats["m_sg"], pstats["m_gf"], pstats["m_ft"])
    mask = (stim_c >= ot) & (stim_c < horizon_end)
    fut_t = np.asarray(stim_c[mask], dtype=np.float64)
    fut_c = np.asarray(c_sorted[mask], dtype=np.float64)
    streams = {key: [] for key in RECENCY_KEYS}
    streams["stimOn_times"] = [float(x) for x in fut_t]

    def add(key, t):
        if np.isfinite(t) and ot < t < horizon_end:
            streams[key].append(float(t))

    anchors = []
    if _origin_in_trial(origin_state):
        anchors.append(float(origin_state["last_event_times"][0]))
    anchors.extend(float(x) for x in fut_t)
    for anchor in anchors:
        go = anchor + m_sg
        fb = go + m_gf
        ts = fb + m_ft
        add("goCue_times", go)
        add("feedback_times", fb)
        add("intervals_0", ts)
    ev_arr = {key: np.sort(np.asarray(streams[key], dtype=np.float64)) for key in RECENCY_KEYS}
    return {
        "kind": "U2", "wheel_mode": "ar", "phi": float(pstats["ar_phi"]),
        "events": ev_arr, "stim_times": fut_t, "stim_contrasts": fut_c,
        "contrast_mode": "events",
    }


# ------------------------------------------------------------------ rollouts build

def compute_animal_rollouts(ctx: dict) -> dict:
    F_eval = ctx["F_eval"]
    meta = ctx["meta"]
    pstats = ctx["pstats"]
    wheel_t, wheel_x = ctx["wheel_t"], ctx["wheel_x"]
    rows = np.zeros((len(STRATEGIES), N_ORIGINS, HORIZON_BINS, len(F_CHANNELS)), dtype=np.float64)
    u0_max_diff = 0.0
    u0_bitwise = True
    for oi, o in enumerate(meta["origins"]):
        require(int(o["origin_index"]) == oi, "origin_index ordering drift")
        obin_rel = int(o["origin_bin"]) - FIT_BINS
        row0 = F_eval[obin_rel].copy()
        os_state = build_origin_state(o, row0, wheel_t, wheel_x)
        # U0
        traj0 = {
            "kind": "U0", "wheel_mode": "frozen", "events": _make_empty_events(),
            "stim_times": np.empty(0, dtype=np.float64),
            "stim_contrasts": np.empty(0, dtype=np.float64), "contrast_mode": "frozen",
        }
        r0 = strategy_rollout(os_state, traj0)
        r0_ref = rollout_rows(o, row0, HORIZON_BINS)
        diff = float(np.max(np.abs(r0 - r0_ref)))
        if diff > u0_max_diff:
            u0_max_diff = diff
        if not np.array_equal(r0, r0_ref):
            u0_bitwise = False
        rows[0, oi] = r0
        # U1
        end = float(o["origin_time_s"]) + HORIZON_BINS * DT
        t1 = predict_u1_trajectory(os_state, pstats, end)
        rows[1, oi] = strategy_rollout(os_state, t1)
        # U2
        t2 = predict_u2_trajectory(os_state, pstats, ctx["stim_c"], ctx["c_sorted"], end)
        rows[2, oi] = strategy_rollout(os_state, t2)
        # U3 direct archived true-as-of rows
        t3 = {"kind": "U3", "wheel_mode": "direct",
              "direct_rows": F_eval[obin_rel:obin_rel + HORIZON_BINS].copy()}
        rows[3, oi] = strategy_rollout(os_state, t3)
    return {"rows": rows, "u0_max_abs_diff": u0_max_diff, "u0_bitwise": bool(u0_bitwise)}


def _summary_stats(rows: np.ndarray) -> dict:
    out = {}
    for si, s in enumerate(STRATEGIES):
        chans = {}
        for ci, ch in enumerate(F_CHANNELS):
            x = rows[si, :, :, ci]
            chans[ch] = {
                "mean": float(np.mean(x)),
                "std": float(np.std(x)),
                "min": float(np.min(x)),
                "max": float(np.max(x)),
            }
        out[s] = chans
    return out


def build_rollout_artifacts(ctx: dict, res: dict | None = None) -> dict:
    subject = ctx["subject"]
    if res is None:
        res = compute_animal_rollouts(ctx)
    ART.mkdir(parents=True, exist_ok=True)
    rows = res["rows"]
    npz_path = ART / f"{subject}_forecast_rollouts.npz"
    origin_bins = np.array([int(o["origin_bin"]) for o in ctx["meta"]["origins"]])
    origin_times = np.array([float(o["origin_time_s"]) for o in ctx["meta"]["origins"]])
    np.savez(
        npz_path,
        rows=rows,
        strategies=np.array(STRATEGIES),
        channels=np.array(F_CHANNELS),
        origin_bins=origin_bins,
        origin_times=origin_times,
    )
    pred_blob = {
        "schema": "magi_hg.m7.forecast.predictor.v1",
        "protocol_sha256": PROTOCOL["sha256"],
        "subject": subject,
        "t0": ctx["t0"],
        **ctx["pstats"],
        "statistics_source": "fit window [t0, t0+110) only; phi from v2 fit_inputs F[:,0] OLS; medians from fit-window complete trials",
    }
    pred_path = ART / f"{subject}_forecast_predictor.json"
    pred_path.write_text(json.dumps(pred_blob, indent=1, sort_keys=True) + "\n")
    summary = {
        "schema": "magi_hg.m7.forecast.summary.v1",
        "protocol_sha256": PROTOCOL["sha256"],
        "subject": subject,
        "rollout_npz": str(npz_path.relative_to(ROOT)),
        "rollout_npz_sha256": sha256_file(npz_path),
        "predictor_json": str(pred_path.relative_to(ROOT)),
        "predictor_json_sha256": sha256_file(pred_path),
        "u0_max_abs_diff_vs_frozen_rollout_rows": res["u0_max_abs_diff"],
        "u0_bitwise_equal": res["u0_bitwise"],
        "summary": _summary_stats(rows),
    }
    sum_path = ART / f"{subject}_forecast_summary.json"
    sum_path.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    return {"npz_path": npz_path, "summary_path": sum_path, "predictor_path": pred_path,
            "summary": summary}


def load_animal_rollout_artifacts(subject: str) -> np.ndarray:
    z = np.load(ART / f"{subject}_forecast_rollouts.npz")
    return z["rows"]


# ------------------------------------------------------------------ G-C causality helpers

def _truncate_world(ev: dict, stim_c: np.ndarray, c_sorted: np.ndarray,
                    wheel_t: np.ndarray, wheel_x: np.ndarray, ot: float,
                    keep_script_stim: bool = False) -> dict:
    k = int(np.searchsorted(wheel_t, ot, side="left"))
    wt = wheel_t[:k]
    wx = wheel_x[:k]
    ev2 = {}
    for key, arr in ev.items():
        if keep_script_stim and key == "stimOn_times":
            ev2[key] = arr.copy()
        else:
            ev2[key] = arr[arr < ot]
    if keep_script_stim:
        sc = stim_c.copy()
        cs = c_sorted.copy()
    else:
        keep = stim_c < ot
        sc = stim_c[keep]
        cs = c_sorted[keep]
    return {"ev": ev2, "stim_c": sc, "c_sorted": cs, "wheel_t": wt, "wheel_x": wx}


def _mutate_future_world(ev: dict, stim_c: np.ndarray, c_sorted: np.ndarray,
                         wheel_t: np.ndarray, wheel_x: np.ndarray, ot: float,
                         rng: np.random.Generator, keep_script_stim: bool = False) -> dict:
    wt = wheel_t.copy()
    wx = wheel_x.copy()
    m = wt >= ot
    n_wheel_mut = int(m.sum())
    if n_wheel_mut > 0:
        vals = wx[m].copy()
        perm = rng.permutation(n_wheel_mut)
        wx[m] = vals[perm] + rng.normal(0.0, 1.0, size=n_wheel_mut)
    ev2 = {}
    n_ev_mut = 0
    for key, arr in ev.items():
        if keep_script_stim and key == "stimOn_times":
            ev2[key] = arr.copy()
            continue
        a = arr.copy()
        mm = a >= ot
        cnt = int(mm.sum())
        if cnt > 0:
            vals = a[mm].copy()
            if cnt > 1:
                vals = vals[rng.permutation(cnt)]
            else:
                vals = vals + 0.25
            a[mm] = vals
            a = np.sort(a)
            n_ev_mut += cnt
        ev2[key] = a
    sc = stim_c.copy()
    cs = c_sorted.copy()
    if not keep_script_stim:
        mm = sc >= ot
        cnt = int(mm.sum())
        if cnt > 0:
            sf = sc[mm].copy()
            cf = cs[mm].copy()
            perm = rng.permutation(cnt)
            sf = np.maximum(sf[perm] + rng.normal(0.0, 0.1, size=cnt), ot)
            cf = cf[perm]
            order = np.argsort(sf, kind="stable")
            sc[mm] = sf[order]
            cs[mm] = cf[order]
            n_ev_mut += cnt
    return {"ev": ev2, "stim_c": sc, "c_sorted": cs, "wheel_t": wt, "wheel_x": wx,
            "n_wheel_mut": n_wheel_mut, "n_event_mut": n_ev_mut}


def gate_c_animal(ctx: dict) -> dict:
    subject = ctx["subject"]
    ev, stim_c, c_sorted = ctx["ev"], ctx["stim_c"], ctx["c_sorted"]
    wheel_t, wheel_x = ctx["wheel_t"], ctx["wheel_x"]
    pstats = ctx["pstats"]
    F_eval = ctx["F_eval"]
    meta = ctx["meta"]
    out = {
        "U1_trunc_max_abs_diff": 0.0, "U1_shuffle_max_abs_diff": 0.0,
        "U2_trunc_max_abs_diff": 0.0, "U2_shuffle_max_abs_diff": 0.0,
        "live_vs_archived_U1_max_abs_diff": 0.0,
        "live_vs_archived_U2_max_abs_diff": 0.0,
        "min_future_wheel_mutated": 10**9, "max_future_wheel_mutated": 0,
        "min_future_events_mutated": 10**9, "max_future_events_mutated": 0,
        "n_origins_checked": 0, "bitwise_all": True,
    }
    for oi, o in enumerate(meta["origins"]):
        ot = float(o["origin_time_s"])
        end = ot + HORIZON_BINS * DT
        obin_rel = int(o["origin_bin"]) - FIT_BINS
        row0 = F_eval[obin_rel].copy()
        os_arch = build_origin_state(o, row0, wheel_t, wheel_x)
        os_live = origin_state_from_world(
            {"ev": ev, "stim_c": stim_c, "c_sorted": c_sorted,
             "wheel_t": wheel_t, "wheel_x": wheel_x}, ot, oi, int(o["origin_bin"]))
        # archived-vs-live trajectory equality (U1/U2)
        t1_live = predict_u1_trajectory(os_live, pstats, end)
        U1_live = strategy_rollout(os_live, t1_live)
        t1_arch = predict_u1_trajectory(os_arch, pstats, end)
        U1_arch = strategy_rollout(os_arch, t1_arch)
        out["live_vs_archived_U1_max_abs_diff"] = max(
            out["live_vs_archived_U1_max_abs_diff"], float(np.max(np.abs(U1_live - U1_arch))))
        t2_live = predict_u2_trajectory(os_live, pstats, stim_c, c_sorted, end)
        U2_live = strategy_rollout(os_live, t2_live)
        t2_arch = predict_u2_trajectory(os_arch, pstats, stim_c, c_sorted, end)
        U2_arch = strategy_rollout(os_arch, t2_arch)
        out["live_vs_archived_U2_max_abs_diff"] = max(
            out["live_vs_archived_U2_max_abs_diff"], float(np.max(np.abs(U2_live - U2_arch))))

        # --- U1: truncate / shuffle ALL future real inputs
        wt = _truncate_world(ev, stim_c, c_sorted, wheel_t, wheel_x, ot, keep_script_stim=False)
        os_t = origin_state_from_world(wt, ot, oi, int(o["origin_bin"]))
        U1_t = strategy_rollout(os_t, predict_u1_trajectory(os_t, pstats, end))
        d1t = float(np.max(np.abs(U1_t - U1_live)))
        out["U1_trunc_max_abs_diff"] = max(out["U1_trunc_max_abs_diff"], d1t)
        rng = np.random.default_rng(20261230 + oi)
        wm = _mutate_future_world(ev, stim_c, c_sorted, wheel_t, wheel_x, ot, rng,
                                  keep_script_stim=False)
        out["min_future_wheel_mutated"] = min(out["min_future_wheel_mutated"], wm["n_wheel_mut"])
        out["max_future_wheel_mutated"] = max(out["max_future_wheel_mutated"], wm["n_wheel_mut"])
        out["min_future_events_mutated"] = min(out["min_future_events_mutated"], wm["n_event_mut"])
        out["max_future_events_mutated"] = max(out["max_future_events_mutated"], wm["n_event_mut"])
        ws = origin_state_from_world(wm, ot, oi, int(o["origin_bin"]))
        U1_s = strategy_rollout(ws, predict_u1_trajectory(ws, pstats, end))
        d1s = float(np.max(np.abs(U1_s - U1_live)))
        out["U1_shuffle_max_abs_diff"] = max(out["U1_shuffle_max_abs_diff"], d1s)

        # --- U2: keep real future stimulus script fixed; truncate/shuffle behavior + wheel
        wt2 = _truncate_world(ev, stim_c, c_sorted, wheel_t, wheel_x, ot, keep_script_stim=True)
        os_2t = origin_state_from_world(wt2, ot, oi, int(o["origin_bin"]))
        U2_t = strategy_rollout(os_2t, predict_u2_trajectory(os_2t, pstats, stim_c, c_sorted, end))
        d2t = float(np.max(np.abs(U2_t - U2_live)))
        out["U2_trunc_max_abs_diff"] = max(out["U2_trunc_max_abs_diff"], d2t)
        rng2 = np.random.default_rng(20261330 + oi)
        wm2 = _mutate_future_world(ev, stim_c, c_sorted, wheel_t, wheel_x, ot, rng2,
                                   keep_script_stim=True)
        os_2s = origin_state_from_world(wm2, ot, oi, int(o["origin_bin"]))
        U2_s = strategy_rollout(os_2s, predict_u2_trajectory(os_2s, pstats, stim_c, c_sorted, end))
        d2s = float(np.max(np.abs(U2_s - U2_live)))
        out["U2_shuffle_max_abs_diff"] = max(out["U2_shuffle_max_abs_diff"], d2s)
        out["n_origins_checked"] += 1
    maxdiff = max(out["U1_trunc_max_abs_diff"], out["U1_shuffle_max_abs_diff"],
                  out["U2_trunc_max_abs_diff"], out["U2_shuffle_max_abs_diff"],
                  out["live_vs_archived_U1_max_abs_diff"],
                  out["live_vs_archived_U2_max_abs_diff"])
    out["bitwise_all"] = bool(maxdiff == 0.0)
    out["max_abs_diff"] = float(maxdiff)
    return out


# ------------------------------------------------------------------ scoring

def score_strategy_set(panel: dict, eval_counts: np.ndarray, meta: dict,
                       rows_by_strategy: dict[str, np.ndarray]) -> dict:
    """Isomorphic to v1 score_e_input for multiple strategies; exact frozen NLL."""
    mu_z = np.array(panel["standardize_mean"])
    sd_z = np.array(panel["standardize_std"])
    i0_mean = np.array(panel["i0_mean_counts_per_bin"])
    n_units = eval_counts.shape[1]
    strats = list(rows_by_strategy.keys())
    nll1_sum = {s: 0.0 for s in strats}
    nll0_sum = 0.0
    n_obs = 0
    require(len(panel["units"]) == n_units, "panel units != eval_counts columns")
    for oi, origin in enumerate(meta["origins"]):
        obin_rel = int(origin["origin_bin"]) - FIT_BINS
        yrows = eval_counts[obin_rel:obin_rel + HORIZON_BINS]
        require(yrows.shape[0] == HORIZON_BINS, "horizon rows out of range")
        Zs = {}
        for s in strats:
            fro = rows_by_strategy[s][oi]
            require(fro.shape == (HORIZON_BINS, len(F_CHANNELS)), "rollout rows shape wrong")
            Zs[s] = (fro - mu_z) / sd_z
        for j in range(n_units):
            beta = np.array(panel["units"][j]["beta"])
            y = yrows[:, j].astype(np.float64)
            nll0_sum += float(poisson_nll(np.full(HORIZON_BINS, i0_mean[j]), y).sum())
            for s in strats:
                rate = glm_rates(Zs[s], beta)
                nll1_sum[s] += float(poisson_nll(rate, y).sum())
            n_obs += HORIZON_BINS
    r_i0 = nll0_sum / n_obs
    out = {"n_units": int(n_units), "n_scored_bins": int(n_obs),
           "R_I0": float(r_i0), "R": {}, "E_input": {}}
    for s in strats:
        r = nll1_sum[s] / n_obs
        out["R"][s] = float(r)
        out["E_input"][s] = float(r - r_i0)
    return out


def wilcoxon_row(diffs: list[float]) -> dict:
    import scipy.stats as sst
    arr = np.asarray(diffs, dtype=np.float64)
    row = {
        "n": int(len(arr)), "diffs": [float(x) for x in arr],
        "mean": float(np.mean(arr)), "median": float(np.median(arr)),
        "negative_count": int((arr < 0).sum()), "positive_count": int((arr > 0).sum()),
        "zero_count": int((arr == 0).sum()),
    }
    for name, alt in (("two_sided_p", "two-sided"), ("less_p", "less"), ("greater_p", "greater")):
        try:
            row[name] = float(sst.wilcoxon(arr, alternative=alt, method="exact").pvalue)
        except Exception as exc:  # e.g. all-zero differences
            row[name] = None
            row[f"{name}_error"] = str(exc)
    return row


def build_score_document(cache: Path) -> dict:
    proto = load_protocol()
    v2score = json.loads(V2_SCORE.read_text())
    v2_by_sub = {a["subject"]: a for a in v2score["animals"]}
    animals = []
    for subject in proto["cohort"]:
        animal = next(a for a in json.loads(V2_CUSTODIAN.read_text())["animals"]
                      if a["subject"] == subject)
        ctx = load_context(subject, animal, cache)
        rows = load_animal_rollout_artifacts(subject)
        rows_by = {s: rows[i] for i, s in enumerate(STRATEGIES)}
        sc = score_strategy_set(ctx["panel"], ctx["eval_counts"], ctx["meta"], rows_by)
        R = sc["R"]
        EI = sc["E_input"]
        numer = float(R["U1"] - R["U3"])
        denom = float(R["U0"] - R["U3"])
        if abs(denom) < F_LOSS_DENOM_MIN:
            fl_status = "undefined_near_zero_denominator"
            fl_value = None
        else:
            fl_status = "defined"
            fl_value = float(numer / denom)
        v2ref = v2_by_sub[subject]
        row = {
            "subject": subject,
            "n_units": sc["n_units"],
            "n_scored_bins": sc["n_scored_bins"],
            "R_I0": sc["R_I0"],
            "R": R,
            "E_input": EI,
            "B_causal_E_input_U1": EI["U1"],
            "B_oracle_E_input_U3": EI["U3"],
            "ladder": {
                "U1_minus_U0": float(R["U1"] - R["U0"]),
                "U2_minus_U1": float(R["U2"] - R["U1"]),
                "U3_minus_U2": float(R["U3"] - R["U2"]),
            },
            "E_input_ladder": {
                "U1_minus_U0": float(EI["U1"] - EI["U0"]),
                "U2_minus_U1": float(EI["U2"] - EI["U1"]),
                "U3_minus_U2": float(EI["U3"] - EI["U2"]),
            },
            "F_loss": {
                "formula": "(R(U1)-R(U3)) / (R(U0)-R(U3))",
                "numerator_R_U1_minus_R_U3": numer,
                "denominator_R_U0_minus_R_U3": denom,
                "abs_denominator": abs(denom),
                "denominator_abs_min": F_LOSS_DENOM_MIN,
                "status": fl_status,
                "value": fl_value,
            },
            "v2_reference": {
                "E_input": float(v2ref["E_input"]),
                "nll_i1_mean_per_bin": float(v2ref["nll_i1_mean_per_bin"]),
                "U0_R_minus_v2_R": float(R["U0"] - float(v2ref["nll_i1_mean_per_bin"])),
                "U0_E_input_minus_v2_E": float(EI["U0"] - float(v2ref["E_input"])),
            },
        }
        animals.append(row)
        print(f"[score] {subject}: R_I0 {sc['R_I0']:.5f} R U0..U3 "
              f"{R['U0']:.5f} {R['U1']:.5f} {R['U2']:.5f} {R['U3']:.5f} "
              f"E {EI['U1']:+.5f} F_loss {fl_value}", flush=True)

    # cohort summaries
    def values(s):
        return [a["E_input"][s] for a in animals]

    cohort = {
        "E_input": {},
        "ladder": {},
        "F_loss": {},
        "wilcoxon": [],
    }
    for s in STRATEGIES:
        vals = values(s)
        cohort["E_input"][s] = {
            "values": vals, "mean": float(np.mean(vals)), "median": float(np.median(vals)),
            "negative_count": int(sum(1 for x in vals if x < 0)),
        }
    for name, key in (("U1_minus_U0", "U1_minus_U0"), ("U2_minus_U1", "U2_minus_U1"),
                      ("U3_minus_U2", "U3_minus_U2")):
        vals = [a["ladder"][key] for a in animals]
        cohort["ladder"][name] = {
            "values": vals, "mean": float(np.mean(vals)), "median": float(np.median(vals)),
            "negative_count": int(sum(1 for x in vals if x < 0)),
        }
    defined = [a for a in animals if a["F_loss"]["status"] == "defined"]
    excluded = [a["subject"] for a in animals if a["F_loss"]["status"] != "defined"]
    fl_vals = [a["F_loss"]["value"] for a in defined]
    cohort["F_loss"] = {
        "defined_subjects": [a["subject"] for a in defined],
        "excluded_subjects": excluded,
        "n_defined": len(defined),
        "values_defined": fl_vals,
        "median_defined": float(np.median(fl_vals)) if fl_vals else None,
        "mean_defined": float(np.mean(fl_vals)) if fl_vals else None,
        "rule": "near-zero denominator (<1e-6 nats/bin) per-animal undefined; not aggregated/imputed",
    }
    pair_defs = [("U1", "U0"), ("U3", "U0"), ("U2", "U1"), ("U3", "U2")]
    R_by_sub = {a["subject"]: a["R"] for a in animals}
    for a_key, b_key in pair_defs:
        diffs = [R_by_sub[a["subject"]][a_key] - R_by_sub[a["subject"]][b_key] for a in animals]
        wrow = wilcoxon_row(diffs)
        wrow["pair"] = ["U1_minus_U0" if (a_key, b_key) == ("U1", "U0") else
                        "U3_minus_U0" if (a_key, b_key) == ("U3", "U0") else
                        "U2_minus_U1" if (a_key, b_key) == ("U2", "U1") else "U3_minus_U2"]
        wrow["strategies"] = [a_key, b_key]
        wrow["difference"] = f"R({a_key})-R({b_key})"
        cohort["wilcoxon"].append(wrow)
    return {
        "schema": "magi_hg.m7.forecast.score.v1",
        "protocol_sha256": PROTOCOL["sha256"],
        "scored_at_utc": datetime.now(timezone.utc).isoformat(),
        "scored": False,
        "promotion": "none",
        "endpoint_definitions": {
            "R_s": "mean per-bin exact Poisson NLL of frozen v2 I1 panel under strategy s",
            "E_input_s": "R(s)-R(I0)",
            "B_causal": "E_input(U1)",
            "B_oracle": "E_input(U3)",
            "F_loss": "(R(U1)-R(U3))/(R(U0)-R(U3))",
            "ladder": "U1-U0 causal forecast gain, U2-U1 known script stimulus value, U3-U2 behavior realization value (R differences; negative favors first)",
        },
        "animals": animals,
        "cohort": cohort,
    }


# ------------------------------------------------------------------ placebo (G-PLA)

def placebo_for_animal(subject: str, cache: Path) -> dict:
    proto = load_protocol()
    v2cust = json.loads(V2_CUSTODIAN.read_text())
    animal = next(a for a in v2cust["animals"] if a["subject"] == subject)
    ctx = load_context(subject, animal, cache)
    F_live, _U = build_features(ctx["wheel_t"], ctx["wheel_x"], ctx["ev"],
                                ctx["stim_c"], ctx["c_sorted"], ctx["edges"])
    require(np.array_equal(F_live[:FIT_BINS], ctx["F_fit"])
            and np.array_equal(F_live[FIT_BINS:], ctx["F_eval"]),
            "live F disagrees with archived F during placebo prep")
    t0 = ctx["t0"]
    meta = ctx["meta"]
    seeds = []
    for seed in proto["placebo"]["seeds"]:
        rng = np.random.default_rng(int(seed))
        shift_bins = int(rng.integers(400, 3200))
        shift = float(shift_bins * DT)
        require(20.0 <= shift < 160.0, "placebo shift out of range")
        ev2, sc2, cs2 = v2.circular_shift_events(ctx["ev"], ctx["stim_c"], ctx["c_sorted"], t0, shift)
        Fp = v2.build_placebo_features(F_live, ev2, sc2, cs2, ctx["wheel_t"], ctx["wheel_x"],
                                       ctx["edges"], shift_bins)
        panel_p = fit_glm_panel(Fp[:FIT_BINS], ctx["fit_counts"], animal["unit_ids"])
        # oracle U3 rollout rows on shifted composite feature matrix
        rows_u3 = np.zeros((N_ORIGINS, HORIZON_BINS, len(F_CHANNELS)), dtype=np.float64)
        Fp_eval = Fp[FIT_BINS:]
        for oi, o in enumerate(meta["origins"]):
            obin_rel = int(o["origin_bin"]) - FIT_BINS
            rows_u3[oi] = Fp_eval[obin_rel:obin_rel + HORIZON_BINS]
        sc = score_strategy_set(panel_p, ctx["eval_counts"], meta, {"U3": rows_u3})
        e_val = sc["E_input"]["U3"]
        row = {
            "seed": int(seed), "shift_bins": shift_bins, "shift_s": round(shift, 4),
            "R_I0": sc["R_I0"], "R_U3": sc["R"]["U3"], "E_input_U3": e_val,
            "pass": bool(e_val >= PLACEBO_THRESHOLD),
        }
        seeds.append(row)
        print(f"[placebo] {subject} seed {seed} shift {shift:.2f}s E_input_U3 {e_val:+.5f} "
              f"pass={row['pass']}", flush=True)
    vals = [s["E_input_U3"] for s in seeds]
    return {"seeds": seeds, "placebo_pass": all(s["pass"] for s in seeds),
            "min_E_input_U3": float(min(vals)), "max_E_input_U3": float(max(vals))}


# ------------------------------------------------------------------ G-SIM synthetic sanity

def run_gate_sim(cache: Path) -> dict:
    proto = load_protocol()
    v2cust = json.loads(V2_CUSTODIAN.read_text())
    animal = next(a for a in v2cust["animals"] if a["subject"] == SIM_ANIMAL)
    ctx = load_context(SIM_ANIMAL, animal, cache)
    panel = ctx["panel"]
    fit_counts = ctx["fit_counts"]
    units = panel["units"]
    totals = fit_counts.sum(axis=0)
    order = np.argsort(totals, kind="stable")
    rank = len(totals) // 2
    unit_idx = int(order[rank])
    beta_true = np.asarray(units[unit_idx]["beta"], dtype=np.float64)
    mu_z = np.array(panel["standardize_mean"])
    sd_z = np.array(panel["standardize_std"])
    F_full = np.vstack([ctx["F_fit"], ctx["F_eval"]])
    Z_full = (F_full - mu_z) / sd_z
    mu_true = glm_rates(Z_full, beta_true)
    n_units_sim = len(units)
    rng = np.random.default_rng(SIM_SEED)
    counts_full = rng.poisson(np.broadcast_to(mu_true[:, None], (TOT_BINS, n_units_sim)))
    sim_units = []
    for u in units:
        sim_units.append({"unit": u["unit"], "lambda": u["lambda"], "beta": beta_true.tolist()})
    sim_panel = {
        "standardize_mean": panel["standardize_mean"],
        "standardize_std": panel["standardize_std"],
        "i0_mean_counts_per_bin": counts_full[:FIT_BINS].mean(axis=0).tolist(),
        "units": sim_units,
    }
    sim_eval = counts_full[FIT_BINS:]
    rows = load_animal_rollout_artifacts(SIM_ANIMAL)
    meta = ctx["meta"]
    # U0 and U3 oracle rows (from real CSH inputs used to generate synthetic counts)
    sc0 = score_strategy_set(sim_panel, sim_eval, meta,
                             {"U0": rows[0], "U3": rows[3]})
    noise_rows = []
    for li, sigma in enumerate(SIM_SIGMAS):
        if sigma == 0.0:
            F_noisy = ctx["F_eval"]
        else:
            rng_n = np.random.default_rng(SIM_NOISE_SEED + li)
            F_noisy = ctx["F_eval"] + float(sigma) * sd_z[None, :] * rng_n.standard_normal(ctx["F_eval"].shape)
        rows_n = np.zeros((N_ORIGINS, HORIZON_BINS, len(F_CHANNELS)), dtype=np.float64)
        for oi, o in enumerate(meta["origins"]):
            obin_rel = int(o["origin_bin"]) - FIT_BINS
            rows_n[oi] = F_noisy[obin_rel:obin_rel + HORIZON_BINS]
        scn = score_strategy_set(sim_panel, sim_eval, meta, {"U3": rows_n})
        noise_rows.append({
            "sigma": float(sigma), "R_U3": scn["R"]["U3"],
            "E_input_U3": scn["E_input"]["U3"],
        })
    r_list = [x["R_U3"] for x in noise_rows]
    noise_monotone = all(r_list[i + 1] >= r_list[i] for i in range(len(r_list) - 1))
    out = {
        "gating": False,
        "animal_source": SIM_ANIMAL,
        "median_unit_sorted_rank": int(rank),
        "median_unit_index": int(unit_idx),
        "median_unit_id": int(units[unit_idx]["unit"]),
        "median_unit_fit_count": float(totals[unit_idx]),
        "truth_beta": beta_true.tolist(),
        "sim_seed": SIM_SEED,
        "noise_seed_base": SIM_NOISE_SEED,
        "n_units_sim": int(n_units_sim),
        "R_I0": sc0["R_I0"],
        "R_U0": sc0["R"]["U0"],
        "R_U3": sc0["R"]["U3"],
        "E_input_U0": sc0["E_input"]["U0"],
        "E_input_U3": sc0["E_input"]["U3"],
        "u3_better_than_u0": bool(sc0["R"]["U3"] < sc0["R"]["U0"]),
        "noise_levels": noise_rows,
        "noise_monotone_non_decreasing": bool(noise_monotone),
    }
    print(f"[G-SIM] R_U0 {out['R_U0']:.5f} R_U3 {out['R_U3']:.5f} "
          f"u3_better={out['u3_better_than_u0']} noise_monotone={noise_monotone}", flush=True)
    return out


# ------------------------------------------------------------------ actions

def _ordered_animals(cache: Path) -> list[tuple[str, dict]]:
    proto = load_protocol()
    v2cust = json.loads(V2_CUSTODIAN.read_text())
    by_sub = {a["subject"]: a for a in v2cust["animals"]}
    return [(s, by_sub[s]) for s in proto["cohort"]]


def action_build(cache: Path) -> dict:
    out = {"animals": {}}
    for subject, animal in _ordered_animals(cache):
        ctx = load_context(subject, animal, cache)
        res = compute_animal_rollouts(ctx)
        art = build_rollout_artifacts(ctx, res)
        out["animals"][subject] = {
            "u0_max_abs_diff": res["u0_max_abs_diff"],
            "u0_bitwise": res["u0_bitwise"],
            "rollout_npz_sha256": art["summary"]["rollout_npz_sha256"],
        }
        print(f"[build] {subject}: U0 diff {res['u0_max_abs_diff']} bitwise={res['u0_bitwise']}",
              flush=True)
    return out


def action_validate(cache: Path) -> dict:
    proto = load_protocol()
    print("[validate] G-A7r archive verification...", flush=True)
    a7r = verify_archives(cache)
    print(f"[validate] G-A7r pass={a7r['pass']}", flush=True)
    animals_cust = dict(_ordered_animals(cache))
    # build rollouts & artifacts if absent, and collect G-U0
    gu0_animals = {}
    contexts = {}
    for subject, animal in _ordered_animals(cache):
        ctx = load_context(subject, animal, cache)
        contexts[subject] = ctx
        npz = ART / f"{subject}_forecast_rollouts.npz"
        if not npz.is_file():
            res = compute_animal_rollouts(ctx)
            build_rollout_artifacts(ctx, res)
        else:
            res = compute_animal_rollouts(ctx)
        gu0_animals[subject] = {
            "max_abs_diff": res["u0_max_abs_diff"],
            "bitwise_equal": res["u0_bitwise"],
            "n_origins": N_ORIGINS, "n_horizon_bins": HORIZON_BINS,
            "n_channels": len(F_CHANNELS),
            "n_elements": N_ORIGINS * HORIZON_BINS * len(F_CHANNELS),
        }
        print(f"[validate] G-U0 {subject}: max_abs_diff={res['u0_max_abs_diff']}", flush=True)
    gu0_max = max(v["max_abs_diff"] for v in gu0_animals.values())
    gu0 = {
        "pass": bool(gu0_max == 0.0 and all(v["bitwise_equal"] for v in gu0_animals.values())),
        "max_abs_diff": float(gu0_max),
        "total_elements": int(sum(v["n_elements"] for v in gu0_animals.values())),
        "animals": gu0_animals,
        "criterion": "max abs diff == 0.0 over 7 animals x 48 origins x 20 bins x 13 channels",
    }
    if not (a7r["pass"] and gu0["pass"]):
        out = {
            "schema": "magi_hg.m7.forecast.validation.v1",
            "protocol_sha256": PROTOCOL["sha256"],
            "validated_at_utc": datetime.now(timezone.utc).isoformat(),
            "G_A7r": a7r, "G_U0": gu0,
            "terminated": "hard gate G-A7r/G-U0 failed before scoring",
            "all_hard_gates_pass": False,
        }
        VALIDATE_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        return out
    # G-C
    print("[validate] G-C causality audit...", flush=True)
    gc_animals = {}
    for subject, ctx in contexts.items():
        gc_animals[subject] = gate_c_animal(ctx)
        print(f"[validate] G-C {subject}: max_diff={gc_animals[subject]['max_abs_diff']} "
              f"bitwise={gc_animals[subject]['bitwise_all']}", flush=True)
    gc = {
        "pass": bool(all(v["bitwise_all"] for v in gc_animals.values())),
        "description": (
            "Numerical audit over all animals/origins: U1 trajectory bitwise invariant under "
            "truncation or deterministic shuffle of all future real inputs (events, contrasts, wheel); "
            "U2 trajectory bitwise invariant under truncation or shuffle of all future real behavior "
            "(goCue/feedback/trialstart) and wheel inputs with the design-authorized real future "
            "stimulus script (stimOn times/contrast per design section 2.2) held fixed."
        ),
        "spec_conflict_note": (
            "Design section 5's literal wording 'shuffle future real inputs -> U1/U2 unchanged' conflicts "
            "with design section 2.2 where U2 is explicitly defined to read true future stimOn times and "
            "contrast (script). Resolution follows design section 2.2 for the U2 strategy definition; "
            "U2 predicted behavior channels are tested for full independence from future behavior/wheel."
        ),
        "code_audit": {
            "predict_u1_trajectory_inputs": ["origin_state (strictly past real events/wheel/contrast)", "fit-window predictor stats"],
            "predict_u2_trajectory_inputs": ["origin_state (strictly past)", "fit-window predictor stats", "design-authorized real future stimOn/contrast script arrays"],
            "ar_wheel_inputs": ["origin_state wheel history (< origin_time)", "phi fit on fit window", "origin v0"],
            "future_real_behavior_or_outcome_reads": "none in either predictor",
        },
        "animals": gc_animals,
        "max_abs_diff_overall": float(max(v["max_abs_diff"] for v in gc_animals.values())),
    }
    if not gc["pass"]:
        out = {
            "schema": "magi_hg.m7.forecast.validation.v1",
            "protocol_sha256": PROTOCOL["sha256"],
            "validated_at_utc": datetime.now(timezone.utc).isoformat(),
            "G_A7r": a7r, "G_U0": gu0, "G_C": gc,
            "terminated": "hard gate G-C failed before scoring",
            "all_hard_gates_pass": False,
        }
        VALIDATE_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        return out
    # G-PLA
    print("[validate] G-PLA oracle placebo (5 seeds x 7 animals)...", flush=True)
    pla_animals = {}
    for subject, animal in _ordered_animals(cache):
        pla_animals[subject] = placebo_for_animal(subject, cache)
        print(f"[validate] G-PLA {subject}: pass={pla_animals[subject]['placebo_pass']} "
              f"min={pla_animals[subject]['min_E_input_U3']:+.5f}", flush=True)
    pla_pass = all(v["placebo_pass"] for v in pla_animals.values())
    pla = {
        "pass": bool(pla_pass),
        "threshold": PLACEBO_THRESHOLD,
        "n_seeds": len(proto["placebo"]["seeds"]),
        "n_animals": len(pla_animals),
        "n_implementations": sum(len(v["seeds"]) for v in pla_animals.values()),
        "animals": pla_animals,
        "overall_min_E_input_U3": float(min(v["min_E_input_U3"] for v in pla_animals.values())),
        "overall_max_E_input_U3": float(max(v["max_E_input_U3"] for v in pla_animals.values())),
        "criterion": "all 5 seeds x 7 animals E_input_placebo(U3) >= -0.001",
        "construction": "v2 circular_shift_events + build_placebo_features; refit placebo I1 panel on shifted fit rows; score oracle U3 slices with fixed placebo panel vs I0",
    }
    # G-SIM (report-only)
    gsim = run_gate_sim(cache)
    hard_pass = bool(a7r["pass"] and gu0["pass"] and gc["pass"] and pla["pass"])
    out = {
        "schema": "magi_hg.m7.forecast.validation.v1",
        "protocol_sha256": PROTOCOL["sha256"],
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "G_A7r": a7r,
        "G_U0": gu0,
        "G_C": gc,
        "G_PLA": pla,
        "G_SIM": gsim,
        "all_hard_gates_pass": hard_pass,
        "scored": False,
        "promotion": "none",
    }
    VALIDATE_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"[validate] hard gates pass={hard_pass}", flush=True)
    return out


def action_score(cache: Path) -> dict:
    doc = build_score_document(cache)
    SCORE_OUT.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print("[score] wrote", str(SCORE_OUT.relative_to(ROOT)), flush=True)
    return doc


def action_all(cache: Path) -> dict:
    print("[all] validate...", flush=True)
    val = action_validate(cache)
    if not val.get("all_hard_gates_pass"):
        print("[all] hard gate failed; stopping before real-data score", flush=True)
        return {"validation": str(VALIDATE_OUT.relative_to(ROOT)), "scored": False}
    print("[all] score...", flush=True)
    sc = action_score(cache)
    return {"validation": str(VALIDATE_OUT.relative_to(ROOT)),
            "score": str(SCORE_OUT.relative_to(ROOT))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "validate", "score", "all"])
    ap.add_argument("--cache", default=str(Path.home() / "Library/Caches/magi-hg/ibl-m7-v1"))
    args = ap.parse_args()
    cache = Path(args.cache)
    load_protocol()
    if args.action == "build":
        action_build(cache)
    elif args.action == "validate":
        action_validate(cache)
    elif args.action == "score":
        action_score(cache)
    elif args.action == "all":
        action_all(cache)


if __name__ == "__main__":
    main()
