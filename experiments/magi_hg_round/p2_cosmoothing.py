"""MAGI-HG P2 co-smoothing: held-out unit prediction, simulation gate + real data.

New sibling runner for the frozen protocol
``results/magi_hg/p2_cosmoothing_protocol.json`` (SHA pinned below; refuses
to execute on any other bytes).  Frozen modules (``m6_plds.py``,
``m6_count_lds_v3.py``, ``m6_1a_*``) are imported read-only and never
modified.

Stages:
  check                         verify frozen protocol bytes + constants
  sim-cell <truth> <seed>       run one of 9 simulation-gate cells
  sim-aggregate                 pre-frozen simulation-gate verdict
  real-cell <animal> <res>      score one real animal at bin250 / bin50
  real-aggregate                cohort readout + gates -> real_score.json

Readout (pre-frozen):
  Per held-out unit u, per animal/panel:
    risk_1s(arm, u) = mean NLL over origins and first 1 s horizon bins
    Cbest_self(u)   = min(risk_1s(C1,u), risk_1s(C2,u))
    delta(u)        = Cbest_self(u) - risk_1s(C3,u)
  Cell / animal scalar = median_{u in heldout} delta(u).
  Simulation gate: each truth PASS iff median_seeds(cell scalar) satisfies
    S_PLDS >= +2e-4;  S_INDDRIFT / S_GLM <= +2e-4.
  Real data (bin250 primary): positive transfer iff cohort median >= +2e-4
    AND >= 5/7 animals positive AND one-sided exact Wilcoxon p <= 0.05;
    zero transfer iff cohort median within +/-2e-4; otherwise mixed.

Masked filtering (C3): single full-panel PLDS fit reused for every held-out
unit j.  During causal filtering, unit j's emission likelihood term is
omitted exactly (marginalized), all other units observed; no RTS smoothing.
Predictions for unit j use the masked filter state at origin-1 propagated
through the fitted (A,Q) with the same MC mixture discipline as M6-1A H3
(256 draws, grid 0..200 with final-bin tail event).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import gammaln
import scipy.stats as sst

from . import launch_contract as contract
from . import m6_plds
from . import m6_count_lds_v3 as v3
from . import m6_1a_machinery_v3 as mach
from . import m6_1a_bin250_a2 as a2bin250
from . import m6_1a_horizon_v3 as hv3

PROTOCOL_PATH = "results/magi_hg/p2_cosmoothing_protocol.json"
PROTOCOL_SHA256 = "70c6081d7cb09dbc3e874a616d22b3fbd0861220471c4a7775d72807b9ad2828"

SIM_DIR = "results/magi_hg/p2_cosmoothing_sim_cells"
SIM_GATE_PATH = "results/magi_hg/p2_cosmoothing_sim_gate.json"
REAL_DIR = "results/magi_hg/p2_cosmoothing_real_cells"
REAL_SCORE_PATH = "results/magi_hg/p2_cosmoothing_real_score.json"

ANIMALS = ["CSH_ZAD_025", "DY_009", "DY_016", "KS043", "PL033", "PL050", "UCLA048"]
SIM_SEEDS = (101, 202, 303)
SIM_TRUTHS = ("S_PLDS", "S_INDDRIFT", "S_GLM")

GEOMETRY = {
    "bin250": {"bin_ms": 250, "dt": 0.25, "lags": 4, "horizon_bins": 8,
                "fit_bins": 440, "eval_bins": 280, "n_origins": 48,
                "mc_seed_base": 90601, "mc_seed_stride": 7919},
    "bin50": {"bin_ms": 50, "dt": 0.05, "lags": 20, "horizon_bins": 40,
               "fit_bins": 2200, "eval_bins": 1400, "n_origins": 48,
               "mc_seed_base": 90601, "mc_seed_stride": 7919},
}
SIM_GEOMETRY = {
    "bin_ms": 250, "dt": 0.25, "t_fit_bins": 440, "t_eval_bins": 280,
    "n_units": 20, "latent_k": 4, "lags": 4, "horizon_bins": 8,
    "n_origins": 24, "origin_spacing_bins": 8,
    "mc_seed_stride": 7919,
}
MC_DRAWS = 256
N_GRID = 200
HELDOUT_SEED = 4242
HELDOUT_N = 12
CEILING = 2e-4

_ETA_CLIP = m6_plds._ETA_CLIP
_TWO_PI_LOG = m6_plds._TWO_PI_LOG


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _as64(x):
    return np.asarray(x, dtype=np.float64)


def _write_json(path: Path, doc: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, path)


def _bitwise_pair(a, b) -> dict:
    a = np.asarray(a)
    b = np.asarray(b)
    same_shape = a.shape == b.shape
    if not same_shape:
        return {"bitwise_equal": False, "max_abs_diff": None,
                "shape_a": list(a.shape), "shape_b": list(b.shape)}
    same = bool(a.dtype == b.dtype and a.tobytes() == b.tobytes())
    if a.size == 0:
        mad = 0.0
    else:
        mad = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    return {"bitwise_equal": same, "max_abs_diff": mad}


def _stats(vals) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "n_positive": int(np.sum(a > 0.0)),
        "n_negative": int(np.sum(a < 0.0)),
        "values": [float(v) for v in a],
    }


def _wilcoxon_one_sided_greater(vals) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    nz = a[a != 0.0]
    if nz.size == 0:
        return {"Wplus": 0.0, "p_greater_exact": 1.0, "n_nonzero": 0}
    ranks = sst.rankdata(np.abs(nz))
    wplus = float(np.sum(ranks[nz > 0.0]))
    p = float(sst.wilcoxon(nz, alternative="greater", method="exact").pvalue)
    return {"Wplus": wplus, "p_greater_exact": p, "n_nonzero": int(nz.size)}


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------

def load_protocol() -> dict:
    p = contract.ROOT / PROTOCOL_PATH
    _require(p.exists(), f"protocol missing {PROTOCOL_PATH}")
    blob = p.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    _require(sha == PROTOCOL_SHA256,
             f"protocol sha mismatch: {sha} != frozen {PROTOCOL_SHA256}")
    proto = json.loads(blob)
    _require(proto.get("schema") == "magi_hg.p2_cosmoothing.protocol.v1",
             "protocol schema mismatch")
    _require(list(proto["animals"]) == ANIMALS, "protocol animals mismatch")
    _require(proto.get("scored") is False, "protocol scored must be false")
    _require(proto.get("promotion") == "none", "protocol promotion must be none")
    _require(list(proto["execution_revisions"]) == [],
             "protocol execution_revisions must be frozen empty")
    gp = proto["geometry"]["primary"]
    _require(int(gp["bin_ms"]) == 250 and float(gp["dt"]) == 0.25, "primary bin/dt mismatch")
    _require(int(gp["horizon_bins"]) == 8 and float(gp["horizon_max_s"]) == 2.0,
             "primary horizon mismatch")
    _require(int(gp["lags"]) == 4 and int(gp["latent_k"]) == 4,
             "primary lags/k mismatch")
    _require(int(proto["geometry"]["n_origins"]) == 48, "n_origins mismatch")
    ga = proto["geometry"]["auxiliary"]
    _require(int(ga["bin_ms"]) == 50 and float(ga["dt"]) == 0.05
             and int(ga["horizon_bins"]) == 40 and int(ga["lags"]) == 20,
             "auxiliary geometry mismatch")
    _require(int(proto["heldout"]["n_units_per_animal"]) == HELDOUT_N,
             "heldout n mismatch")
    _require(proto["simulation_gate"]["n_seeds"] == list(SIM_SEEDS),
             "sim seeds mismatch")
    _require(set(proto["simulation_gate"]["truths"].keys()) == set(SIM_TRUTHS),
             "sim truths mismatch")
    return proto


def check_protocol() -> dict:
    proto = load_protocol()
    return {
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "recalculated_sha256": _sha_file(contract.ROOT / PROTOCOL_PATH),
        "sha_match": True,
        "schema": proto["schema"],
        "frozen_at_utc": proto.get("frozen_at_utc"),
        "family": "magi_hg",
        "execution_revisions": proto.get("execution_revisions", []),
    }


# ---------------------------------------------------------------------------
# held-out selection & S_INDDRIFT generator
# ---------------------------------------------------------------------------

def heldout_indices(n_units: int) -> list[int]:
    rng = np.random.default_rng(HELDOUT_SEED)
    perm = rng.permutation(int(n_units)).tolist()
    return [int(x) for x in perm[:min(HELDOUT_N, int(n_units))]]


def _inddrift_truth(rng: np.random.Generator, T: int, dt: float) -> dict:
    """Unit-independent piecewise-constant log-baseline drift truth.

    Baseline sampling lineage: identical to ``m6_1a_bin250_a2._glm_truth``
    (sparse per-unit history kernel W and initial log rate a = log(rates) -
    log(dt), rates ~ exp(Uniform(log 0.5, log 30))).  Added to this is an
    independent per-unit Gaussian random-walk drift in the log-baseline with
    one piecewise-constant segment per 1 s (seg_bins = round(1/dt) = 4 bins
    at 250 ms): d[0]=0; d[k] = d[k-1] + eps[k], eps[k] ~ N(0, 0.02^2),
    independent across units and segments.  No shared latent state enters.
    RNG order: _glm_truth(rng) first (W then rates), then the (n_seg-1, n)
    drift increments, then simulate_inddrift_panel Poisson draws.
    """
    base = a2bin250._glm_truth(rng)
    seg_bins = int(round(1.0 / dt))
    n_seg = int(np.ceil(T / seg_bins))
    n = base["a"].shape[0]
    eps = rng.normal(0.0, 0.02, size=(n_seg - 1, n))
    drift = np.vstack([np.zeros((1, n), dtype=np.float64), np.cumsum(eps, axis=0)])
    return {
        "a": base["a"], "W": base["W"],
        "drift_seg": drift, "seg_bins": seg_bins, "n_segments": n_seg,
        "drift_std": 0.02, "segment_s": 1.0,
    }


def simulate_inddrift_panel(truth: dict, T: int, dt: float,
                            rng: np.random.Generator) -> np.ndarray:
    n = truth["a"].shape[0]
    lags = truth["W"].shape[1]
    seg_bins = int(truth["seg_bins"])
    drift = truth["drift_seg"]
    n_seg = drift.shape[0]
    Y = np.zeros((T, n), dtype=np.int64)
    Xhist = np.zeros((n, lags), dtype=np.float64)
    for t in range(T):
        seg = min(t // seg_bins, n_seg - 1)
        eta = (truth["a"] + drift[seg]
               + np.einsum("nl,nl->n", np.log1p(Xhist), truth["W"]))
        mu = dt * np.exp(np.clip(eta, -30.0, 30.0))
        Y[t] = rng.poisson(mu)
        if lags > 1:
            Xhist[:, 1:] = Xhist[:, :-1]
        Xhist[:, 0] = Y[t]
    return Y


# ---------------------------------------------------------------------------
# masked causal filter (new logic; frozen m6_plds untouched)
# ---------------------------------------------------------------------------

def _masked_obs_mask(n_units: int, masked_units) -> np.ndarray:
    obs = np.ones(int(n_units), dtype=bool)
    for u in masked_units:
        ui = int(u)
        _require(0 <= ui < n_units, f"masked unit out of range: {u}")
        obs[ui] = False
    return obs


def _masked_obs_terms(Yrow, z, m, Pinv, C, b, dt, masked_units):
    """Gradient and Hessian of the observation log-likelihood at state z,
    restricted to non-masked units (exact zero contribution of masked units)."""
    obs = _masked_obs_mask(C.shape[0], masked_units)
    if not obs.any():
        return -Pinv @ (z - m), Pinv.copy()
    y = _as64(Yrow)[obs]
    Co = _as64(C)[obs]
    bo = _as64(b)[obs]
    eta = Co @ z + bo
    mu = dt * m6_plds._safe_exp(eta)
    rob = y - mu
    w = mu
    grad = Co.T @ rob - Pinv @ (z - m)
    D = Pinv + (Co.T * w[None, :]) @ Co
    return grad, D


def filter_history_masked(Yhist, params, arm, dt, masked_units,
                          max_newton=25, tol=1e-9, return_series=False,
                          n_steps=None):
    """Causal Laplace filter mirror of frozen ``m6_plds._filter_history``
    with exact observation marginalization for ``masked_units``.

    At every time step the posterior mode z and Hessian use only units not in
    ``masked_units``; masked units contribute exactly zero gradient/Hessian
    terms.  With an empty mask the frozen function is called directly, so the
    empty-mask path is bitwise identical by construction.
    """
    _require(arm == "poisson", "filter_history_masked supports poisson arm only")
    Yh_all = np.asarray(Yhist, dtype=np.float64)
    _require(Yh_all.ndim == 2, "Yhist must be 2D")
    _require(np.isfinite(Yh_all).all() and np.all(Yh_all >= 0.0),
             "Yhist must be finite nonnegative counts")
    if n_steps is None:
        n_steps = Yh_all.shape[0]
    n_steps = int(n_steps)
    _require(1 <= n_steps <= Yh_all.shape[0], "bad n_steps")
    if len(masked_units) == 0:
        return m6_plds._filter_history(Yh_all[:n_steps], params, arm, dt,
                                       max_newton=max_newton, tol=tol,
                                       return_series=return_series)
    Yuse = Yh_all[:n_steps]
    T, n = Yuse.shape
    A = _as64(params["A"])
    Q = m6_plds._sym_floor(params["Q"], 1e-12)
    mu0 = _as64(params["mu0"])
    V0 = m6_plds._sym_floor(params["V0"], 1e-12)
    C = _as64(params["C"])
    b = _as64(params["b"])
    k = A.shape[0]
    obs = _masked_obs_mask(n, masked_units)
    _require(obs.any(), "all units masked: masked filter requires >=1 observed unit")
    C_obs = C[obs]
    b_obs = b[obs]
    Y_obs = Yuse[:, obs]
    logdt = float(np.log(dt))
    m = mu0.copy()
    P = V0.copy()
    m_filt = m
    P_filt = P
    series_m = [] if return_series else None
    series_P = [] if return_series else None
    for t in range(T):
        y = Y_obs[t]
        P_pre = m6_plds._sym_floor(P, 1e-12)
        Pinv = np.linalg.solve(P_pre, np.eye(k))
        z = m.copy()
        f_cur = 0.0
        for _ in range(max_newton):
            eta = C_obs @ z + b_obs
            mu = dt * m6_plds._safe_exp(eta)
            rob = y - mu
            w = mu
            grad = C_obs.T @ rob - Pinv @ (z - m)
            D = Pinv + (C_obs.T * w[None, :]) @ C_obs
            delta = np.linalg.solve(D, grad)
            if float(np.max(np.abs(delta))) < tol:
                z = z + delta
                break

            def lpost(zz):
                eta_z = C_obs @ zz + b_obs
                eta_c = np.clip(eta_z, -_ETA_CLIP, _ETA_CLIP)
                mu_z = dt * np.exp(eta_c)
                ll = np.sum(y * (eta_c + logdt) - mu_z - gammaln(y + 1.0))
                d = zz - m
                return float(ll - 0.5 * d @ Pinv @ d)

            f0 = lpost(z)
            step = 1.0
            for _ls in range(25):
                zt = z + step * delta
                ft = lpost(zt)
                if ft >= f0 + 1e-4 * step * float(grad @ delta) or ft >= f0:
                    z = zt
                    break
                step *= 0.5
            if float(np.max(np.abs(step * delta))) < tol:
                break
        eta = C_obs @ z + b_obs
        mu = dt * m6_plds._safe_exp(eta)
        w = mu
        D = Pinv + (C_obs.T * w[None, :]) @ C_obs
        P_filt = m6_plds._sym_floor(np.linalg.solve(D, np.eye(k)), 1e-12)
        m_filt = z.copy()
        if return_series:
            series_m.append(m_filt.copy())
            series_P.append(P_filt.copy())
        if t < T - 1:
            m = A @ m_filt
            P = m6_plds._sym_floor(A @ P_filt @ A.T + Q, 1e-12)
    if return_series:
        return m_filt, P_filt, np.stack(series_m, axis=0), np.stack(series_P, axis=0)
    return m_filt, P_filt


# ---------------------------------------------------------------------------
# predictive pmf
# ---------------------------------------------------------------------------

def single_unit_predictive_pmf(params, unit, m_origin, P_origin, dt, horizon,
                               n_grid, seed, mc_draws) -> np.ndarray:
    """MC predictive count pmf for one unit, mirroring the exact draw
    discipline of ``m6_plds.predictive_count_pmf`` for the poisson arm.

    Returns (horizon, n_grid+1): at each horizon bin b, propagate the
    Gaussian state one step (A, Q), draw S latent samples, evaluate the
    single unit's Poisson mixture with observation params C[unit], b[unit].
    """
    A = _as64(params["A"])
    Q = m6_plds._sym_floor(params["Q"], 1e-12)
    C = _as64(params["C"])
    b = _as64(params["b"])
    ui = int(unit)
    C_row = C[ui:ui + 1]
    b_row = b[ui:ui + 1]
    rng = m6_plds._make_rng(seed)
    m_cur = _as64(m_origin).copy()
    P_cur = m6_plds._sym_floor(_as64(P_origin), 1e-12)
    pmfs = []
    for _ in range(int(horizon)):
        m_cur, P_cur = m6_plds._propagate_gaussian(m_cur, P_cur, A, Q, 1)
        pmf = m6_plds._pmf_from_gaussian(m_cur, P_cur, C_row, b_row, dt,
                                         "poisson", None, int(n_grid),
                                         int(mc_draws), rng)
        pmfs.append(pmf[0])
    return np.stack(pmfs, axis=0)


def _ewma_predict_nll_safe(s_origin, alpha, mubar, obs_rows, dt, n_grid_max):
    """Frozen ``mach.ewma_predict_nll`` plus log-space repair of overflowed
    entries.  The frozen formula evaluates ``mu ** capped`` in power space and
    can overflow to inf/NaN for very large observed counts; only non-finite
    entries are recomputed with the exact log-space Poisson/tail formula.
    Finite entries remain bitwise identical to the frozen machinery."""
    with np.errstate(all="ignore"):
        out = mach.ewma_predict_nll(s_origin, alpha, mubar, obs_rows, dt, n_grid_max)
    bad = ~np.isfinite(out)
    if not bad.any():
        return out
    from scipy.special import gammainc, gammaln as _gl
    out = np.array(out, dtype=np.float64, copy=True)
    obs_rows = np.asarray(obs_rows, dtype=np.int64)
    H, n = obs_rows.shape
    s_origin = np.asarray(s_origin, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    mubar = np.asarray(mubar, dtype=np.float64)
    for h in range(H):
        bh = bad[h]
        if not bh.any():
            continue
        pred = mubar + (s_origin - mubar) * (1.0 - alpha) ** (h + 1)
        mu = np.maximum(pred, 1e-300)
        capped = np.minimum(obs_rows[h], n_grid_max)
        logpmf = capped * np.log(mu) - mu - _gl(capped + 1.0)
        nll = -logpmf
        edge = capped == n_grid_max
        if np.any(edge):
            tail = np.maximum(gammainc(n_grid_max, mu), 1e-300)
            nll_edge = -np.log(tail)
            nll = np.where(edge, nll_edge, nll)
        floor_cap = -np.log(1e-300)
        nll = np.minimum(nll, floor_cap)
        out[h, bh] = nll[bh]
    return out


# ---------------------------------------------------------------------------
# panel scorer (C0..C4)
# ---------------------------------------------------------------------------

def score_panel(Yfit, Yev, params, heldout, origins_r0, dt, lags, horizon,
                n_grid, mc_draws, mc_seed_base, mc_seed_stride,
                c1_fit=None, c2_fit=None) -> dict:
    """Score arms C0-C4 on a panel at the given absolute origin indices.

    Yfit (fit window), Yev (eval window), params: PLDS params dict.
    origins_r0: indices into hist_full = vstack([Yfit, Yev]) where the
    horizon starts (state index = r0 - 1).
    c1_fit / c2_fit: prefit EWMA / direct-multistep dicts (simulation fits
    them inside when None; real data passes archived fits bitwise).
    Returns dict with full-n NLL arrays for C0,C1,C2,C4 and held-out NLL for
    C3, plus fit metadata/seeds/seconds.
    """
    t_start = time.time()
    Yfit = np.asarray(Yfit, dtype=np.int64)
    Yev = np.asarray(Yev, dtype=np.int64)
    hist_full = np.vstack([Yfit, Yev]).astype(np.int64)
    fit_bins, n = Yfit.shape
    Ttot = hist_full.shape[0]
    O = len(origins_r0)
    H = int(horizon)
    m = len(heldout)
    _require(hist_full.shape[1] == n, "panel unit count mismatch")
    _require(len(set(int(h) for h in heldout)) == m, "heldout indices not unique")
    _require(all(0 <= int(h) < n for h in heldout), "heldout index out of range")
    _require(len(origins_r0) > 0, "no origins")
    for r0 in origins_r0:
        _require(isinstance(r0, (int, np.integer)), "origin must be integer")
        _require(0 <= int(r0) and int(r0) + H <= Ttot, f"origin {r0} out of panel")
    heldout = [int(h) for h in heldout]

    # arange for advanced indexing
    ar_n = np.arange(n)
    ar_m = np.arange(m)

    # ---- C0 fit-window mean rate forward-filled
    t0 = time.time()
    rates = Yfit.mean(axis=0) / float(dt)
    h0_pmf = v3.poisson_homogeneous_pmf(rates, dt, int(n_grid))
    nll_C0 = np.empty((O, H, n), dtype=np.float64)
    obs_list = []
    capped_list = []
    for oi, r0 in enumerate(origins_r0):
        obs = hist_full[int(r0):int(r0) + H]
        obs_list.append(obs)
        capped = np.minimum(obs, int(n_grid))
        capped_list.append(capped)
        arr = np.empty((H, n), dtype=np.float64)
        for b in range(H):
            arr[b] = -np.log(h0_pmf[ar_n, capped[b]])
        nll_C0[oi] = arr
    t_c0 = time.time() - t0

    # ---- C1 self causal EWMA
    t0 = time.time()
    if c1_fit is None:
        c1_fit = mach.ewma_select_halflife(Yfit, dt)
    alpha = np.asarray(c1_fit["alpha"], dtype=np.float64)
    mubar = np.asarray(c1_fit["mubar"], dtype=np.float64)
    _require(alpha.shape == (n,) and mubar.shape == (n,), "EWMA fit shape mismatch")
    Sall = mach.ewma_states(hist_full, alpha, mubar)
    nll_C1 = np.empty((O, H, n), dtype=np.float64)
    for oi, r0 in enumerate(origins_r0):
        nll_C1[oi] = _ewma_predict_nll_safe(
            Sall[int(r0) - 1], alpha, mubar, obs_list[oi], dt, int(n_grid))
    t_c1 = time.time() - t0

    # ---- C2 self direct multistep regression
    t0 = time.time()
    if c2_fit is None:
        c2_fit = mach.fit_direct_multistep(Yfit, dt, int(lags), H)
    glm_a = np.asarray(c2_fit["a"], dtype=np.float64)
    glm_W = np.asarray(c2_fit["W"], dtype=np.float64)
    _require(glm_a.shape == (H, n) and glm_W.shape == (H, n, int(lags)),
             "GLM fit shape mismatch")
    Xfull = mach.build_history_features(hist_full, int(lags))
    nll_C2 = np.empty((O, H, n), dtype=np.float64)
    for oi, r0 in enumerate(origins_r0):
        x_origin = Xfull[int(r0)]
        nll_C2[oi] = mach.direct_multistep_nll(
            glm_a, glm_W, x_origin, obs_list[oi], dt, int(n_grid))
    t_c2 = time.time() - t0

    # ---- C4 full-data latent (all units observed)
    t0 = time.time()
    _, _, sm, sP = m6_plds._filter_history(
        hist_full.astype(np.float64), params, "poisson", dt, return_series=True)
    nll_C4 = np.empty((O, H, n), dtype=np.float64)
    for oi, r0 in enumerate(origins_r0):
        seed = int(mc_seed_base) + oi * int(mc_seed_stride)
        res_p = m6_plds.predictive_count_pmf(
            {"params": params, "z_mean": sm[int(r0) - 1][None, :],
             "z_var": sP[int(r0) - 1][None, :, :], "arm": "poisson", "dt": dt},
            None, H, int(n_grid), seed, int(mc_draws))
        capped = capped_list[oi]
        arr = np.empty((H, n), dtype=np.float64)
        for b in range(H):
            arr[b] = -np.log(np.maximum(res_p[b, ar_n, capped[b]], 1e-300))
        nll_C4[oi] = arr
    t_c4 = time.time() - t0

    # ---- C3 held-out unit latent (masked causal filter per held-out unit)
    t0 = time.time()
    nll_C3 = np.empty((O, H, m), dtype=np.float64)
    max_r0 = int(max(origins_r0))
    n_steps = max_r0  # need state indices r0-1 up to max_r0-1
    for ui, j in enumerate(heldout):
        _, _, ms, Ps = filter_history_masked(
            hist_full, params, "poisson", dt, [j], return_series=True,
            n_steps=n_steps)
        for oi, r0 in enumerate(origins_r0):
            state_idx = int(r0) - 1
            seed = int(mc_seed_base) + oi * int(mc_seed_stride)
            pmf = single_unit_predictive_pmf(
                params, j, ms[state_idx], Ps[state_idx], dt, H, int(n_grid),
                seed, int(mc_draws))
            capped_j = capped_list[oi][:, j]
            nll_C3[oi, :, ui] = -np.log(
                np.maximum(pmf[np.arange(H), capped_j], 1e-300))
    t_c3 = time.time() - t0

    return {
        "nll": {"C0": nll_C0, "C1": nll_C1, "C2": nll_C2,
                "C3": nll_C3, "C4": nll_C4},
        "c1_fit": {"alpha": alpha, "mubar": mubar,
                   "halflife_s": c1_fit.get("halflife_s")},
        "c2_fit": {"a": glm_a, "W": glm_W},
        "heldout": heldout,
        "origins_r0": [int(x) for x in origins_r0],
        "seconds": {"C0": round(t_c0, 3), "C1": round(t_c1, 3),
                    "C2": round(t_c2, 3), "C3": round(t_c3, 3),
                    "C4": round(t_c4, 3),
                    "total": round(time.time() - t_start, 3)},
    }


def summarize_scores(scored: dict, dt: float, horizon: int) -> dict:
    """Reduce NLL arrays to per-heldout-unit 1s/2s risks and readouts."""
    heldout = scored["heldout"]
    nll = scored["nll"]
    h1s = int(round(1.0 / dt))
    h2s = int(round(2.0 / dt))
    _require(h1s <= horizon and h2s <= horizon, "endpoint horizon exceeds H")
    m = len(heldout)
    held_nll = {}
    for arm, arr in nll.items():
        if arr.shape[2] == m and arm == "C3":
            held_nll[arm] = arr
        else:
            held_nll[arm] = arr[:, :, heldout]
    risk1 = {}
    risk2 = {}
    arms_out = {}
    for arm, arr in held_nll.items():
        r1 = arr[:, :h1s, :].mean(axis=(0, 1))
        r2 = arr[:, :h2s, :].mean(axis=(0, 1))
        risk1[arm] = r1
        risk2[arm] = r2
        arms_out[arm] = {
            "risk_1s_per_heldout_unit": [float(x) for x in r1],
            "risk_2s_per_heldout_unit": [float(x) for x in r2],
            "risk_1s_median": float(np.median(r1)),
            "risk_1s_mean": float(np.mean(r1)),
            "risk_2s_median": float(np.median(r2)),
            "per_lag_mean_nll": [float(x) for x in arr.mean(axis=(0, 2))],
            "per_origin_mean_1s_nll": [
                float(x) for x in arr[:, :h1s, :].mean(axis=(1, 2))],
            "finite": bool(np.isfinite(arr).all()),
        }
    cbest = np.minimum(risk1["C1"], risk1["C2"])
    delta = cbest - risk1["C3"]
    readout = {
        "definition": "per heldout unit: min(C1_1s_risk, C2_1s_risk) - C3_1s_risk; "
                      "cell/animal primary risk difference = mean over heldout units; "
                      "within-cell median retained as secondary",
        "primary_stat": "mean_over_heldout_units",
        "Cbest_self_minus_C3_per_unit": [float(x) for x in delta],
        "Cbest_self_minus_C3_primary": float(np.mean(delta)),
        "Cbest_self_minus_C3_median": float(np.median(delta)),
        "Cbest_self_minus_C3_mean": float(np.mean(delta)),
        "Cbest_self_minus_C3_stats": _stats(delta),
        "C1_minus_C3_1s": _stats(risk1["C1"] - risk1["C3"]),
        "C2_minus_C3_1s": _stats(risk1["C2"] - risk1["C3"]),
        "C0_minus_C3_1s": _stats(risk1["C0"] - risk1["C3"]),
        "C4_minus_C3_1s": _stats(risk1["C4"] - risk1["C3"]),
        "C4_minus_Cbest_self_1s": _stats(risk1["C4"] - cbest),
        "Cbest_self_minus_C3_2s_median": float(
            np.median(np.minimum(risk2["C1"], risk2["C2"]) - risk2["C3"])),
    }
    return {
        "arms": arms_out,
        "readout": readout,
        "heldout_indices": heldout,
        "finite_all": bool(all(np.isfinite(arr).all() for arr in nll.values())),
    }


# ---------------------------------------------------------------------------
# S_INDDRIFT / simulation gate cells
# ---------------------------------------------------------------------------

def _sim_generate(truth: str, seed: int) -> tuple[dict, np.ndarray]:
    total = SIM_GEOMETRY["t_fit_bins"] + SIM_GEOMETRY["t_eval_bins"]
    dt = SIM_GEOMETRY["dt"]
    rng = np.random.default_rng(int(seed))
    if truth == "S_PLDS":
        tparams = a2bin250._plds_truth(rng)
        Y, _ = v3.simulate_plds(tparams, total, dt, int(seed) + 7)
        meta = {"generator": "m6_1a_bin250_a2._plds_truth + m6_count_lds_v3.simulate_plds",
                "seed_arg_simulate_plds": int(seed) + 7}
    elif truth == "S_GLM":
        tparams = a2bin250._glm_truth(rng)
        Y = a2bin250.simulate_glm_panel(tparams, total, dt, rng)
        meta = {"generator": "m6_1a_bin250_a2._glm_truth + corrected simulate_glm_panel"}
    elif truth == "S_INDDRIFT":
        tparams = _inddrift_truth(rng, total, dt)
        Y = simulate_inddrift_panel(tparams, total, dt, rng)
        meta = {
            "generator": "_inddrift_truth + simulate_inddrift_panel (new sibling)",
            "mechanism": "per-unit piecewise-constant log-rate baseline in 1s segments "
                         "(4 bins at 250ms): seg0 baseline a_i from _glm_truth; "
                         "seg k>=1 adds independent N(0,0.02^2) log-baseline increment; "
                         "no shared latent; history term W_i sparse kernel identical to "
                         "_glm_truth lineage; units independent given own history/drift.",
            "drift_std": 0.02, "segment_s": 1.0,
            "segment_bins": int(tparams["seg_bins"]),
            "n_segments": int(tparams["n_segments"]),
            "rng_order": "_glm_truth(rng) [W then rates] -> drift increments (n_seg-1,n) -> Poisson draws",
        }
    else:
        raise ValueError(f"unknown truth {truth}")
    return meta, np.asarray(Y, dtype=np.int64)


def run_sim_cell(truth: str, seed: int) -> dict:
    load_protocol()
    _require(truth in SIM_TRUTHS, f"bad truth {truth}")
    _require(int(seed) in SIM_SEEDS, f"seed {seed} not in frozen {SIM_SEEDS}")
    out_path = contract.ROOT / SIM_DIR / f"sim_{truth}_s{seed}.json"
    if out_path.exists():
        old = json.loads(out_path.read_text())
        if (old.get("protocol_sha256") == PROTOCOL_SHA256
                and old.get("truth") == truth and old.get("seed") == int(seed)):
            print(f"[sim] skip existing {out_path}", flush=True)
            return old
    t_all = time.time()
    gen_meta, Y = _sim_generate(truth, int(seed))
    total = Y.shape[0]
    T_FIT = SIM_GEOMETRY["t_fit_bins"]
    Yfit, Yev = Y[:T_FIT], Y[T_FIT:]
    dt = SIM_GEOMETRY["dt"]
    H = SIM_GEOMETRY["horizon_bins"]
    lags = SIM_GEOMETRY["lags"]
    K = SIM_GEOMETRY["latent_k"]
    # heldout selection: fixed seed 4242 permutation of the 20 units, first 12
    hrng = np.random.default_rng(HELDOUT_SEED)
    heldout = [int(x) for x in hrng.permutation(SIM_GEOMETRY["n_units"]).tolist()[:HELDOUT_N]]
    origins_r0 = [int(T_FIT + oi * SIM_GEOMETRY["origin_spacing_bins"])
                  for oi in range(SIM_GEOMETRY["n_origins"])]

    t0 = time.time()
    emcfg = {"max_iterations": 50, "rel_tol": 1e-5}
    fit = m6_plds.fit_plds(
        Yfit.astype(np.float64), K, dt, "poisson", emcfg,
        np.random.default_rng(int(seed) + 13))
    fit_seconds = time.time() - t0
    params = fit["params"]

    scored = score_panel(
        Yfit, Yev, params, heldout, origins_r0, dt, lags, H,
        N_GRID, MC_DRAWS, int(seed) * 1000 + 17, SIM_GEOMETRY["mc_seed_stride"])
    summ = summarize_scores(scored, dt, H)
    out = {
        "schema": "magi_hg.p2_cosmoothing.sim_cell.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "truth": truth,
        "seed": int(seed),
        "geometry": dict(SIM_GEOMETRY),
        "generator": gen_meta,
        "panel_sha256": _sha_bytes(Y.tobytes()),
        "panel_shape": list(Y.shape),
        "heldout_indices": heldout,
        "heldout_selection": "np.random.default_rng(4242).permutation(20)[:12]",
        "fit": {
            "em_iterations": int(fit["em_iterations"]),
            "converged": bool(fit["converged"]),
            "fit_loglik_laplace": float(fit["fit_loglik_laplace"]),
            "seconds": round(float(fit_seconds), 3),
        },
        "origins_r0": origins_r0,
        "arms": summ["arms"],
        "readout": summ["readout"],
        "finite_all": bool(summ["finite_all"]),
        "score_seconds": scored["seconds"],
        "seconds": round(time.time() - t_all, 2),
    }
    _write_json(out_path, out)
    print(f"[sim] {truth} s{seed} mean(Cbest-C3)={out['readout']['Cbest_self_minus_C3_mean']:+.6e} "
          f"(median={out['readout']['Cbest_self_minus_C3_median']:+.6e}) "
          f"in {out['seconds']}s -> {out_path}", flush=True)
    return out


def sim_aggregate() -> dict:
    proto = load_protocol()
    rows = {}
    cell_files = {}
    for truth in SIM_TRUTHS:
        rows[truth] = []
        for seed in SIM_SEEDS:
            p = contract.ROOT / SIM_DIR / f"sim_{truth}_s{seed}.json"
            _require(p.exists(), f"missing sim cell {p}")
            cell = json.loads(p.read_text())
            _require(cell.get("protocol_sha256") == PROTOCOL_SHA256,
                     f"sim cell protocol sha mismatch {p}")
            _require(cell.get("truth") == truth and int(cell.get("seed")) == int(seed),
                     f"sim cell identity mismatch {p}")
            _require(cell.get("finite_all") is True, f"sim cell nonfinite {p}")
            rows[truth].append(cell)
            cell_files[str(p.relative_to(contract.ROOT))] = _sha_file(p)
    verdicts = {}
    for truth in SIM_TRUTHS:
        vals = [float(c["readout"]["Cbest_self_minus_C3_mean"])
                for c in rows[truth]]
        vals_med = [float(c["readout"]["Cbest_self_minus_C3_median"])
                    for c in rows[truth]]
        med = float(np.median(vals))
        if truth == "S_PLDS":
            criterion = "median_seeds(mean_heldout_units[mean(C1,C2) - C3]) >= +2e-4"
            passed = bool(med >= CEILING)
        else:
            criterion = "median_seeds(mean_heldout_units[mean(C1,C2) - C3]) <= +2e-4"
            passed = bool(med <= CEILING)
        verdicts[truth] = {
            "criterion": criterion,
            "inner_stat": "mean over heldout units of per-unit risk difference",
            "median_seeds": med,
            "per_seed_cell_mean_primary": {str(s): float(v)
                                           for s, v in zip(SIM_SEEDS, vals)},
            "per_seed_cell_median_secondary": {str(s): float(v)
                                               for s, v in zip(SIM_SEEDS, vals_med)},
            "per_seed_Cbest_self_minus_C3_per_unit": {
                str(s): c["readout"]["Cbest_self_minus_C3_per_unit"]
                for s, c in zip(SIM_SEEDS, rows[truth])},
            "ceiling": CEILING,
            "pass": passed,
        }
    all_fail = bool(all(not v["pass"] for v in verdicts.values()))
    plds_pass = bool(verdicts["S_PLDS"]["pass"])
    ind_pass = bool(verdicts["S_INDDRIFT"]["pass"])
    glm_pass = bool(verdicts["S_GLM"]["pass"])
    if plds_pass and ind_pass and glm_pass:
        branch = "instrument_discriminates"
        interp = ("S_PLDS PASS and S_INDDRIFT/S_GLM PASS: instrument has discrimination; "
                  "real-data E_CO admissible.")
    elif not plds_pass and ind_pass and glm_pass:
        branch = "insensitive_instrument"
        interp = "S_PLDS FAIL: instrument insensitive; negative real-data readout inadmissible."
    elif plds_pass and not ind_pass:
        branch = "phantom_inddrift_transfer"
        interp = ("S_INDDRIFT FAIL: instrument misreads unit-independent drift as "
                  "cross-unit transfer; positive real-data readout inadmissible.")
    elif plds_pass and not glm_pass:
        branch = "phantom_glm_transfer"
        interp = ("S_GLM FAIL: misspecified latent beats true history on GLM truth; "
                  "cross-unit transfer readout inadmissible.")
    elif all_fail:
        branch = "all_truths_fail_stop"
        interp = ("All three truth criteria FAIL: instrument has no discrimination; "
                  "stop per protocol and archive as-is.")
    else:
        branch = "mixed_gate_failures"
        interp = ("Gate criteria do not jointly pass; real-data readout interpreted only "
                  "within the pre-frozen admissibility restrictions and archived as-is.")
    doc = {
        "schema": "magi_hg.p2_cosmoothing.sim_gate.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": _sha_file(contract.ROOT / PROTOCOL_PATH),
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "geometry": dict(SIM_GEOMETRY),
        "heldout_selection": "np.random.default_rng(4242).permutation(20)[:12]",
        "heldout_indices": rows["S_PLDS"][0]["heldout_indices"],
        "n_cells": 9,
        "truth_verdicts": verdicts,
        "plds_pass": plds_pass,
        "inddrift_pass": ind_pass,
        "glm_pass": glm_pass,
        "all_truths_fail": all_fail,
        "proceed_to_stage2": bool(not all_fail),
        "branch": branch,
        "interpretation": interp,
        "protocol_truth_spec": proto["simulation_gate"]["truths"],
        "protocol_interpretation": proto["simulation_gate"]["interpretation"],
        "cell_sha256": cell_files,
    }
    _write_json(contract.ROOT / SIM_GATE_PATH, doc)
    print(f"[sim-gate] branch={branch} proceed={not all_fail} "
          f"medians={ {t: verdicts[t]['median_seeds'] for t in SIM_TRUTHS} }",
          flush=True)
    return doc


# ---------------------------------------------------------------------------
# real data assets
# ---------------------------------------------------------------------------

def _real_geometry(res: str) -> dict:
    _require(res in GEOMETRY, f"bad resolution {res}")
    return GEOMETRY[res]


def load_real_assets(animal: str, res: str) -> dict:
    geom = _real_geometry(res)
    dt = float(geom["dt"])
    lags = int(geom["lags"])
    fit_bins = int(geom["fit_bins"])
    eval_bins = int(geom["eval_bins"])
    meta_rel = f"artifacts/magi_hg/m6_1a/{res}/{animal}_m61a_fitmeta.json"
    meta_path = contract.ROOT / meta_rel
    _require(meta_path.exists(), f"missing fitmeta {meta_rel}")
    meta = json.loads(meta_path.read_text())
    _require(meta.get("subject") == animal, f"fitmeta subject mismatch {animal}")
    _require(meta.get("resolution") == res, f"fitmeta resolution mismatch {animal}")
    _require(float(meta.get("dt")) == dt, f"fitmeta dt mismatch {animal}")
    _require(int(meta.get("lags")) == lags, f"fitmeta lags mismatch {animal}")

    plds_rel = meta["plds_fit_path"]
    plds_path = contract.ROOT / plds_rel
    _require(plds_path.exists(), f"missing PLDS fit archive {plds_rel}")
    plds_sha = _sha_file(plds_path)
    _require(plds_sha == meta["plds_fit_sha256"],
             f"PLDS fit SHA mismatch {animal} {res}: {plds_sha} != {meta['plds_fit_sha256']}")
    pz = np.load(plds_path)
    params = {}
    for key in ("A", "Q", "C", "b", "mu0", "V0"):
        _require(key in pz.files, f"PLDS fit missing {key}")
        params[key] = np.array(pz[key], dtype=np.float64, copy=True)
    _require(params["A"].shape == (4, 4) and params["C"].shape[1] == 4,
             f"PLDS params shape mismatch {animal}")

    fits_rel = meta["artifact"]
    fits_path = contract.ROOT / fits_rel
    _require(fits_path.exists(), f"missing archived fits {fits_rel}")
    fits_sha = _sha_file(fits_path)
    fits = np.load(fits_path)
    for key in ("ewma_alpha", "ewma_mubar", "ewma_halflife", "glm_a", "glm_W"):
        _require(key in fits.files, f"archived fits missing {key}")
    c1_fit = {
        "alpha": np.array(fits["ewma_alpha"], dtype=np.float64, copy=True),
        "mubar": np.array(fits["ewma_mubar"], dtype=np.float64, copy=True),
        "halflife_s": np.array(fits["ewma_halflife"], dtype=np.float64, copy=True),
    }
    c2_fit = {
        "a": np.array(fits["glm_a"], dtype=np.float64, copy=True),
        "W": np.array(fits["glm_W"], dtype=np.float64, copy=True),
    }

    fit_counts, eval_counts = hv3.load_panels(animal, res)
    fit_counts = np.asarray(fit_counts, dtype=np.int64)
    eval_counts = np.asarray(eval_counts, dtype=np.int64)
    panel_dir_rel = hv3.panel_dir(animal, res)
    fit_npy = contract.ROOT / panel_dir_rel / f"{animal}_fit_counts.npy"
    eval_npy = contract.ROOT / panel_dir_rel / f"{animal}_eval_counts.npy"
    _require(fit_npy.exists() and eval_npy.exists(),
             f"missing panel counts files {animal} {res}")
    fit_counts_sha = _sha_file(fit_npy)
    eval_counts_sha = _sha_file(eval_npy)
    _require(fit_counts.shape == (fit_bins, params["C"].shape[0]),
             f"fit counts shape mismatch {animal} {res}: {fit_counts.shape}")
    _require(eval_counts.shape == (eval_bins, params["C"].shape[0]),
             f"eval counts shape mismatch {animal} {res}: {eval_counts.shape}")
    _require(np.all(fit_counts >= 0) and np.all(eval_counts >= 0),
             f"negative counts {animal} {res}")

    arch_rel = f"artifacts/magi_hg/m6_1a/{res}/{animal}_m61a_scores.npz"
    arch_path = contract.ROOT / arch_rel
    _require(arch_path.exists(), f"missing archived v3 scores {arch_rel}")
    arch_sha = _sha_file(arch_path)

    provenance = {
        "animal": animal, "resolution": res,
        "fitmeta_path": meta_rel, "fitmeta_sha256": _sha_file(meta_path),
        "plds_fit_path": plds_rel, "plds_fit_sha256": plds_sha,
        "plds_fit_sha_verified": True,
        "fits_path": fits_rel, "fits_sha256": fits_sha,
        "panel_dir": panel_dir_rel,
        "fit_counts_path": str(fit_npy.relative_to(contract.ROOT)),
        "fit_counts_sha256": fit_counts_sha,
        "eval_counts_path": str(eval_npy.relative_to(contract.ROOT)),
        "eval_counts_sha256": eval_counts_sha,
        "archived_scores_path": arch_rel, "archived_scores_sha256": arch_sha,
        "n_units": int(params["C"].shape[0]),
        "reuse": "zero refit: PLDS params from fitmeta plds_fit_path; EWMA/GLM from archived fits npz",
    }
    return {
        "animal": animal, "res": res, "geom": geom,
        "params": params, "c1_fit": c1_fit, "c2_fit": c2_fit,
        "fit_counts": fit_counts, "eval_counts": eval_counts,
        "provenance": provenance,
        "archived_scores_path": arch_path,
        "heldout": heldout_indices(params["C"].shape[0]),
    }


def _real_origins(res: str, fit_bins: int) -> list[tuple[int, int, int]]:
    # Same construction as frozen m6_1a_horizon_v3._per_origin_indices
    bps = 20 if res == "bin50" else 4
    out = []
    for oi, origin in enumerate(hv3.ORIGINS_S):
        out.append((int(oi), int(origin), int(origin * bps - fit_bins)))
    return out


# ---------------------------------------------------------------------------
# gates (real data)
# ---------------------------------------------------------------------------

def gate_causal_panel(hist_full, params, c1_fit, c2_fit, heldout,
                      origins_r0, dt, lags, H, n_grid, mc_draws,
                      mc_seed_base, mc_seed_stride, nll, selected_oi) -> dict:
    """G-CAUSAL: mutate all counts at/after each selected origin and verify
    all arm outputs at that origin are bitwise unchanged."""
    hist_full = np.asarray(hist_full, dtype=np.int64)
    n = hist_full.shape[1]
    ar_n = np.arange(n)
    heldout = [int(h) for h in heldout]
    alpha = np.asarray(c1_fit["alpha"], dtype=np.float64)
    mubar = np.asarray(c1_fit["mubar"], dtype=np.float64)
    glm_a = np.asarray(c2_fit["a"], dtype=np.float64)
    glm_W = np.asarray(c2_fit["W"], dtype=np.float64)
    fit_bins = 440 if abs(dt - 0.25) < 1e-12 else 2200
    fit_counts = hist_full[:fit_bins]
    rows = []
    all_bits = True
    max_diff_all = 0.0
    for oi in selected_oi:
        r0 = int(origins_r0[oi])
        pert = hist_full.copy()
        pert[r0:] = (hist_full[r0:].astype(np.int64) * 5 + 13) % 997
        n_changed = int(np.sum(pert[r0:] != hist_full[r0:]))
        # Future counts are mutated in the panel fed to the filters/features;
        # predictions are evaluated against the ORIGINAL target rows so an
        # unchanged predictive distribution yields bitwise unchanged NLL.
        obs_eval = hist_full[r0:r0 + H]
        capped_eval = np.minimum(obs_eval, int(n_grid))

        # C0 from fit mean (unchanged since r0 > fit_bins)
        h0_pmf = v3.poisson_homogeneous_pmf(fit_counts.mean(axis=0) / dt, dt, int(n_grid))
        arr0 = np.empty((H, n), dtype=np.float64)
        for b in range(H):
            arr0[b] = -np.log(h0_pmf[ar_n, capped_eval[b]])

        # C1
        Sall_p = mach.ewma_states(pert, alpha, mubar)
        arr1 = _ewma_predict_nll_safe(Sall_p[r0 - 1], alpha, mubar,
                                      obs_eval, dt, int(n_grid))

        # C2
        X_p = mach.build_history_features(pert, int(lags))
        arr2 = mach.direct_multistep_nll(glm_a, glm_W, X_p[r0],
                                         obs_eval, dt, int(n_grid))

        # C4
        _, _, sm_p, sP_p = m6_plds._filter_history(
            pert.astype(np.float64), params, "poisson", dt, return_series=True)
        seed = int(mc_seed_base) + int(oi) * int(mc_seed_stride)
        res_p = m6_plds.predictive_count_pmf(
            {"params": params, "z_mean": sm_p[r0 - 1][None, :],
             "z_var": sP_p[r0 - 1][None, :, :], "arm": "poisson", "dt": dt},
            None, H, int(n_grid), seed, int(mc_draws))
        arr4 = np.empty((H, n), dtype=np.float64)
        for b in range(H):
            arr4[b] = -np.log(np.maximum(res_p[b, ar_n, capped_eval[b]], 1e-300))

        # C3 per held-out unit: recompute full mutated-panel masked filter
        arr3 = np.empty((H, len(heldout)), dtype=np.float64)
        for ui, j in enumerate(heldout):
            _, _, ms_p, Ps_p = filter_history_masked(
                pert, params, "poisson", dt, [j], return_series=True)
            pmf = single_unit_predictive_pmf(
                params, j, ms_p[r0 - 1], Ps_p[r0 - 1], dt, H, int(n_grid),
                seed, int(mc_draws))
            capped_j = capped_eval[:, j]
            arr3[:, ui] = -np.log(
                np.maximum(pmf[np.arange(H), capped_j], 1e-300))

        checks = {
            "C0": _bitwise_pair(arr0[:, heldout], nll["C0"][oi][:, heldout]),
            "C1": _bitwise_pair(arr1[:, heldout], nll["C1"][oi][:, heldout]),
            "C2": _bitwise_pair(arr2[:, heldout], nll["C2"][oi][:, heldout]),
            "C3": _bitwise_pair(arr3, nll["C3"][oi]),
            "C4": _bitwise_pair(arr4[:, heldout], nll["C4"][oi][:, heldout]),
        }
        row_bits = all(v["bitwise_equal"] for v in checks.values())
        all_bits = all_bits and row_bits
        for v in checks.values():
            if v["max_abs_diff"] is not None:
                max_diff_all = max(max_diff_all, float(v["max_abs_diff"]))
        rows.append({"oi": int(oi), "origin_r0": r0, "n_changed_cells": n_changed,
                     "all_bitwise": bool(row_bits), "arm_checks": checks})
    return {
        "type": "post_origin_counts_mutated_at_selected_origins_evaluated_on_original_targets",
        "selected_oi": [int(x) for x in selected_oi],
        "n_origins_checked": len(rows),
        "rows": rows,
        "max_abs_diff": float(max_diff_all),
        "bitwise_all": bool(all_bits and max_diff_all == 0.0),
        "pass": bool(all_bits and max_diff_all == 0.0),
    }


def gate_heldout_perturb(hist_full, params, c1_fit, c2_fit, heldout,
                         origins_r0, dt, lags, H, n_grid, mc_draws,
                         mc_seed_base, mc_seed_stride, selected_oi) -> dict:
    """E-LEAK/G-CAUSAL held-out unit perturbation:
       * perturbing held-out unit j counts leaves the j-masked filter state
         bitwise unchanged;
       * all predictions derived from that j-masked state (unit j and other
         target units) are bitwise unchanged;
       * self arms (C0/C1/C2) for other units are bitwise unchanged.
    """
    hist_full = np.asarray(hist_full, dtype=np.int64)
    T, n = hist_full.shape
    heldout = [int(h) for h in heldout]
    alpha = np.asarray(c1_fit["alpha"], dtype=np.float64)
    mubar = np.asarray(c1_fit["mubar"], dtype=np.float64)
    min_origin_r0 = int(min(origins_r0))
    n_steps = int(max(origins_r0))  # need state index r0-1 <= max-1
    rows = []
    all_ok = True
    for j in heldout:
        Yp = hist_full.copy()
        Yp[:, j] = (hist_full[:, j].astype(np.int64) * 7 + 29) % 1009
        n_changed = int(np.sum(Yp[:, j] != hist_full[:, j]))
        mfin1, Pfin1, ms1, Ps1 = filter_history_masked(
            hist_full, params, "poisson", dt, [j], return_series=True,
            n_steps=n_steps)
        mfin2, Pfin2, ms2, Ps2 = filter_history_masked(
            Yp, params, "poisson", dt, [j], return_series=True,
            n_steps=n_steps)
        state_m = _bitwise_pair(ms1, ms2)
        state_P = _bitwise_pair(Ps1, Ps2)
        fin_m = _bitwise_pair(mfin1, mfin2)
        fin_P = _bitwise_pair(Pfin1, Pfin2)
        pmf_self_checks = []
        pmf_other_checks = []
        others = [h for h in heldout if h != j][:2]
        for oi in selected_oi:
            r0 = int(origins_r0[oi])
            seed = int(mc_seed_base) + int(oi) * int(mc_seed_stride)
            p1 = single_unit_predictive_pmf(
                params, j, ms1[r0 - 1], Ps1[r0 - 1], dt, H, n_grid, seed, mc_draws)
            p2 = single_unit_predictive_pmf(
                params, j, ms2[r0 - 1], Ps2[r0 - 1], dt, H, n_grid, seed, mc_draws)
            pmf_self_checks.append({"oi": int(oi), **_bitwise_pair(p1, p2)})
            for k in others:
                pk1 = single_unit_predictive_pmf(
                    params, k, ms1[r0 - 1], Ps1[r0 - 1], dt, H, n_grid,
                    seed, mc_draws)
                pk2 = single_unit_predictive_pmf(
                    params, k, ms2[r0 - 1], Ps2[r0 - 1], dt, H, n_grid,
                    seed, mc_draws)
                pmf_other_checks.append(
                    {"oi": int(oi), "target_unit": int(k),
                     **_bitwise_pair(pk1, pk2)})
        # self-arm other-unit invariance (columns other than j)
        others_all = np.array([u for u in range(n) if u != j], dtype=int)
        S1 = mach.ewma_states(hist_full, alpha, mubar)
        S2 = mach.ewma_states(Yp, alpha, mubar)
        ewma_other = _bitwise_pair(S1[:, others_all], S2[:, others_all])
        X1 = mach.build_history_features(hist_full, int(lags))
        X2 = mach.build_history_features(Yp, int(lags))
        x_other = _bitwise_pair(X1[:, others_all, :], X2[:, others_all, :])
        # C0 other-unit fit rates
        fit_bins = 440 if abs(dt - 0.25) < 1e-12 else 2200
        r1 = hist_full[:fit_bins].mean(axis=0) / dt
        r2 = Yp[:fit_bins].mean(axis=0) / dt
        c0_other = _bitwise_pair(r1[others_all], r2[others_all])
        row_ok = bool(
            state_m["bitwise_equal"] and state_P["bitwise_equal"]
            and fin_m["bitwise_equal"] and fin_P["bitwise_equal"]
            and all(x["bitwise_equal"] for x in pmf_self_checks)
            and all(x["bitwise_equal"] for x in pmf_other_checks)
            and ewma_other["bitwise_equal"] and x_other["bitwise_equal"]
            and c0_other["bitwise_equal"])
        all_ok = all_ok and row_ok
        rows.append({
            "heldout_unit": int(j),
            "n_changed_cells": n_changed,
            "masked_state_m_series": state_m,
            "masked_state_P_series": state_P,
            "final_m": fin_m, "final_P": fin_P,
            "masked_state_self_pmf_checks": pmf_self_checks,
            "masked_state_other_target_pmf_checks": pmf_other_checks,
            "self_arm_other_units_ewma_states": ewma_other,
            "self_arm_other_units_history_features": x_other,
            "self_arm_other_units_C0_fit_rates": c0_other,
            "all_bitwise": row_ok,
        })
    return {
        "type": "heldout_unit_counts_perturbed_all_times",
        "masked_state_perturbation_invariance": all(
            r["masked_state_m_series"]["bitwise_equal"]
            and r["masked_state_P_series"]["bitwise_equal"] for r in rows),
        "masked_state_derived_predictions_invariant": all(
            all(x["bitwise_equal"] for x in r["masked_state_self_pmf_checks"])
            and all(x["bitwise_equal"] for x in r["masked_state_other_target_pmf_checks"])
            for r in rows),
        "self_arms_other_units_invariant": all(
            r["self_arm_other_units_ewma_states"]["bitwise_equal"]
            and r["self_arm_other_units_history_features"]["bitwise_equal"]
            and r["self_arm_other_units_C0_fit_rates"]["bitwise_equal"]
            for r in rows),
        "rows": rows,
        "bitwise_all": bool(all_ok),
        "pass": bool(all_ok),
    }


def gate_mask_synthetic(seed: int = 20261217) -> dict:
    """G-MASK unit test on synthetic parameters:
    unit j's emission likelihood contribution has exactly zero gradient/Hessian
    influence; j-masked filter state is bitwise invariant to perturbing y_j;
    unmasked control changes; empty mask reproduces frozen filter bitwise.
    """
    rng = np.random.default_rng(int(seed))
    k, n, T = 3, 6, 36
    A = np.eye(k) * 0.85 + rng.standard_normal((k, k)) * 0.02
    ev = np.linalg.eigvals(A)
    A *= 0.95 / max(1e-9, float(np.abs(ev).max()))
    params = {
        "A": A, "Q": np.eye(k) * 0.05, "mu0": np.zeros(k),
        "V0": np.eye(k) * 0.1,
        "C": rng.standard_normal((n, k)) * 0.4,
        "b": rng.uniform(-0.5, 0.5, n),
    }
    Y = rng.poisson(3.0, size=(T, n)).astype(np.float64)
    j = 2
    Yp = Y.copy()
    Yp[:, j] = rng.poisson(25.0, size=T).astype(np.float64)
    dt = 0.25

    _, _, ms1, Ps1 = filter_history_masked(Y, params, "poisson", dt, [j],
                                           return_series=True)
    _, _, ms2, Ps2 = filter_history_masked(Yp, params, "poisson", dt, [j],
                                           return_series=True)
    state_m = _bitwise_pair(ms1, ms2)
    state_P = _bitwise_pair(Ps1, Ps2)

    mu1, Pu1, su1, sPu1 = m6_plds._filter_history(Y, params, "poisson", dt,
                                                  return_series=True)
    mu2, Pu2, su2, sPu2 = m6_plds._filter_history(Yp, params, "poisson", dt,
                                                  return_series=True)
    unmasked_m = _bitwise_pair(su1, su2)
    unmasked_P = _bitwise_pair(sPu1, sPu2)
    unmasked_changed = bool((not unmasked_m["bitwise_equal"])
                            and float(unmasked_m["max_abs_diff"]) > 0.0)

    em = filter_history_masked(Y, params, "poisson", dt, [], return_series=True)
    ef = m6_plds._filter_history(Y, params, "poisson", dt, return_series=True)
    empty_checks = {
        "final_m": _bitwise_pair(em[0], ef[0]),
        "final_P": _bitwise_pair(em[1], ef[1]),
        "series_m": _bitwise_pair(em[2], ef[2]),
        "series_P": _bitwise_pair(em[3], ef[3]),
    }
    empty_equal = all(v["bitwise_equal"] for v in empty_checks.values())

    z = rng.normal(size=k)
    m0 = rng.normal(size=k)
    Ppre = np.eye(k) * 0.5
    Pinv = np.linalg.solve(Ppre, np.eye(k))
    g1, D1 = _masked_obs_terms(Y[5], z, m0, Pinv, params["C"], params["b"],
                               dt, [j])
    g2, D2 = _masked_obs_terms(Yp[5], z, m0, Pinv, params["C"], params["b"],
                               dt, [j])
    gf1, Df1 = _masked_obs_terms(Y[5], z, m0, Pinv, params["C"], params["b"],
                                 dt, [])
    gf2, Df2 = _masked_obs_terms(Yp[5], z, m0, Pinv, params["C"], params["b"],
                                 dt, [])
    grad_checks = {
        "masked_grad": _bitwise_pair(g1, g2),
        "masked_hess": _bitwise_pair(D1, D2),
        "full_grad_control": _bitwise_pair(gf1, gf2),
        "full_hess_control": _bitwise_pair(Df1, Df2),
        "masked_vs_full_grad": _bitwise_pair(g1, gf1),
        "masked_vs_full_hess": _bitwise_pair(D1, Df1),
    }
    onepass = bool(
        state_m["bitwise_equal"] and state_P["bitwise_equal"]
        and grad_checks["masked_grad"]["bitwise_equal"]
        and grad_checks["masked_hess"]["bitwise_equal"]
        and (not grad_checks["full_grad_control"]["bitwise_equal"])
        and (not grad_checks["masked_vs_full_grad"]["bitwise_equal"])
        and (not grad_checks["masked_vs_full_hess"]["bitwise_equal"])
        and unmasked_changed and empty_equal)
    return {
        "type": "synthetic_masked_filter_unit_test",
        "seed": int(seed), "k": k, "n_units": n, "T": T,
        "masked_unit": j,
        "masked_state_series_m": state_m,
        "masked_state_series_P": state_P,
        "unmasked_control_series_m": unmasked_m,
        "unmasked_control_series_P": unmasked_P,
        "unmasked_control_changed": unmasked_changed,
        "empty_mask_equals_frozen": empty_equal,
        "empty_mask_checks": empty_checks,
        "grad_hess_checks": grad_checks,
        "pass": onepass,
    }


# ---------------------------------------------------------------------------
# real cell
# ---------------------------------------------------------------------------

def run_real_cell(animal: str, res: str) -> dict:
    load_protocol()
    _require(animal in ANIMALS, f"unknown animal {animal}")
    _require(res in ("bin250", "bin50"), f"bad resolution {res}")
    out_dir = contract.ROOT / REAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_path = out_dir / f"{animal}_{res}_cell.json"
    npz_path = out_dir / f"{animal}_{res}_scores.npz"
    if cell_path.exists() and npz_path.exists():
        old = json.loads(cell_path.read_text())
        if (old.get("protocol_sha256") == PROTOCOL_SHA256
                and old.get("animal") == animal and old.get("resolution") == res):
            print(f"[real] skip existing {cell_path}", flush=True)
            return old
    t_all = time.time()
    assets = load_real_assets(animal, res)
    geom = assets["geom"]
    dt = float(geom["dt"])
    lags = int(geom["lags"])
    H = int(geom["horizon_bins"])
    fit_bins = int(geom["fit_bins"])
    mc_seed_base = int(geom["mc_seed_base"])
    mc_seed_stride = int(geom["mc_seed_stride"])
    params = assets["params"]
    c1_fit = assets["c1_fit"]
    c2_fit = assets["c2_fit"]
    fit_counts = assets["fit_counts"]
    eval_counts = assets["eval_counts"]
    heldout = assets["heldout"]
    hist_full = np.vstack([fit_counts, eval_counts])

    origin_triples = _real_origins(res, fit_bins)
    origins_r0_eval = [t[2] for t in origin_triples]
    origins_r0_abs = [int(fit_bins + x) for x in origins_r0_eval]
    _require(len(origins_r0_abs) == 48, "origin count mismatch")
    for r0 in origins_r0_abs:
        _require(r0 + H <= hist_full.shape[0], "origin exceeds panel")

    scored = score_panel(
        fit_counts, eval_counts, params, heldout, origins_r0_abs,
        dt, lags, H, N_GRID, MC_DRAWS, mc_seed_base, mc_seed_stride,
        c1_fit=c1_fit, c2_fit=c2_fit)
    summ = summarize_scores(scored, dt, H)
    nll = scored["nll"]

    # crosscheck against archived v3 bin250/bin50 scores (bitwise expected)
    arch = np.load(assets["archived_scores_path"])
    xchecks = {
        "C0_vs_lagmean_H0": _bitwise_pair(nll["C0"].mean(axis=2), arch["lagmean_H0"]),
        "C1_vs_unit_H1": _bitwise_pair(nll["C1"], arch["unit_H1"]),
        "C2_vs_unit_H4": _bitwise_pair(nll["C2"], arch["unit_H4"]),
        "C4_vs_unit_H3": _bitwise_pair(nll["C4"], arch["unit_H3"]),
    }
    xcheck_all = all(v["bitwise_equal"] for v in xchecks.values())

    # gates
    selected_oi = [0, 23, 47] if res == "bin250" else [0, 23, 47]
    g_causal = gate_causal_panel(
        hist_full, params, c1_fit, c2_fit, heldout, origins_r0_abs,
        dt, lags, H, N_GRID, MC_DRAWS, mc_seed_base, mc_seed_stride,
        nll, selected_oi)
    g_hold = gate_heldout_perturb(
        hist_full, params, c1_fit, c2_fit, heldout, origins_r0_abs,
        dt, lags, H, N_GRID, MC_DRAWS, mc_seed_base, mc_seed_stride,
        selected_oi)
    finite_all = bool(summ["finite_all"]
                      and np.isfinite(params["A"]).all()
                      and np.isfinite(params["C"]).all())
    g_fin = {"all_nll_finite": bool(summ["finite_all"]),
             "all_params_finite": bool(np.isfinite(params["A"]).all()
                                       and np.isfinite(params["C"]).all()),
             "pass": finite_all}

    # save held-out score arrays for resumability / gate audit
    np.savez_compressed(
        npz_path,
        origins_r0_abs=np.asarray(origins_r0_abs, dtype=np.int64),
        heldout_indices=np.asarray(heldout, dtype=np.int64),
        nll_C0_held=nll["C0"][:, :, heldout],
        nll_C1_held=nll["C1"][:, :, heldout],
        nll_C2_held=nll["C2"][:, :, heldout],
        nll_C3=nll["C3"],
        nll_C4_held=nll["C4"][:, :, heldout],
        nll_C4_full=nll["C4"],
        nll_C0_full=nll["C0"],
        nll_C1_full=nll["C1"],
        nll_C2_full=nll["C2"],
        risk1_C0=np.asarray(summ["arms"]["C0"]["risk_1s_per_heldout_unit"]),
        risk1_C1=np.asarray(summ["arms"]["C1"]["risk_1s_per_heldout_unit"]),
        risk1_C2=np.asarray(summ["arms"]["C2"]["risk_1s_per_heldout_unit"]),
        risk1_C3=np.asarray(summ["arms"]["C3"]["risk_1s_per_heldout_unit"]),
        risk1_C4=np.asarray(summ["arms"]["C4"]["risk_1s_per_heldout_unit"]),
    )

    out = {
        "schema": "magi_hg.p2_cosmoothing.real_cell.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "animal": animal,
        "resolution": res,
        "geometry": {**geom, "n_origins_used": len(origins_r0_abs),
                     "origins_s": [int(t[1]) for t in origin_triples]},
        "heldout_indices": heldout,
        "heldout_selection": "np.random.default_rng(4242).permutation(n_units)[:min(12,n_units)]",
        "provenance": assets["provenance"],
        "origins_r0_abs": origins_r0_abs,
        "arms": summ["arms"],
        "readout": summ["readout"],
        "finite_all": finite_all,
        "archived_crosscheck": {
            "path": str(assets["archived_scores_path"].relative_to(contract.ROOT)),
            "sha256": assets["provenance"]["archived_scores_sha256"],
            "checks": xchecks,
            "bitwise_all": bool(xcheck_all),
        },
        "gates": {
            "G-DATA": {
                "protocol_sha_verified": True,
                "plds_fit_sha_verified": True,
                "artifacts": assets["provenance"],
                "archived_crosscheck_bitwise_all": bool(xcheck_all),
                "pass": bool(xcheck_all),
            },
            "G-FIN": g_fin,
            "G-CAUSAL": {
                "post_origin_perturbation": g_causal,
                "heldout_unit_perturbation": g_hold,
                "pass": bool(g_causal["pass"] and g_hold["pass"]),
            },
        },
        "score_seconds": scored["seconds"],
        "seconds": round(time.time() - t_all, 2),
    }
    _write_json(cell_path, out)
    print(f"[real] {animal} {res} meanCbest-C3={out['readout']['Cbest_self_minus_C3_mean']:+.6e} "
          f"medianCbest-C3={out['readout']['Cbest_self_minus_C3_median']:+.6e} "
          f"gates: data={xcheck_all} causal={out['gates']['G-CAUSAL']['pass']} "
          f"fin={g_fin['pass']} ({out['seconds']}s) -> {cell_path}", flush=True)
    return out


# ---------------------------------------------------------------------------
# real aggregate
# ---------------------------------------------------------------------------

def _classify_cohort(a: np.ndarray) -> tuple[str, dict]:
    a = np.asarray(a, dtype=np.float64)
    med = float(np.median(a))
    npos = int(np.sum(a > 0.0))
    nneg = int(np.sum(a < 0.0))
    wx = _wilcoxon_one_sided_greater(a)
    positive = bool(med >= CEILING and npos >= 5 and wx["p_greater_exact"] <= 0.05)
    if positive:
        classification = "positive_transfer"
    elif abs(med) <= CEILING:
        classification = "zero_transfer"
    else:
        classification = "mixed"
    return classification, {
        "median": med, "mean": float(np.mean(a)),
        "n_positive": npos, "n_negative": nneg,
        "n_zero": int(np.sum(a == 0.0)), "wilcoxon": wx,
    }


def _cohort_readout(cells: dict, res: str) -> dict:
    vals = [float(cells[a]["readout"]["Cbest_self_minus_C3_mean"]) for a in ANIMALS]
    vals_med = [float(cells[a]["readout"]["Cbest_self_minus_C3_median"]) for a in ANIMALS]
    a = np.asarray(vals, dtype=np.float64)
    med = float(np.median(a))
    npos = int(np.sum(a > 0.0))
    nneg = int(np.sum(a < 0.0))
    wx = _wilcoxon_one_sided_greater(a)
    positive = bool(med >= CEILING and npos >= 5 and wx["p_greater_exact"] <= 0.05)
    if positive:
        classification = "positive_transfer"
    elif abs(med) <= CEILING:
        classification = "zero_transfer"
    else:
        classification = "mixed"
    sec_class, sec_stats = _classify_cohort(np.asarray(vals_med, dtype=np.float64))
    per_animal = {}
    for animal in ANIMALS:
        c = cells[animal]
        ro = c["readout"]
        per_animal[animal] = {
            "Cbest_self_minus_C3_primary_mean": float(ro["Cbest_self_minus_C3_mean"]),
            "Cbest_self_minus_C3_secondary_median": float(ro["Cbest_self_minus_C3_median"]),
            "Cbest_self_minus_C3_median": float(ro["Cbest_self_minus_C3_median"]),
            "Cbest_self_minus_C3_mean": float(ro["Cbest_self_minus_C3_mean"]),
            "Cbest_self_minus_C3_per_unit": ro["Cbest_self_minus_C3_per_unit"],
            "C1_minus_C3_median": float(ro["C1_minus_C3_1s"]["median"]),
            "C2_minus_C3_median": float(ro["C2_minus_C3_1s"]["median"]),
            "C0_minus_C3_median": float(ro["C0_minus_C3_1s"]["median"]),
            "C4_minus_C3_median": float(ro["C4_minus_C3_1s"]["median"]),
            "C4_minus_Cbest_self_median": float(ro["C4_minus_Cbest_self_1s"]["median"]),
            "risk_1s_median": {arm: float(c["arms"][arm]["risk_1s_median"])
                               for arm in ("C0", "C1", "C2", "C3", "C4")},
            "n_heldout": len(c["heldout_indices"]),
            "heldout_indices": c["heldout_indices"],
        }
    return {
        "resolution": res,
        "primary_stat": "per animal risk difference = mean over heldout units of "
                        "min(C1_u, C2_u) - C3_u at 1s endpoint; cohort = median over 7 animals",
        "inner_stat": "mean_over_heldout_units",
        "per_animal": per_animal,
        "cohort_median": med,
        "cohort_mean": float(np.mean(a)),
        "n_animals_positive": npos,
        "n_animals_negative": nneg,
        "n_animals_zero": int(np.sum(a == 0.0)),
        "wilcoxon_one_sided_greater_exact": wx,
        "criteria": {
            "positive_transfer": "cohort median >= +2e-4 AND >=5/7 animals positive AND one-sided exact Wilcoxon p <= 0.05",
            "zero_transfer": "cohort median within +/-2e-4",
            "mixed": "otherwise; report magnitude",
            "ceiling": CEILING,
        },
        "classification": classification,
        "secondary_within_animal_median_sensitivity": {
            "note": "within-animal median over heldout units is reported as a secondary "
                    "robustness diagnostic only; protocol primary risk difference is the mean",
            "per_animal": {a: float(cells[a]["readout"]["Cbest_self_minus_C3_median"])
                           for a in ANIMALS},
            "cohort_median": sec_stats["median"],
            "n_animals_positive": sec_stats["n_positive"],
            "wilcoxon_one_sided_greater_exact": sec_stats["wilcoxon"],
            "classification": sec_class,
        },
    }


def real_aggregate(require_bin50: bool = False) -> dict:
    proto = load_protocol()
    cells = {"bin250": {}, "bin50": {}}
    files = {"bin250": {}, "bin50": {}}
    for res in ("bin250", "bin50"):
        for animal in ANIMALS:
            p = contract.ROOT / REAL_DIR / f"{animal}_{res}_cell.json"
            npzp = contract.ROOT / REAL_DIR / f"{animal}_{res}_scores.npz"
            if not p.exists() or not npzp.exists():
                if res == "bin50" and not require_bin50:
                    continue
                raise ValueError(f"missing real cell {p}")
            c = json.loads(p.read_text())
            _require(c.get("protocol_sha256") == PROTOCOL_SHA256,
                     f"real cell protocol sha mismatch {p}")
            _require(c.get("animal") == animal and c.get("resolution") == res,
                     f"real cell identity mismatch {p}")
            cells[res][animal] = c
            files[res][animal] = {"json": str(p.relative_to(contract.ROOT)),
                                  "json_sha256": _sha_file(p),
                                  "npz": str(npzp.relative_to(contract.ROOT)),
                                  "npz_sha256": _sha_file(npzp)}
        if res == "bin50" and len(cells[res]) != len(ANIMALS):
            # record partial / skipped honestly
            print(f"[aggregate] bin50 incomplete ({len(cells[res])}/7) -> record skip", flush=True)

    cohort = {}
    for res in ("bin250", "bin50"):
        if len(cells[res]) == len(ANIMALS):
            cohort[res] = _cohort_readout(cells[res], res)
        else:
            cohort[res] = {
                "resolution": res,
                "status": "skipped_incomplete",
                "n_cells_present": len(cells[res]),
                "n_cells_required": len(ANIMALS),
                "reason": "auxiliary geometry; archived fit/panel/cell availability check failed or not run",
            }

    # gates aggregation (bin250 primary; bin50 also listed)
    gates = {}
    # G-DATA: per animal provenance + archived crosscheck + protocol sha
    data_rows = {}
    for animal in ANIMALS:
        c = cells["bin250"][animal]
        data_rows[animal] = {
            "plds_fit_sha_verified": c["provenance"]["plds_fit_sha_verified"],
            "plds_fit_sha256": c["provenance"]["plds_fit_sha256"],
            "fits_sha256": c["provenance"]["fits_sha256"],
            "fit_counts_sha256": c["provenance"]["fit_counts_sha256"],
            "eval_counts_sha256": c["provenance"]["eval_counts_sha256"],
            "archived_crosscheck_bitwise_all": c["archived_crosscheck"]["bitwise_all"],
            "archived_crosscheck_checks": c["archived_crosscheck"]["checks"],
        }
    data_pass = bool(all(v["plds_fit_sha_verified"] and v["archived_crosscheck_bitwise_all"]
                         for v in data_rows.values()))
    gates["G-DATA"] = {
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": _sha_file(contract.ROOT / PROTOCOL_PATH),
        "protocol_sha_verified": True,
        "per_animal_bin250": data_rows,
        "pass": data_pass,
    }
    # G-CAUSAL per animal
    causal_rows = {}
    causal_pass = True
    for res in ("bin250", "bin50"):
        if len(cells[res]) != len(ANIMALS):
            continue
        causal_rows[res] = {}
        for animal in ANIMALS:
            g = cells[res][animal]["gates"]["G-CAUSAL"]
            causal_rows[res][animal] = {
                "post_origin_bitwise_all": g["post_origin_perturbation"]["bitwise_all"],
                "post_origin_max_abs_diff": g["post_origin_perturbation"]["max_abs_diff"],
                "post_origin_n_checked": g["post_origin_perturbation"]["n_origins_checked"],
                "post_origin_selected_oi": g["post_origin_perturbation"]["selected_oi"],
                "heldout_perturbation_bitwise_all": g["heldout_unit_perturbation"]["bitwise_all"],
                "heldout_mask_state_invariant": g["heldout_unit_perturbation"]["masked_state_perturbation_invariance"],
                "heldout_state_derived_predictions_invariant": g["heldout_unit_perturbation"]["masked_state_derived_predictions_invariant"],
                "self_arms_other_units_invariant": g["heldout_unit_perturbation"]["self_arms_other_units_invariant"],
                "pass": bool(g["pass"]),
            }
            if res == "bin250" and not g["pass"]:
                causal_pass = False
    gates["G-CAUSAL"] = {
        "per_resolution_per_animal": causal_rows,
        "pass": bool(causal_pass),
    }
    # G-FIN
    fin_rows = {}
    fin_pass = True
    for res in ("bin250", "bin50"):
        if len(cells[res]) != len(ANIMALS):
            continue
        fin_rows[res] = {}
        for animal in ANIMALS:
            gf = cells[res][animal]["gates"]["G-FIN"]
            fin_rows[res][animal] = gf
            if res == "bin250" and not gf["pass"]:
                fin_pass = False
    gates["G-FIN"] = {"per_resolution_per_animal": fin_rows, "pass": bool(fin_pass)}
    # G-MASK synthetic unit test
    gm = gate_mask_synthetic()
    gates["G-MASK"] = gm

    doc = {
        "schema": "magi_hg.p2_cosmoothing.real_score.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": _sha_file(contract.ROOT / PROTOCOL_PATH),
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "animals": ANIMALS,
        "execution_revisions": proto.get("execution_revisions", []),
        "cell_files": files,
        "cohort": cohort,
        "primary_resolution": "bin250",
        "primary_classification": cohort["bin250"].get("classification"),
        "gates": gates,
        "all_gates_pass_bin250": bool(
            gates["G-DATA"]["pass"] and gates["G-CAUSAL"]["pass"]
            and gates["G-FIN"]["pass"] and gates["G-MASK"]["pass"]),
    }
    _write_json(contract.ROOT / REAL_SCORE_PATH, doc)
    print(f"[real-aggregate] bin250 median={cohort['bin250']['cohort_median']:+.6e} "
          f"class={cohort['bin250']['classification']} "
          f"gates(data={gates['G-DATA']['pass']},causal={gates['G-CAUSAL']['pass']},"
          f"fin={gates['G-FIN']['pass']},mask={gates['G-MASK']['pass']})",
          flush=True)
    return doc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "sim-cell", "sim-aggregate",
                                      "real-cell", "real-aggregate"])
    ap.add_argument("args", nargs="*")
    ns = ap.parse_args()
    if ns.stage == "check":
        print(json.dumps(check_protocol(), indent=1))
    elif ns.stage == "sim-cell":
        if len(ns.args) != 2:
            raise SystemExit("usage: sim-cell <S_PLDS|S_INDDRIFT|S_GLM> <seed>")
        run_sim_cell(ns.args[0], int(ns.args[1]))
    elif ns.stage == "sim-aggregate":
        sim_aggregate()
    elif ns.stage == "real-cell":
        if len(ns.args) != 2:
            raise SystemExit("usage: real-cell <animal> <bin250|bin50>")
        run_real_cell(ns.args[0], ns.args[1])
    elif ns.stage == "real-aggregate":
        real_aggregate()
    else:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
