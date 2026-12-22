"""M6-1A gate A2: simulation attribution power of the comparator arm ladder.

Two truth families, three seeds each (frozen):
  (a) PLDS-truth: linear latent (k=4), Poisson counts.  Cheap arms (H1 EWMA,
      H4 direct history) must NOT beat the true-family latent arm H3 beyond
      the frozen ceiling (+2e-4 nats/bin median) — phantom-excess ceiling.
  (b) GLM-truth: per-unit history-driven rates, no shared latent.  The
      misspecified latent arm H3 must NOT beat H4 beyond the same ceiling —
      misspecification ceiling.
Measured per endpoint and per lag at 1s/50ms scoring geometry.  All fitting
mirrors the real pipeline (PLDS fit_plds; direct multistep; EWMA selection).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import launch_contract as contract
from . import m6_plds
from . import m6_count_lds_v3 as v3
from . import m6_1a_machinery as mach
from .m6_count_lds_v3 import simulate_plds

OUT_DIR = Path("artifacts/magi_hg/m6_1a/a2")
RESULTS_PATH = Path("results/magi_hg/m6_1a_horizon_v2_gate_a2.json")

K = 4
N_UNITS = 20
T_FIT = 2200
T_EVAL = 1400
DT = 0.05
LAGS = 20
H = 40  # 2s at 50ms
N_ORIGINS = 24
ORIGIN_SPACING = 40  # 2s spacing within eval window: origins at spacing apart, horizon 40 bins
MC_DRAWS = 256
N_GRID = 200
CEILING = 2e-4
SEEDS = (101, 202, 303)


def _plds_truth(rng):
    A = np.eye(K) * 0.95 + rng.standard_normal((K, K)) * 0.03
    ev = np.linalg.eigvals(A)
    A *= 0.95 / max(1e-9, float(np.abs(ev).max()))
    Q = np.eye(K) * 0.02
    C = rng.standard_normal((N_UNITS, K)) * 0.35
    rates = np.exp(rng.uniform(np.log(0.5), np.log(30.0), N_UNITS))
    b = np.log(rates)
    return {"A": A, "Q": Q, "C": C, "b": b, "mu0": np.zeros(K), "V0": np.eye(K) * 0.05}


def _glm_truth(rng):
    """Sparse stable per-unit history kernels: negative-sum weights (burst-
    suppressive refractory-like dynamics), stationary by construction."""
    W = np.zeros((N_UNITS, LAGS))
    for i in range(N_UNITS):
        n_terms = int(rng.integers(1, 4))
        for _ in range(n_terms):
            lag = int(rng.integers(0, LAGS))
            sign = -1.0 if rng.random() < 0.7 else 1.0
            mag = float(rng.uniform(0.1, 0.5)) * sign
            W[i, lag] += mag
        # enforce strict mean-reversion: total positive feedback bounded
        pos_sum = W[i][W[i] > 0].sum()
        if pos_sum > 0.6:
            W[i][W[i] > 0] *= 0.6 / pos_sum
    rates = np.exp(rng.uniform(np.log(0.5), np.log(30.0), N_UNITS))
    a = np.log(rates) - np.log(DT)
    return {"a": a, "W": W}


def simulate_glm_panel(truth, T, dt, rng):
    Y = np.zeros((T, N_UNITS))
    Xhist = np.zeros((N_UNITS, truth["W"].shape[1]))
    for t in range(T):
        eta = truth["a"] + np.einsum('nl,nl->n', np.log1p(Xhist), truth["W"])
        mu = dt * np.exp(np.clip(eta, -30, 30))
        Y[t] = rng.poisson(mu)
        Xhist = np.vstack([Y[t][None, :], Xhist[:-1]])
    return Y


def gate_score_panel(Yfit, Yev, params_plds, seedbase) -> dict:
    """Fit comparator arms on Yfit, score all arms at origins over Yev.
    Returns per-arm mean NLL per lag + endpoints at 1s."""
    dt = DT
    # arm fits
    ewma = mach.ewma_select_halflife(Yfit, dt)
    glm = mach.fit_direct_multistep(Yfit, dt, LAGS, H)
    h5 = mach.fit_h5_direct(Yfit, params_plds, dt, LAGS, H)

    fit_bins = Yfit.shape[0]
    hist_full = np.vstack([Yfit, Yev])
    _, _, sm, sP = m6_plds._filter_history(hist_full.astype(np.float64), params_plds,
                                           'poisson', dt, return_series=True)
    Xfull = mach.build_history_features(hist_full, LAGS)
    Sall = mach.ewma_states(hist_full, ewma["alpha"], ewma["mubar"])
    sl_pmf = None

    n = N_UNITS
    arms = ["H0", "H1", "H3", "H4", "H5"]
    lag_nll = {a: np.zeros((N_ORIGINS, H)) for a in arms}
    rates_h0 = Yfit.mean(axis=0) / dt
    h0_pmf = v3.poisson_homogeneous_pmf(rates_h0, dt, N_GRID)

    starts = np.arange(0, N_ORIGINS) * ORIGIN_SPACING
    for oi, start in enumerate(starts):
        r0 = fit_bins + start  # absolute row of the origin bin
        if r0 + H > hist_full.shape[0]:
            raise ValueError("panel too short for origin grid")
        obs_rows = hist_full[r0:r0 + H].astype(np.int64)
        capped_obs = np.minimum(obs_rows, N_GRID)
        state_idx = r0 - 1
        x_origin = Xfull[r0]
        seed = seedbase + oi * 7919

        nll_h0 = np.zeros((H, n))
        for b in range(H):
            nll_h0[b] = -np.log(h0_pmf[np.arange(n), capped_obs[b]])
        lag_nll["H0"][oi] = nll_h0.mean(axis=1)

        nll_h1 = mach.ewma_predict_nll(Sall[state_idx], ewma["alpha"], ewma["mubar"],
                                       obs_rows, dt, N_GRID)
        lag_nll["H1"][oi] = nll_h1.mean(axis=1)

        res_p = m6_plds.predictive_count_pmf(
            {"params": params_plds, "z_mean": sm[state_idx][None, :], "z_var": sP[state_idx][None, :, :],
             "arm": 'poisson', "dt": dt}, None, H, N_GRID, seed, MC_DRAWS)
        nll_h3 = np.zeros((H, n))
        for b in range(H):
            nll_h3[b] = -np.log(np.maximum(res_p[b, np.arange(n), capped_obs[b]], 1e-300))
        lag_nll["H3"][oi] = nll_h3.mean(axis=1)

        lag_nll["H4"][oi] = mach.direct_multistep_nll(
            glm["a"], glm["W"], x_origin, obs_rows, dt, N_GRID).mean(axis=1)
        lag_nll["H5"][oi] = mach.h5_direct_nll(
            params_plds, h5["W"], sm[state_idx], x_origin, obs_rows, dt, N_GRID).mean(axis=1)

    h1s = int(round(1.0 / dt))
    out = {"per_lag": {a: lag_nll[a].mean(axis=0).tolist() for a in arms},
           "mean_nll_1s": {a: float(lag_nll[a][:, :h1s].mean()) for a in arms}}
    out["endpoints_1s"] = {
        "H3_minus_H1": out["mean_nll_1s"]["H3"] - out["mean_nll_1s"]["H1"],
        "H3_minus_H4": out["mean_nll_1s"]["H3"] - out["mean_nll_1s"]["H4"],
        "H4_minus_H1": out["mean_nll_1s"]["H4"] - out["mean_nll_1s"]["H1"],
        "H5_minus_H3": out["mean_nll_1s"]["H5"] - out["mean_nll_1s"]["H3"],
    }
    return out


def run_cell(seed: int, truth_kind: str) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    if truth_kind == "plds":
        truth = _plds_truth(rng)
        Y, zt = simulate_plds(truth, T_FIT + T_EVAL, DT, seed + 7)
    else:
        truth = _glm_truth(rng)
        Y = simulate_glm_panel(truth, T_FIT + T_EVAL, DT, rng)
    Y = np.asarray(Y, dtype=np.int64)
    Yfit, Yev = Y[:T_FIT], Y[T_FIT:]

    # PLDS fit mirrors the real pipeline (P arm)
    emcfg = {"max_iterations": 50, "rel_tol": 1e-5}
    res = m6_plds.fit_plds(Yfit.astype(np.float64), K, DT, 'poisson', emcfg,
                           np.random.default_rng(seed + 13))
    params = res["params"]
    scored = gate_score_panel(Yfit, Yev, params, seedbase=seed * 1000 + 17)
    return {"seed": seed, "truth": truth_kind, "scored": scored,
            "em_iterations": int(res.get("em_iterations", -1)),
            "seconds": round(time.time() - t0, 1)}


def worker_main(seed: int, truth_kind: str):
    out = run_cell(seed, truth_kind)
    d = contract.ROOT / OUT_DIR
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"a2_{truth_kind}_s{seed}.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[a2] {truth_kind} seed {seed} done in {out['seconds']}s", flush=True)


def aggregate() -> dict:
    d = contract.ROOT / OUT_DIR
    rows = []
    for truth in ("plds", "glm"):
        for seed in SEEDS:
            p = d / f"a2_{truth}_s{seed}.json"
            if p.exists():
                rows.append(json.loads(p.read_text()))
    verdicts = {}
    for truth in ("plds", "glm"):
        sub = [r for r in rows if r["truth"] == truth]
        if not sub:
            continue
        if truth == "plds":
            # cheap arms must NOT beat H3 beyond ceiling: advantage of cheap arm = H3 - cheap > 0
            med_h1 = float(np.median([-r["scored"]["endpoints_1s"]["H3_minus_H1"] for r in sub]))
            med_h4 = float(np.median([-r["scored"]["endpoints_1s"]["H3_minus_H4"] for r in sub]))
            verdicts["plds"] = {
                "cheap_arm_advantage_over_H3": {"H1_median": med_h1, "H4_median": med_h4},
                "ceiling": CEILING,
                "pass": bool(med_h1 <= CEILING and med_h4 <= CEILING),
                "per_seed_endpoints": {str(r["seed"]): r["scored"]["endpoints_1s"] for r in sub},
                "per_lag_advantage_H4": {
                    "median": (np.median([np.array(r["scored"]["per_lag"]["H3"]) - np.array(r["scored"]["per_lag"]["H4"]) for r in sub], axis=0) * -1).tolist()
                },
            }
        else:
            med = float(np.median([r["scored"]["endpoints_1s"]["H3_minus_H4"] for r in sub]))
            verdicts["glm"] = {
                "H3_advantage_over_H4_median": med,
                "ceiling": CEILING,
                "pass": bool(med <= CEILING),
                "per_seed_endpoints": {str(r["seed"]): r["scored"]["endpoints_1s"] for r in sub},
            }
    overall = all(v.get("pass", False) for v in verdicts.values()) and len(verdicts) == 2
    doc = {"schema": "magi_hg.m6_1a.gate_a2.v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "n_seeds": len(SEEDS), "verdicts": verdicts, "gate_pass": overall,
           "note": "phantom-excess ceiling: cheap arms beating true latent (plds-truth); "
                   "misspecification ceiling: latent beating true history (glm-truth)"}
    out_path = contract.ROOT / RESULTS_PATH
    out_path.write_text(json.dumps(doc, indent=1) + "\n")
    print("gate_pass:", overall, "wrote", out_path)
    return doc


def main():
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "cell":
        worker_main(int(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) >= 2 and sys.argv[1] == "aggregate":
        aggregate()
    else:
        print("usage: cell <seed> <plds|glm> | aggregate", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
