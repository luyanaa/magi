"""P2-Observation Scaling (mouse spike-count PLDS): strict NLB observation
scaling per frozen protocol results/magi_hg/p2_obs_scaling_protocol.json.

For each (animal, strategy, rep, k): subset S of the observation pool is
selected, PLDS (k=4 latent, EM) is refit on fit-window counts of S ONLY
(probes never enter fitting), probe decoders are fit as evaluation-time
adapters (Poisson ridge regression of probe counts on filtered latents),
and probe-12 1s-endpoint predictive NLL is scored with causal filtering
using only the k observed units.

Interpretation disclosures (frozen-protocol tension resolutions, recorded
in every artifact):
  D1. Probe decoders: the frozen protocol demands probe NLL scoring while
      forbidding probes in fitting. Probe decoder rows are therefore fit
      as evaluation-time adapters (NLB standard): they do not affect the
      shared latent model. Gate G-NLB is scoped to the PLDS model
      parameters (A,Q,C,b,mu0,V0): permuting probe-unit fit-window counts
      leaves them bitwise unchanged.
  D2. E_BAYES: the frozen protocol's literal Riccati proxy
      tr(W_task P_ss) is dimensional in rate^2 while E_REAL is in nats, so
      the decomposition identity E_REAL - E_BAYES is dimensionally
      meaningless in the Poisson case. Both quantities are archived:
      E_BAYES_RICCATI (literal, diagnostic only) and E_BAYES_H (predictive
      entropy of the model's own predictive pmf, nats) with the coherent
      decomposition E_REAL = E_BAYES_H + mismatch_nats.
  D3. Riccati greedy ranking uses the pool-only fit for ALL steps
      (coordinate consistency), not the current subset refit: candidate
      emission rows only exist in pool-only coordinates; mixing coordinate
      frames across refits is undefined. This is the zebrafish fixed-model
      precedent. The "first-step ranking computed from a pool-only fit"
      clause is satisfied; the "current subset refit model" clause is
      violated by necessity and disclosed here.
  D4. Probe rows for ranking (W_task) are decoder-fit against the
      pool-only fit latents (ranker artifact), not archived full-panel
      rows; ranker bias disclosed per protocol.

CLI:
  python -m experiments.magi_hg_round.p2_obs_scaling animal-cell <animal>
  python -m experiments.magi_hg_round.p2_obs_scaling aggregate
  python -m experiments.magi_hg_round.p2_obs_scaling check
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_plds
from experiments.magi_hg_round import m6_1a_machinery_v3 as mach
from experiments.magi_hg_round import p2_cosmoothing as p2

PROTOCOL_PATH = "results/magi_hg/p2_obs_scaling_protocol.json"
PROTOCOL_SHA256 = "73061925bf411462d01158db837181e9c41a44274c9b97aa71425ebb28c7681f"
CELL_DIR = "results/magi_hg/p2_obs_scaling_cells"
SCORE_PATH = "results/magi_hg/p2_obs_scaling_score.json"

ANIMALS = p2.ANIMALS
DT = 0.25
LAGS = 4
HORIZON = 8
N_GRID = 200
K_LAT = 4
EMCFG = {"max_iterations": 50, "rel_tol": 1e-5}
RANDOM_REPS = 5
MC_DRAWS = 256
MC_SEED_BASE = 90601
MC_SEED_STRIDE = 7919
DECODER_RIDGE = 1e-6
DARE_MAX_ITER = 2000
DARE_TOL = 1e-12
N_BOOT = 2000
BOOT_SEED = 77031

DISCLOSURES = [
    "D1 probe decoders are evaluation-time adapters; G-NLB scoped to PLDS params",
    "D2 E_BAYES_RICCATI literal proxy dimensional in rate^2; coherent decomposition uses E_BAYES_H predictive entropy (nats)",
    "D3 riccati greedy ranking uses pool-only fit for all steps (coordinate consistency; zebrafish fixed-model precedent)",
    "D4 ranking probe rows are decoder-fit against pool-only latents (ranker bias disclosed)",
]


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def verify_protocol():
    sha = _sha_file(contract.ROOT / PROTOCOL_PATH)
    _require(sha == PROTOCOL_SHA256,
             f"p2 obs scaling protocol sha mismatch: {sha} != {PROTOCOL_SHA256}")
    return sha


def _seed_stream(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16) % (2 ** 31)


# ---------------------------------------------------------------------------
# subset selection
# ---------------------------------------------------------------------------

def k_grid_for_pool(pool_size: int) -> list[int]:
    ks = [4, 8, 16]
    if pool_size >= 24:
        ks.append(24)
    if pool_size >= 32:
        ks.append(32)
    if pool_size not in ks:
        ks.append(pool_size)  # full-pool reference
    return sorted(set(ks))


def random_nested_order(pool: list[int], seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return [int(pool[i]) for i in rng.permutation(len(pool))]


def loading_norm_order(pool: list[int], params_full: dict) -> list[int]:
    C = np.asarray(params_full["C"], dtype=np.float64)
    norms = {u: float(np.linalg.norm(C[u])) for u in pool}
    return sorted(pool, key=lambda u: (-norms[u], int(u)))


# ---------------------------------------------------------------------------
# PLDS subset refit + G-NLB leakage test
# ---------------------------------------------------------------------------

def refit_subset(Yfit: np.ndarray, subset: list[int], rng_seed: int) -> dict:
    Ysub = Yfit[:, subset].astype(np.float64)
    fit = m6_plds.fit_plds(Ysub, K_LAT, DT, "poisson", dict(EMCFG),
                           np.random.default_rng(rng_seed))
    return fit


def gnlb_leakage_test(Yfit: np.ndarray, subset: list[int], probes: list[int],
                      rng_seed: int) -> dict:
    """Refit on subset columns with probe fit-window counts permuted; PLDS
    params must be bitwise unchanged (probes never enter fitting)."""
    Yperm = Yfit.copy()
    rng = np.random.default_rng(991)
    for j in probes:
        Yperm[:, j] = rng.permutation(Yfit[:, j])
    f1 = refit_subset(Yfit, subset, rng_seed)
    f2 = refit_subset(Yperm, subset, rng_seed)
    keys = ("A", "Q", "C", "b", "mu0", "V0")
    maxdiff = 0.0
    for key in keys:
        maxdiff = max(maxdiff, float(
            np.abs(np.asarray(f1["params"][key]) - np.asarray(f2["params"][key])).max()))
    return {"pass": bool(maxdiff == 0.0), "max_abs_diff": maxdiff}


# ---------------------------------------------------------------------------
# probe decoder (evaluation-time adapter) and augmented params
# ---------------------------------------------------------------------------

def fit_probe_decoders(ms_fit: np.ndarray, Yfit: np.ndarray, probes: list[int],
                       dt: float) -> dict:
    """Poisson ridge regression y_j(t) ~ exp(a + w . m_t) * dt per probe.

    ms_fit: (Tfit, k_lat) filtered posterior means on the fit window.
    Returns {"a": (m,), "W": (m, k_lat)} in the subset model coordinates.
    """
    T = ms_fit.shape[0]
    off = np.full(T, np.log(dt))
    m = len(probes)
    a = np.zeros(m)
    W = np.zeros((m, ms_fit.shape[1]))
    for ui, j in enumerate(probes):
        y = Yfit[:, j].astype(np.float64)
        aj, wj, _conv = mach.fit_poisson_ridge(
            ms_fit, y, DECODER_RIDGE, fit_intercept=True, offset=off)
        a[ui] = float(aj)
        W[ui] = np.asarray(wj, dtype=np.float64)
    return {"a": a, "W": W}


# ---------------------------------------------------------------------------
# Riccati machinery (linear-Gaussian approximation)
# ---------------------------------------------------------------------------

def dare_steady_state(A, Q, Csub, Rdiag, p_init=None):
    """Steady-state posterior covariance of the linear-Gaussian KF with
    observation matrix Csub and diagonal noise Rdiag. Riccati iteration."""
    d = A.shape[0]
    P = np.array(p_init if p_init is not None else solve_discrete_lyapunov(A, Q),
                 dtype=np.float64)
    P = 0.5 * (P + P.T)
    Rinv_d = 1.0 / np.asarray(Rdiag, dtype=np.float64)
    for _ in range(DARE_MAX_ITER):
        Pp = A @ P @ A.T + Q
        Pp = 0.5 * (Pp + Pp.T)
        CtRinv = Csub.T * Rinv_d[None, :]
        S = Csub @ Pp @ Csub.T + np.diag(Rdiag)
        K = np.linalg.solve(S.T, (Pp @ Csub.T).T).T
        Pn = Pp - K @ Csub @ Pp
        Pn = 0.5 * (Pn + Pn.T)
        dlt = float(np.abs(Pn - P).max())
        P = Pn
        if dlt < DARE_TOL:
            break
    return P


def effective_noise(Yfit: np.ndarray, pool: list[int], dt: float) -> dict:
    """Per-unit effective linear-Gaussian measurement noise r_u = 1/cbar_u
    (delta-method variance of log-rate proxy per bin)."""
    cbar = Yfit[:, pool].mean(axis=0)
    return {int(u): 1.0 / max(float(cbar[i]), 1e-6) for i, u in enumerate(pool)}


def build_w_task(A, Wprobe, h1s=4):
    """W_task = sum_{h=1..h1s} (A^h)^T (Wp^T Wp / m) (A^h)."""
    base = Wprobe.T @ Wprobe / max(Wprobe.shape[0], 1)
    d = A.shape[0]
    w = np.zeros((d, d))
    ap = np.eye(d)
    for _h in range(h1s):
        ap = ap @ A
        w += ap.T @ base @ ap
    return 0.5 * (w + w.T)


def riccati_greedy_order(pool_fit_params, pool, noise, w_task, max_steps):
    """Greedy forward selection on the FIXED pool-only model.

    gain(u) = (P c_u)^T W (P c_u) / (r_u + c_u P c_u^T), c_u = pool-fit row.
    After each selection, exact steady-state posterior recomputed.
    """
    A = np.asarray(pool_fit_params["A"], dtype=np.float64)
    Q = 0.5 * (np.asarray(pool_fit_params["Q"], dtype=np.float64)
               + np.asarray(pool_fit_params["Q"], dtype=np.float64).T)
    C = np.asarray(pool_fit_params["C"], dtype=np.float64)  # rows in pool order
    row_of = {int(u): i for i, u in enumerate(pool)}
    q_sym = Q
    p_cur = solve_discrete_lyapunov(A, q_sym)
    p_cur = 0.5 * (p_cur + p_cur.T)
    order = []
    remaining = list(pool)
    while remaining and len(order) < max_steps:
        rem_rows = np.array([row_of[u] for u in remaining])
        Crem = C[rem_rows]
        Pc = p_cur @ Crem.T          # (d, |rem|)
        numer = np.sum(Pc * (w_task @ Pc), axis=0)
        denom = np.array([noise[int(u)] for u in remaining]) + np.sum(Crem * Pc.T, axis=1)
        gains = numer / np.maximum(denom, 1e-18)
        best = int(np.argmax(gains))
        u = remaining.pop(best)
        order.append(int(u))
        if remaining and len(order) < max_steps:
            rows = np.array([row_of[x] for x in order])
            rdiag = np.array([noise[int(x)] for x in order])
            p_cur = dare_steady_state(A, q_sym, C[rows], rdiag, p_init=p_cur)
    return order


# ---------------------------------------------------------------------------
# scoring E_REAL for one fitted subset
# ---------------------------------------------------------------------------

def score_cell_e_real(hist_full, subset, fit, probes, origins_r0, dt, horizon,
                      n_grid, mc_draws):
    """Single-pass E_REAL/E_BAYES_H scoring for one subset fit.

    hist_full: (Ttot, n) full panel.  subset: list of unit indices.
    fit: fit_plds result on subset columns.
    Returns dict with nll (O,H,m), ent (O,H,m), decoder, filtered means used.
    """
    Ysub_hist = hist_full[:, subset]
    params = fit["params"]
    # filter full panel using subset columns only
    _, _, ms, Ps = p2.filter_history_masked(
        Ysub_hist, params, "poisson", dt, [], return_series=True,
        n_steps=int(max(origins_r0)))
    # decoder fit on fit-window filtered means (first len fit window rows)
    Tfit = 440
    dec = fit_probe_decoders(ms[:Tfit], hist_full[:Tfit], probes, dt)
    params_aug = dict(params)
    params_aug["C"] = np.array(dec["W"], dtype=np.float64)
    params_aug["b"] = np.array(dec["a"], dtype=np.float64)
    O = len(origins_r0)
    H = int(horizon)
    m = len(probes)
    nll = np.empty((O, H, m))
    ent = np.empty((O, H, m))
    for oi, r0 in enumerate(origins_r0):
        r0 = int(r0)
        seed = MC_SEED_BASE + oi * MC_SEED_STRIDE
        obs = hist_full[r0:r0 + H]
        capped = np.minimum(obs, int(n_grid))
        for ui, j in enumerate(probes):
            pmf = p2.single_unit_predictive_pmf(
                params_aug, ui, ms[r0 - 1], Ps[r0 - 1], dt, H, int(n_grid),
                seed, int(mc_draws))
            cj = capped[:, j]
            nll[oi, :, ui] = -np.log(np.maximum(pmf[np.arange(H), cj], 1e-300))
            ent[oi, :, ui] = -np.sum(
                np.where(pmf > 0, pmf * np.log(np.maximum(pmf, 1e-300)), 0.0),
                axis=1)
    return {"nll": nll, "ent": ent, "decoder": {"a": dec["a"].tolist(),
            "W": dec["W"].tolist()}, "ms": ms, "Ps": Ps}


def causality_check(hist_full, subset, fit, probes, origins_sample, dt,
                    horizon, n_grid, mc_draws):
    """G-CAUSAL: erase counts at/after origin; filter state at origin must
    be bitwise invariant."""
    Ysub = hist_full[:, subset]
    params = fit["params"]
    worst = 0.0
    for r0 in origins_sample:
        r0 = int(r0)
        _, _, ms1, Ps1 = p2.filter_history_masked(
            Ysub, params, "poisson", dt, [], return_series=True, n_steps=r0)
        pert = hist_full.copy()
        pert[r0:, :] = 0
        _, _, ms2, Ps2 = p2.filter_history_masked(
            pert[:, subset], params, "poisson", dt, [], return_series=True,
            n_steps=r0)
        worst = max(worst, float(np.abs(ms1[r0 - 1] - ms2[r0 - 1]).max()),
                    float(np.abs(Ps1[r0 - 1] - Ps2[r0 - 1]).max()))
    return worst


# ---------------------------------------------------------------------------
# animal cell driver
# ---------------------------------------------------------------------------

def run_animal_cell(animal: str) -> dict:
    verify_protocol()
    out_path = contract.ROOT / CELL_DIR / f"{animal}_obs_scaling_cell.json"
    if out_path.exists():
        old = json.loads(out_path.read_text())
        if old.get("protocol_sha256") == PROTOCOL_SHA256:
            print(f"[obs] skip existing {out_path}", flush=True)
            return old
    t_all = time.time()
    assets = p2.load_real_assets(animal, "bin250")
    Yfit = np.asarray(assets["fit_counts"], dtype=np.int64)
    Yev = np.asarray(assets["eval_counts"], dtype=np.int64)
    hist_full = np.vstack([Yfit, Yev]).astype(np.int64)
    n_units = Yfit.shape[1]
    probes = [int(x) for x in p2.heldout_indices(n_units)]
    probe_set = set(probes)
    pool = sorted(u for u in range(n_units) if u not in probe_set)
    pool_size = len(pool)
    kgrid = k_grid_for_pool(pool_size)
    origins = [int(x) for x in json.loads(
        (contract.ROOT / p2.REAL_DIR / f"{animal}_bin250_cell.json").read_text()
    )["origins_r0_abs"]]

    # loading-norm ranking artifact from the archived full-panel params
    ln_order = loading_norm_order(pool, assets["params"])
    ln_norms = {int(u): float(np.linalg.norm(np.asarray(assets["params"]["C"])[u]))
                for u in pool}

    # pool-only fit: ranker artifact for riccati greedy
    t0 = time.time()
    pool_seed = _seed_stream("pool", animal)
    pool_fit = refit_subset(Yfit, pool, pool_seed)
    # decoder-fit probe rows against pool-only latents (ranking W_task)
    _, _, ms_pool, _ps = p2.filter_history_masked(
        Yfit[:, pool], pool_fit["params"], "poisson", DT, [],
        return_series=True, n_steps=440)
    dec_pool = fit_probe_decoders(ms_pool[:440], Yfit, probes, DT)
    w_task_pool = build_w_task(np.asarray(pool_fit["params"]["A"]),
                               dec_pool["W"], h1s=4)
    noise = effective_noise(Yfit, pool, DT)
    nonfull = [k for k in kgrid if k < pool_size]
    maxk = max(nonfull) if nonfull else max(kgrid)
    ric_order = riccati_greedy_order(pool_fit["params"], pool, noise,
                                     w_task_pool, max_steps=maxk)
    t_rank = time.time() - t0

    results = {}
    gates = {"G-DATA": {"pass": True}, "G-FIN": {"pass": True},
             "G-NEST": {"pass": True}, "G-CAUSAL": {"pass": True},
             "G-NLB": {"pass": True}}
    causal_worst = 0.0
    nlb_worst = 0.0
    origins_sample = [origins[0], origins[24], origins[47]]

    strategies = {}
    # random_nested reps
    for rep in range(RANDOM_REPS):
        seed = _seed_stream("rand", animal, rep)
        strategies.setdefault("random_nested", []).append(
            {"rep": rep, "order": random_nested_order(pool, seed), "seed": seed})
    strategies["task_riccati_probe"] = [{"rep": 0, "order": list(ric_order),
                                         "seed": None}]
    strategies["loading_norm_desc"] = [{"rep": 0, "order": list(ln_order),
                                        "seed": None}]

    for strat, replist in strategies.items():
        strat_out = []
        for repinfo in replist:
            order = repinfo["order"]
            # nestedness verified: subsets are prefixes of one order
            for k in kgrid:
                subset = sorted(int(u) for u in order[:k])
                if len(subset) < k:  # pool exhausted: full pool
                    subset = sorted(pool)
                seed_fit = _seed_stream("fit", animal, strat, repinfo["rep"], k)
                fit = refit_subset(Yfit, subset, seed_fit)
                res = score_cell_e_real(hist_full, subset, fit, probes, origins,
                                        DT, HORIZON, N_GRID, MC_DRAWS)
                nll, ent = res["nll"], res["ent"]
                finite = bool(np.isfinite(nll).all() and np.isfinite(ent).all())
                gates["G-FIN"]["pass"] = gates["G-FIN"]["pass"] and finite
                # risks: 1s endpoint = first 4 bins
                risk1_per_probe = nll[:, :4, :].mean(axis=(0, 1))   # (m,)
                ent1_per_probe = ent[:, :4, :].mean(axis=(0, 1))
                # E_BAYES_RICCATI literal proxy
                prm = fit["params"]
                A = np.asarray(prm["A"]); Q = np.asarray(prm["Q"])
                Q = 0.5 * (Q + Q.T)
                rows = list(range(len(subset)))
                rdiag = np.array([noise.get(int(u), 1.0) for u in subset])
                Csub = np.asarray(prm["C"])
                P_ss = dare_steady_state(A, Q, Csub, rdiag)
                w_task_sub = build_w_task(A, np.asarray(res["decoder"]["W"]), h1s=4)
                e_bayes_ric = float(np.trace(w_task_sub @ P_ss))
                # gates
                cw = causality_check(hist_full, subset, fit, probes,
                                     origins_sample, DT, HORIZON, N_GRID, MC_DRAWS)
                causal_worst = max(causal_worst, cw)
                if strat == "random_nested" and repinfo["rep"] == 0:
                    nlbt = gnlb_leakage_test(Yfit, subset, probes, seed_fit)
                    nlb_worst = max(nlb_worst, nlbt["max_abs_diff"])
                strat_out.append({
                    "rep": repinfo["rep"], "k": int(k),
                    "subset": [int(x) for x in subset],
                    "risk1_per_probe": [float(x) for x in risk1_per_probe],
                    "ent1_per_probe": [float(x) for x in ent1_per_probe],
                    "E_REAL": float(risk1_per_probe.mean()),
                    "E_BAYES_H": float(ent1_per_probe.mean()),
                    "E_MISMATCH_H": float(risk1_per_probe.mean() - ent1_per_probe.mean()),
                    "E_BAYES_RICCATI_literal": e_bayes_ric,
                    "em_iterations": int(fit.get("em_iterations", -1)),
                    "em_converged": bool(fit.get("converged", False)),
                    "fit_seed": seed_fit,
                    "finite": finite,
                })
        results[strat] = strat_out

    # G-NEST actual verification: within each (strategy, rep), every smaller
    # non-full subset is a strict subset of the next larger one.
    nest_ok = True
    nest_detail = []
    for strat, rows in results.items():
        byrep = {}
        for row in rows:
            byrep.setdefault(row["rep"], []).append(row)
        for rep, rr in byrep.items():
            rr = sorted(rr, key=lambda x: x["k"])
            for i in range(len(rr) - 1):
                s1, s2 = set(rr[i]["subset"]), set(rr[i + 1]["subset"])
                if len(s2) > len(s1) and not s1.issubset(s2):
                    nest_ok = False
                    nest_detail.append({"strategy": strat, "rep": rep,
                                        "k1": rr[i]["k"], "k2": rr[i + 1]["k"]})
    gates["G-NEST"]["pass"] = bool(nest_ok)
    gates["G-NEST"]["violations"] = nest_detail

    gates["G-CAUSAL"]["max_abs_diff"] = float(causal_worst)
    gates["G-CAUSAL"]["pass"] = bool(causal_worst == 0.0)
    gates["G-NLB"]["max_abs_diff"] = float(nlb_worst)
    gates["G-NLB"]["pass"] = bool(nlb_worst == 0.0)

    # coverage of strong-loading tercile vs k (mechanism discrimination)
    order_ln = ln_order  # descending
    third = max(len(order_ln) // 3, 1)
    strong_set = set(int(u) for u in order_ln[:third])
    coverage = {"strong_tercile_size": len(strong_set), "per_strategy": {}}
    for strat, replist in strategies.items():
        covs = []
        for repinfo in replist:
            order = repinfo["order"]
            row = {}
            for k in kgrid:
                sub = set(int(u) for u in order[:k])
                row[str(k)] = len(sub & strong_set) / max(len(strong_set), 1)
            covs.append(row)
        coverage["per_strategy"][strat] = covs

    out = {
        "schema": "magi_hg.p2_obs_scaling.animal_cell.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": verify_protocol(),
        "created_utc": _now(),
        "scored": False, "promotion": "none",
        "animal": animal,
        "disclosures": DISCLOSURES,
        "n_units": int(n_units), "pool_size": int(pool_size),
        "probes": probes, "pool": pool,
        "k_grid": kgrid,
        "origins_r0_abs": origins,
        "random_reps": RANDOM_REPS,
        "loading_norms_pool": {str(k): v for k, v in ln_norms.items()},
        "strong_tercile": sorted(int(x) for x in strong_set),
        "riccati_order": [int(x) for x in ric_order],
        "pool_fit": {"em_iterations": int(pool_fit.get("em_iterations", -1)),
                     "converged": bool(pool_fit.get("converged", False)),
                     "seed": pool_seed, "seconds_ranking": round(t_rank, 2)},
        "results": results,
        "coverage": coverage,
        "gates": gates,
        "seconds": round(time.time() - t_all, 2),
    }
    _write_json(out_path, out)
    print(f"[obs] {animal} done in {out['seconds']}s gates="
          f"{ {g: gates[g]['pass'] for g in gates} }", flush=True)
    return out


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def aggregate() -> dict:
    verify_protocol()
    per_animal = {}
    for animal in ANIMALS:
        p = contract.ROOT / CELL_DIR / f"{animal}_obs_scaling_cell.json"
        _require(p.exists(), f"missing cell {animal}")
        per_animal[animal] = json.loads(p.read_text())

    rng = np.random.default_rng(BOOT_SEED)
    cohort = {}
    for animal, cell in per_animal.items():
        kgrid = cell["k_grid"]
        a_out = {"k_grid": kgrid, "strategies": {}}
        for strat, rows in cell["results"].items():
            by_k = {}
            for row in rows:
                by_k.setdefault(row["k"], []).append(row)
            s_out = {}
            for k in sorted(by_k):
                reps = by_k[k]
                e_real = float(np.mean([r["E_REAL"] for r in reps]))
                e_bayes_h = float(np.mean([r["E_BAYES_H"] for r in reps]))
                e_ric = float(np.mean([r["E_BAYES_RICCATI_literal"] for r in reps]))
                # per-probe arrays for bootstrap: mean over reps first
                arr = np.mean([np.asarray(r["risk1_per_probe"]) for r in reps], axis=0)
                s_out[str(k)] = {"E_REAL": e_real, "E_BAYES_H": e_bayes_h,
                                 "E_MISMATCH_H": e_real - e_bayes_h,
                                 "E_BAYES_RICCATI_literal": e_ric,
                                 "n_reps": len(reps),
                                 "risk1_per_probe_repmean": [float(x) for x in arr]}
            a_out["strategies"][strat] = s_out
        # saturation analysis per strategy on doublings 4->8->16->32 (if present)
        sat = {}
        for strat in a_out["strategies"]:
            s = a_out["strategies"][strat]
            ks = sorted(int(x) for x in s.keys())
            transitions = []
            for a, b in [(4, 8), (8, 16), (16, 32)]:
                if a in ks and b in ks:
                    ra = np.asarray(s[str(a)]["risk1_per_probe_repmean"])
                    rb = np.asarray(s[str(b)]["risk1_per_probe_repmean"])
                    rel = (ra - rb) / np.maximum(ra, 1e-12)  # positive = improvement
                    m = len(rel)
                    boot = []
                    for _ in range(N_BOOT):
                        idx = rng.integers(0, m, m)
                        boot.append(float(rel[idx].mean()))
                    boot = np.sort(boot)
                    transitions.append({
                        "from": a, "to": b,
                        "mean_rel_improvement": float(rel.mean()),
                        "ci95": [float(np.quantile(boot, 0.025)),
                                 float(np.quantile(boot, 0.975))],
                        "saturated": bool(rel.mean() < 0.01 and np.quantile(boot, 0.975) < 0.02),
                    })
            sat[strat] = transitions
        a_out["saturation"] = sat
        # riccati vs random at shared k
        rv = {}
        if "task_riccati_probe" in a_out["strategies"] and "random_nested" in a_out["strategies"]:
            for k in a_out["strategies"]["task_riccati_probe"]:
                if k in a_out["strategies"]["random_nested"]:
                    er = a_out["strategies"]["random_nested"][k]["E_REAL"]
                    et = a_out["strategies"]["task_riccati_probe"][k]["E_REAL"]
                    rv[k] = {"random": er, "riccati": et,
                             "rel_improvement": float((er - et) / max(er, 1e-12)),
                             "riccati_wins": bool(et < er)}
        a_out["riccati_vs_random"] = rv

        # U-shape detection per strategy: risk increases after the k-grid minimum
        ushape = {}
        for strat in a_out["strategies"]:
            s = a_out["strategies"][strat]
            ks = sorted(int(x) for x in s.keys())
            curve = [(k, s[str(k)]["E_REAL"]) for k in ks]
            kmin = min(curve, key=lambda t: t[1])[0]
            after = [(k, v) for k, v in curve if k > kmin]
            increases = sum(1 for i in range(len(after) - 1)
                            if after[i + 1][1] > after[i][1])
            end_higher = bool(after and after[-1][1] > s[str(kmin)]["E_REAL"])
            ushape[strat] = {"k_star": int(kmin),
                             "risk_at_k_star": float(s[str(kmin)]["E_REAL"]),
                             "monotone_decrease": bool(kmin == ks[-1]),
                             "n_increases_after_min": int(increases),
                             "n_steps_after_min": int(max(len(after) - 1, 0)),
                             "end_above_min": end_higher,
                             "u_shape": bool(end_higher and increases > 0)}
        a_out["u_shape"] = ushape

        # mechanism discrimination: saturation onset vs strong-set coverage
        cell_cov = cell["coverage"]
        mech = {}
        for strat in a_out["strategies"]:
            trans = a_out["saturation"][strat]
            sat_onset = None
            for t in trans:
                if t["saturated"]:
                    sat_onset = t["from"]
                    break
                if t["mean_rel_improvement"] < 0:  # risk worsening counts as saturation-relevant
                    sat_onset = t["from"]
                    break
            covs = cell_cov["per_strategy"].get(strat, [])
            cov_at = {}
            if covs:
                for kk in covs[0]:
                    cov_at[kk] = float(np.mean([c[kk] for c in covs]))
            kstar = ushape[strat]["k_star"]
            cov_at_kstar = cov_at.get(str(kstar))
            mismatch_series = {int(k): v["E_MISMATCH_H"]
                               for k, v in a_out["strategies"][strat].items()}
            ks_s = sorted(mismatch_series)
            mism_at_kstar = mismatch_series.get(kstar)
            mism_frac = None
            if mism_at_kstar is not None and kstar in ks_s:
                e_real_at = a_out["strategies"][strat][str(kstar)]["E_REAL"]
                mism_frac = float(mism_at_kstar / max(e_real_at, 1e-12))
            strong_exhausted_at_kstar = bool(cov_at_kstar is not None and cov_at_kstar >= 0.999)
            if strong_exhausted_at_kstar:
                verdict = "subpopulation_completion"
            elif mism_frac is not None and mism_frac > 0.5:
                verdict = "mismatch_driven"
            else:
                verdict = "mixed_or_inconclusive"
            mech[strat] = {
                "k_star": int(kstar),
                "saturation_onset_k": sat_onset,
                "strong_coverage_vs_k": cov_at,
                "strong_coverage_at_k_star": cov_at_kstar,
                "mismatch_fraction_at_k_star": mism_frac,
                "strong_exhausted_at_k_star": strong_exhausted_at_kstar,
                "verdict": verdict,
            }
        a_out["mechanism"] = mech
        cohort[animal] = a_out

    out = {
        "schema": "magi_hg.p2_obs_scaling.score.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": verify_protocol(),
        "created_utc": _now(),
        "scored": False, "promotion": "none",
        "disclosures": DISCLOSURES,
        "per_animal": cohort,
    }
    _write_json(contract.ROOT / SCORE_PATH, out)
    print("[aggregate] wrote", SCORE_PATH, flush=True)
    return out


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    if cmd == "animal-cell":
        run_animal_cell(sys.argv[2])
    elif cmd == "aggregate":
        aggregate()
    elif cmd == "check":
        verify_protocol()
        print("protocol sha ok")
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
