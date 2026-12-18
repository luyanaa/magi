"""M6-1A gate A2 v3: simulation attribution power (sign-corrected).

Two truth families, three seeds each (identical frozen design/panels to v2,
re-run fresh under v3 machinery; the six archived v2 cells are re-aggregated
as an exact cross-check):
  (a) PLDS-truth: linear latent (k=4), Poisson counts.  H3 is the true-family
      latent arm.  Correct criterion (risks are NLL; lower is better):
        PASS iff median_seeds(H3 - H1) <= +CEILING AND
                median_seeds(H3 - H4) <= +CEILING
      In words: the true-family latent arm H3 must NOT be WORSE than the cheap
      arms H1/H4 by more than the noise ceiling.  A negative difference means
      H3 is BETTER; only a large positive difference (cheap arm beats H3)
      fails.  (v2 had this inequality inverted.)
  (b) GLM-truth: per-unit history-driven rates, no shared latent.  H4 is the
      correctly specified history arm; H3 is misspecified (no shared latent).
      Correct criterion:
        PASS iff median_seeds(H3 - H4) >= -CEILING
      In words: the misspecified latent arm H3 must NOT BEAT the true history
      arm H4 by more than the noise ceiling.  A large negative difference
      (H3 much better than H4) FAILS — phantom/misspecification advantage.
      (v2 had this inequality inverted.)

The corrected overall gate still FAILS (for the scientifically real reason):
on GLM truth, H3 beats H4 by ~-0.023 nats/bin beyond ceiling.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import launch_contract as contract
from . import m6_plds
from . import m6_count_lds_v3 as v3
from . import m6_1a_machinery_v3 as mach
from .m6_count_lds_v3 import simulate_plds

PROTOCOL_PATH = "results/magi_hg/m6_1a_horizon_v3_protocol.json"
PROTOCOL_SHA256 = "17729a89e50fea64da3525f46687ae2b88ad95d7e01fcb0dce6fee6f332071ed"
OUT_DIR = Path("artifacts/magi_hg/m6_1a_v3/a2")
ARCHIVE_DIR = Path("artifacts/magi_hg/m6_1a/a2")
RESULTS_PATH = Path("results/magi_hg/m6_1a_horizon_v3_gate_a2.json")

K = 4
N_UNITS = 20
T_FIT = 2200
T_EVAL = 1400
DT = 0.05
LAGS = 20
H = 40  # 2s at 50ms
N_ORIGINS = 24
ORIGIN_SPACING = 40
MC_DRAWS = 256
N_GRID = 200
CEILING = 2e-4
SEEDS = (101, 202, 303)


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_protocol() -> dict:
    p = contract.ROOT / PROTOCOL_PATH
    _require(p.exists(), f"protocol missing {PROTOCOL_PATH}")
    blob = p.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    _require(sha == PROTOCOL_SHA256, f"protocol sha mismatch: {sha} != frozen {PROTOCOL_SHA256}")
    return json.loads(blob)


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


def gate_score_panel_v3(Yfit, Yev, params_plds, seedbase) -> dict:
    """Fit v3 comparator arms on Yfit, score all arms at origins over Yev."""
    dt = DT
    ewma = mach.ewma_select_halflife(Yfit, dt)
    glm = mach.fit_direct_multistep(Yfit, dt, LAGS, H)
    h5n = mach.fit_h5n_direct(Yfit, params_plds, dt, LAGS, H)

    fit_bins = Yfit.shape[0]
    hist_full = np.vstack([Yfit, Yev])
    _, _, sm, sP = m6_plds._filter_history(hist_full.astype(np.float64), params_plds,
                                           'poisson', dt, return_series=True)
    Xfull = mach.build_history_features(hist_full, LAGS)
    Sall = mach.ewma_states(hist_full, ewma["alpha"], ewma["mubar"])

    n = N_UNITS
    arms = ["H0", "H1", "H3", "H4", "H5N"]
    lag_nll = {a: np.zeros((N_ORIGINS, H)) for a in arms}
    rates_h0 = Yfit.mean(axis=0) / dt
    h0_pmf = v3.poisson_homogeneous_pmf(rates_h0, dt, N_GRID)

    starts = np.arange(0, N_ORIGINS) * ORIGIN_SPACING
    for oi, start in enumerate(starts):
        r0 = fit_bins + start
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
            {"params": params_plds, "z_mean": sm[state_idx][None, :],
             "z_var": sP[state_idx][None, :, :], "arm": 'poisson', "dt": dt},
            None, H, N_GRID, seed, MC_DRAWS)
        nll_h3 = np.zeros((H, n))
        for b in range(H):
            nll_h3[b] = -np.log(np.maximum(res_p[b, np.arange(n), capped_obs[b]], 1e-300))
        lag_nll["H3"][oi] = nll_h3.mean(axis=1)

        lag_nll["H4"][oi] = mach.direct_multistep_nll(
            glm["a"], glm["W"], x_origin, obs_rows, dt, N_GRID).mean(axis=1)

        res_h5n = mach.h5n_predictive_pmf(
            params_plds, h5n["W"], sm[state_idx], sP[state_idx], x_origin,
            dt, H, N_GRID, seed, MC_DRAWS)
        nll_h5n = np.zeros((H, n))
        for b in range(H):
            nll_h5n[b] = -np.log(np.maximum(res_h5n[b, np.arange(n), capped_obs[b]], 1e-300))
        lag_nll["H5N"][oi] = nll_h5n.mean(axis=1)

    h1s = int(round(1.0 / dt))
    out = {"per_lag": {a: lag_nll[a].mean(axis=0).tolist() for a in arms},
           "mean_nll_1s": {a: float(lag_nll[a][:, :h1s].mean()) for a in arms}}
    out["endpoints_1s"] = {
        "H3_minus_H1": out["mean_nll_1s"]["H3"] - out["mean_nll_1s"]["H1"],
        "H3_minus_H4": out["mean_nll_1s"]["H3"] - out["mean_nll_1s"]["H4"],
        "H4_minus_H1": out["mean_nll_1s"]["H4"] - out["mean_nll_1s"]["H1"],
        "H5N_minus_H3": out["mean_nll_1s"]["H5N"] - out["mean_nll_1s"]["H3"],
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

    emcfg = {"max_iterations": 50, "rel_tol": 1e-5}
    res = m6_plds.fit_plds(Yfit.astype(np.float64), K, DT, 'poisson', emcfg,
                           np.random.default_rng(seed + 13))
    params = res["params"]
    scored = gate_score_panel_v3(Yfit, Yev, params, seedbase=seed * 1000 + 17)
    return {"seed": seed, "truth": truth_kind, "scored": scored,
            "protocol_sha256": PROTOCOL_SHA256,
            "em_iterations": int(res.get("em_iterations", -1)),
            "seconds": round(time.time() - t0, 1)}


def worker_main(seed: int, truth_kind: str):
    load_protocol()  # refuse to execute unless protocol bytes match the pin
    out = run_cell(seed, truth_kind)
    d = contract.ROOT / OUT_DIR
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"a2_{truth_kind}_s{seed}.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[a2-v3] {truth_kind} seed {seed} done in {out['seconds']}s", flush=True)


def _verdicts_from_cells(rows: list[dict]) -> dict:
    """Apply the corrected A2 criteria to a set of scored cells."""
    verdicts = {}
    for truth in ("plds", "glm"):
        sub = [r for r in rows if r["truth"] == truth]
        if not sub:
            continue
        if truth == "plds":
            # Risks are NLL; lower is better.
            # H3 - H1 < 0 means H3 (true-family latent) is better than H1;
            # H3 - H4 < 0 means H3 is better than H4.
            # PASS iff median(H3 - H1) <= +CEILING AND median(H3 - H4) <= +CEILING:
            # the true latent arm must not be WORSE than the cheap arms by more
            # than the noise tolerance (only large positive diffs fail).
            e_h1 = np.array([r["scored"]["endpoints_1s"]["H3_minus_H1"] for r in sub], float)
            e_h4 = np.array([r["scored"]["endpoints_1s"]["H3_minus_H4"] for r in sub], float)
            med_h1 = float(np.median(e_h1))
            med_h4 = float(np.median(e_h4))
            verdicts["plds"] = {
                "criterion": "median_seeds(H3-H1) <= +CEILING AND median_seeds(H3-H4) <= +CEILING "
                             "(negative = H3 better; true latent arm must not be worse than cheap arms)",
                "H3_minus_H1_median": med_h1,
                "H3_minus_H4_median": med_h4,
                "ceiling": CEILING,
                "pass": bool(med_h1 <= CEILING and med_h4 <= CEILING),
                "per_seed_endpoints": {str(r["seed"]): r["scored"]["endpoints_1s"] for r in sub},
            }
        else:
            # Risks are NLL; lower is better.
            # On GLM truth (no shared latent), H4 is the correctly specified arm.
            # H3 - H4 < 0 means the misspecified latent arm H3 BEATS H4.
            # PASS iff median(H3 - H4) >= -CEILING: H3 must NOT beat the true
            # history arm by more than the tolerance (only large negative diffs fail).
            e = np.array([r["scored"]["endpoints_1s"]["H3_minus_H4"] for r in sub], float)
            med = float(np.median(e))
            verdicts["glm"] = {
                "criterion": "median_seeds(H3-H4) >= -CEILING "
                             "(negative = H3 better; misspecified latent must not beat true history)",
                "H3_minus_H4_median": med,
                "ceiling": CEILING,
                "pass": bool(med >= -CEILING),
                "per_seed_endpoints": {str(r["seed"]): r["scored"]["endpoints_1s"] for r in sub},
            }
    return verdicts


def aggregate() -> dict:
    load_protocol()
    d = contract.ROOT / OUT_DIR
    fresh_rows = []
    for truth in ("plds", "glm"):
        for seed in SEEDS:
            p = d / f"a2_{truth}_s{seed}.json"
            _require(p.exists(), f"missing fresh v3 cell {p}")
            fresh_rows.append(json.loads(p.read_text()))
    arch_rows = []
    ad = contract.ROOT / ARCHIVE_DIR
    for truth in ("plds", "glm"):
        for seed in SEEDS:
            p = ad / f"a2_{truth}_s{seed}.json"
            _require(p.exists(), f"missing archived v2 cell {p}")
            arch_rows.append(json.loads(p.read_text()))

    v3_verdicts = _verdicts_from_cells(fresh_rows)
    arch_verdicts = _verdicts_from_cells(arch_rows)
    fresh_overall = bool(v3_verdicts.get("plds", {}).get("pass") and
                         v3_verdicts.get("glm", {}).get("pass") and
                         len(v3_verdicts) == 2)
    arch_overall = bool(arch_verdicts.get("plds", {}).get("pass") and
                        arch_verdicts.get("glm", {}).get("pass") and
                        len(arch_verdicts) == 2)

    # cross-check agreement of the shared endpoints (H3-H1, H3-H4) between the
    # re-aggregated archived v2 cells and the fresh v3 cells
    xcheck = {}
    for truth in ("plds", "glm"):
        dev = {}
        for seed in SEEDS:
            fr = next(r for r in fresh_rows if r["truth"] == truth and r["seed"] == seed)
            ar = next(r for r in arch_rows if r["truth"] == truth and r["seed"] == seed)
            for ep in ("H3_minus_H1", "H3_minus_H4"):
                dev[f"{seed}_{ep}"] = float(fr["scored"]["endpoints_1s"][ep]
                                            - ar["scored"]["endpoints_1s"][ep])
        xcheck[truth] = {"fresh_minus_archived": dev,
                         "max_abs_diff": float(max(abs(v) for v in dev.values()))}

    doc = {
        "schema": "magi_hg.m6_1a.gate_a2.v3",
        "protocol_sha256": PROTOCOL_SHA256,
        "created_utc": _now(),
        "n_seeds": len(SEEDS),
        "verdicts_v3_fresh": v3_verdicts,
        "crosscheck_archived_v2": arch_verdicts,
        "fresh_vs_archived_crosscheck": xcheck,
        "gate_pass": fresh_overall,
        "crosscheck_gate_pass": arch_overall,
        "crosscheck_verdicts_agree": bool(fresh_overall == arch_overall),
        "note": ("Corrected sign directions: risks are NLL (lower better). PLDS-truth passes when "
                 "H3 (true latent) is not worse than cheap arms H1/H4 (H3-cheap <= +ceiling). "
                 "GLM-truth passes when misspecified H3 does not beat true history H4 "
                 "(H3-H4 >= -ceiling). Archived v2 cells were computed with the same simulation "
                 "design but v2 machinery (legacy H5, no H5N); the shared endpoints H3-H1 and "
                 "H3-H4 are re-aggregated here with corrected signs as an exact cross-check; "
                 "fresh v3 cells re-run all arms under v3 machinery."),
    }
    out_path = contract.ROOT / RESULTS_PATH
    out_path.write_text(json.dumps(doc, indent=1) + "\n")
    print("gate_pass (v3 fresh):", fresh_overall,
          "crosscheck:", arch_overall, "wrote", out_path)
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
