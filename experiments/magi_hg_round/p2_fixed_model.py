"""P2-Fixed-Model: fixed full-observation-pool PLDS (k=4 Poisson EM) plus
fixed probe decoder; vary only the observed subset of the observation pool.

Frozen protocol: results/magi_hg/p2_fixed_model_protocol.json
SHA-256 pinned in PROTOCOL_SHA256.  scored=false, promotion="none".
No frozen file modified; m6_plds / p2_cosmoothing / p2_obs_scaling are
imported read-only for pure helper functions.

CLI:
  python -m experiments.magi_hg_round.p2_fixed_model check
  python -m experiments.magi_hg_round.p2_fixed_model animal-cell <animal>
  python -m experiments.magi_hg_round.p2_fixed_model aggregate
  python -m experiments.magi_hg_round.p2_fixed_model validate
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_plds
from experiments.magi_hg_round import m6_1a_machinery_v3 as mach
from experiments.magi_hg_round import p2_cosmoothing as p2
from experiments.magi_hg_round import p2_obs_scaling as po

PROTOCOL_PATH = "results/magi_hg/p2_fixed_model_protocol.json"
PROTOCOL_SHA256 = "e42ae066010ae964987fc865991ba8dfbf9097c390b5aa01fb5aeb1793aadf44"
CELL_DIR = "results/magi_hg/p2_fixed_model_cells"
SCORE_PATH = "results/magi_hg/p2_fixed_model_score.json"
VALIDATION_PATH = "results/magi_hg/p2_fixed_model_validation.json"

ANIMALS = p2.ANIMALS
DT = 0.25
K_LAT = 4
HORIZON = 8
N_GRID = 200
MC_DRAWS = 256
MC_SEED_BASE = 90601
MC_SEED_STRIDE = 7919
DECODER_RIDGE = 1e-6
FIXED_EMCFG = {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995}
RANDOM_REPS = 5
N_BOOT = 2000
T_FIT = 440

DISCLOSURES = [
    "D1 fixed probe decoders are evaluation-time adapters fit on fit-window "
    "posterior-mean latents; they never enter PLDS fitting; G-NLB scoped to PLDS params",
    "D2 fixed full-pool PLDS uses full observation pool (non-probe units only) "
    "and EM config max_iterations=150/rel_tol=1e-5/spectral_cap=0.995; archived "
    "P2 subset refits used max_iterations=50",
    "D3 E_BAYES_RICCATI_literal is diagnostic only and has rate^2 units; the "
    "coherent archive quantities are E_REAL, E_BAYES_H predictive entropy, and "
    "E_ENTROPY_GAP = E_REAL - E_BAYES_H (not strict KL)",
    "D4 task_riccati_probe and loading_norm_desc orders are computed on the "
    "fixed full-pool model; only random_nested subsets are bitwise paired with "
    "archived P2 observation scaling",
]


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def _seed_stream(*parts):
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16) % (2 ** 31)


def _hash_arrays(prefix, mapping):
    h = hashlib.sha256()
    for key in sorted(mapping):
        arr = np.ascontiguousarray(np.asarray(mapping[key], dtype="<f8"))
        h.update(key.encode() + b"|" + str(arr.shape).encode() + b"|")
        h.update(arr.tobytes())
    return h.hexdigest()


def verify_protocol():
    proto = json.loads((contract.ROOT / PROTOCOL_PATH).read_text())
    sha = _sha_file(contract.ROOT / PROTOCOL_PATH)
    _require(sha == PROTOCOL_SHA256,
             f"p2 fixed model protocol sha mismatch: {sha} != {PROTOCOL_SHA256}")
    _require(proto.get("scored") is False and proto.get("promotion") == "none",
             "protocol flags mismatch")
    _require(list(proto.get("execution_revisions", [])) == [],
             "protocol execution_revisions must be frozen empty")
    return proto


def verify_reference_artifacts(proto=None):
    if proto is None:
        proto = verify_protocol()
    design = proto["design_doc"]
    design_sha = proto["design_doc_sha256"]
    got_design = _sha_file(contract.ROOT / design)
    _require(got_design == design_sha,
             f"design doc sha mismatch: {got_design} != {design_sha}")
    detail = {design: {"sha256": got_design, "match": True}}
    refs = proto["reference_artifacts"]
    for rel, expected in sorted(refs.items()):
        got = _sha_file(contract.ROOT / rel)
        _require(got == expected,
                 f"reference artifact sha mismatch for {rel}: {got} != {expected}")
        detail[rel] = {"sha256": got, "match": True}
    return detail


# ---------------------------------------------------------------------------
# fixed model + fixed probe decoder
# ---------------------------------------------------------------------------

def fit_fixed_model(Yfit, pool, animal):
    seed = _seed_stream("p2fix", "pool", animal)
    Ypool = Yfit[:, pool].astype(np.float64)
    fit = m6_plds.fit_plds(Ypool, K_LAT, DT, "poisson", dict(FIXED_EMCFG),
                           np.random.default_rng(seed))
    A = np.asarray(fit["params"]["A"], dtype=np.float64)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    return {
        "fit": fit,
        "params": fit["params"],
        "seed": int(seed),
        "em_iterations": int(fit.get("em_iterations", -1)),
        "converged": bool(fit.get("converged", False)),
        "fit_loglik_laplace": (float(fit.fit_loglik_laplace)
                               if getattr(fit, "fit_loglik_laplace", None) is not None
                               else None),
        "spectral_radius_A": rho,
        "em_config": dict(FIXED_EMCFG),
    }


def fit_fixed_probe_decoders(ms_fit, Yfit, probes, dt):
    Tfit = ms_fit.shape[0]
    off = np.full(Tfit, np.log(dt))
    m = len(probes)
    a = np.zeros(m)
    W = np.zeros((m, ms_fit.shape[1]))
    conv = np.zeros(m, dtype=bool)
    for ui, j in enumerate(probes):
        y = Yfit[:Tfit, j].astype(np.float64)
        aj, wj, cj = mach.fit_poisson_ridge(
            ms_fit, y, DECODER_RIDGE, fit_intercept=True, offset=off)
        a[ui] = float(aj)
        W[ui] = np.asarray(wj, dtype=np.float64)
        conv[ui] = bool(cj)
    return {"a": a, "W": W, "converged": conv}


def _params_subset(A, Q, mu0, V0, C_pool, b_pool, row_of, subset):
    idx = np.array([row_of[int(u)] for u in subset], dtype=np.int64)
    return {
        "A": A, "Q": Q, "mu0": mu0, "V0": V0,
        "C": C_pool[idx], "b": b_pool[idx],
    }


# ---------------------------------------------------------------------------
# fixed-model scoring
# ---------------------------------------------------------------------------



def score_subset_fixed(hist_full, subset, params_S, dec, probes, origins_r0,
                       dt, horizon, n_grid, mc_draws):
    Ysub = hist_full[:, subset]
    _, _, ms, Ps = p2.filter_history_masked(
        Ysub, params_S, "poisson", dt, [], return_series=True,
        n_steps=int(max(origins_r0)))
    params_aug = {
        "A": params_S["A"], "Q": params_S["Q"],
        "mu0": params_S["mu0"], "V0": params_S["V0"],
        "C": dec["W"], "b": dec["a"],
    }
    O = len(origins_r0)
    H = int(horizon)
    m = len(probes)
    nll = np.empty((O, H, m))
    ent = np.empty((O, H, m))
    max_sum_err = 0.0
    for oi, r0 in enumerate(origins_r0):
        r0 = int(r0)
        seed = MC_SEED_BASE + oi * MC_SEED_STRIDE
        obs = hist_full[r0:r0 + H]
        capped = np.minimum(obs, int(n_grid))
        for ui, j in enumerate(probes):
            pmf = p2.single_unit_predictive_pmf(
                params_aug, ui, ms[r0 - 1], Ps[r0 - 1], dt, H, int(n_grid),
                seed, int(mc_draws))
            sum_err = float(np.abs(pmf.sum(axis=1) - 1.0).max())
            if sum_err > max_sum_err:
                max_sum_err = sum_err
            cj = capped[:, j]
            nll[oi, :, ui] = -np.log(np.maximum(pmf[np.arange(H), cj], 1e-300))
            ent[oi, :, ui] = -np.sum(
                np.where(pmf > 0, pmf * np.log(np.maximum(pmf, 1e-300)), 0.0),
                axis=1)
    return {"nll": nll, "ent": ent, "max_pmf_sum_err": max_sum_err}


def causality_check_fixed(hist_full, subset, params_S, origins_sample, dt):
    Ysub = hist_full[:, subset]
    worst = 0.0
    for r0 in origins_sample:
        r0 = int(r0)
        _, _, ms1, Ps1 = p2.filter_history_masked(
            Ysub, params_S, "poisson", dt, [], return_series=True,
            n_steps=r0)
        pert = hist_full.copy()
        pert[r0:, :] = 0
        _, _, ms2, Ps2 = p2.filter_history_masked(
            pert[:, subset], params_S, "poisson", dt, [], return_series=True,
            n_steps=r0)
        worst = max(worst,
                    float(np.abs(ms1[r0 - 1] - ms2[r0 - 1]).max()),
                    float(np.abs(Ps1[r0 - 1] - Ps2[r0 - 1]).max()))
    return worst


def gnlb_fixed_test(Yfit, pool, probes, fit_seed, fit1):
    Yperm = Yfit.copy()
    rng = np.random.default_rng(991)
    for j in probes:
        Yperm[:, j] = rng.permutation(Yfit[:, j])
    fit2 = m6_plds.fit_plds(
        Yperm[:, pool].astype(np.float64), K_LAT, DT, "poisson",
        dict(FIXED_EMCFG), np.random.default_rng(fit_seed))
    keys = ("A", "Q", "C", "b", "mu0", "V0")
    maxdiff = 0.0
    bitwise = True
    for key in keys:
        a1 = np.asarray(fit1["params"][key])
        a2 = np.asarray(fit2["params"][key])
        maxdiff = max(maxdiff, float(np.abs(a1 - a2).max()))
        bitwise = bitwise and bool(np.array_equal(a1, a2))
    return {"pass": bool(bitwise and maxdiff == 0.0),
            "bitwise_equal": bool(bitwise),
            "max_abs_diff": float(maxdiff)}


# ---------------------------------------------------------------------------
# animal cell driver
# ---------------------------------------------------------------------------

def run_animal_cell(animal):
    proto = verify_protocol()
    refs_detail = verify_reference_artifacts(proto)
    _require(animal in ANIMALS, f"unknown animal {animal}")
    out_path = contract.ROOT / CELL_DIR / f"{animal}_fixed_model_cell.json"
    if out_path.exists():
        old = json.loads(out_path.read_text())
        if old.get("protocol_sha256") == PROTOCOL_SHA256 and old.get("animal") == animal:
            print(f"[fixed] skip existing {out_path}", flush=True)
            return old
    t_all = time.time()
    assets = p2.load_real_assets(animal, "bin250")
    Yfit = np.asarray(assets["fit_counts"], dtype=np.int64)
    Yev = np.asarray(assets["eval_counts"], dtype=np.int64)
    _require(Yfit.shape[0] == T_FIT, f"unexpected fit bins {Yfit.shape[0]}")
    hist_full = np.vstack([Yfit, Yev]).astype(np.int64)
    n_units = Yfit.shape[1]
    probes = [int(x) for x in p2.heldout_indices(n_units)]
    probe_set = set(probes)
    pool = sorted(u for u in range(n_units) if u not in probe_set)
    pool_size = len(pool)
    kgrid = po.k_grid_for_pool(pool_size)
    origins = [int(x) for x in json.loads(
        (contract.ROOT / p2.REAL_DIR / f"{animal}_bin250_cell.json").read_text()
    )["origins_r0_abs"]]
    _require(len(origins) == 48 and origins[0] == 480 and origins[-1] == 668,
             "unexpected origins grid")
    archived_cell_path = contract.ROOT / po.CELL_DIR / f"{animal}_obs_scaling_cell.json"
    archived_cell = json.loads(archived_cell_path.read_text())
    _require(archived_cell.get("protocol_sha256") == po.PROTOCOL_SHA256,
             "archived P2 cell protocol mismatch")

    # fixed full-pool model
    t0 = time.time()
    fm = fit_fixed_model(Yfit, pool, animal)
    params = fm["params"]
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    V0 = np.asarray(params["V0"], dtype=np.float64)
    C_pool = np.asarray(params["C"], dtype=np.float64)
    b_pool = np.asarray(params["b"], dtype=np.float64)
    _require(C_pool.shape == (pool_size, K_LAT), "C_pool shape mismatch")
    _require(b_pool.shape == (pool_size,), "b_pool shape mismatch")
    row_of = {int(u): i for i, u in enumerate(pool)}
    model_sha = _hash_arrays("model", {
        "A": A, "Q": Q, "mu0": mu0, "V0": V0,
        "C": C_pool, "b": b_pool,
    })
    # fixed probe decoder on full-pool latents of fit window
    _, _, ms_pool_fit, _ = p2.filter_history_masked(
        Yfit[:, pool], params, "poisson", DT, [], return_series=True,
        n_steps=T_FIT)
    dec = fit_fixed_probe_decoders(ms_pool_fit[:T_FIT], Yfit, probes, DT)
    dec_sha = _hash_arrays("decoder", {"a": dec["a"], "W": dec["W"]})
    model_sha_before = _hash_arrays("model", {
        "A": A, "Q": Q, "mu0": mu0, "V0": V0,
        "C": C_pool, "b": b_pool,
    })
    dec_sha_before = _hash_arrays("decoder", {"a": dec["a"], "W": dec["W"]})
    t_model = time.time() - t0

    # fixed-model ranking artifacts
    noise = po.effective_noise(Yfit, pool, DT)
    w_task_fixed = po.build_w_task(A, dec["W"], h1s=4)
    nonfull = [k for k in kgrid if k < pool_size]
    maxk = max(nonfull) if nonfull else max(kgrid)
    ric_order = po.riccati_greedy_order(params, pool, noise, w_task_fixed,
                                        max_steps=maxk)
    ln_norms = {int(u): float(np.linalg.norm(C_pool[row_of[int(u)]]))
                for u in pool}
    ln_order = sorted(pool, key=lambda u: (-ln_norms[int(u)], int(u)))
    # strong-loading tercile coverage under fixed-model loading order
    third = max(len(ln_order) // 3, 1)
    strong_set = set(int(u) for u in ln_order[:third])

    strategies = {}
    for rep in range(RANDOM_REPS):
        seed = _seed_stream("rand", animal, rep)
        strategies.setdefault("random_nested", []).append(
            {"rep": rep, "order": po.random_nested_order(pool, seed), "seed": seed})
    strategies["task_riccati_probe"] = [{"rep": 0, "order": list(ric_order),
                                         "seed": None}]
    strategies["loading_norm_desc"] = [{"rep": 0, "order": list(ln_order),
                                        "seed": None}]

    # archived random_nested subset lookup for pairing gate
    arch_random = {}
    for row in archived_cell["results"]["random_nested"]:
        arch_random[(int(row["rep"]), int(row["k"]))] = [
            int(x) for x in row["subset"]
        ]

    results = {}
    pairing_detail = []
    pairing_ok = True
    causal_detail = []
    causal_worst = 0.0
    origins_sample = [origins[0], origins[24], origins[47]]
    fin_ok = True
    max_pmf_sum_err = 0.0
    coverage = {"strong_tercile_size": len(strong_set), "per_strategy": {}}

    for strat in ("random_nested", "task_riccati_probe", "loading_norm_desc"):
        strat_out = []
        for repinfo in strategies[strat]:
            order = repinfo["order"]
            cov_row = {}
            for k in kgrid:
                subset = sorted(int(u) for u in order[:k])
                if len(subset) < k:
                    subset = sorted(pool)
                cov_row[str(int(k))] = len(set(subset) & strong_set) / max(len(strong_set), 1)
                params_S = _params_subset(A, Q, mu0, V0, C_pool, b_pool,
                                          row_of, subset)
                res = score_subset_fixed(
                    hist_full, subset, params_S, dec, probes, origins, DT,
                    HORIZON, N_GRID, MC_DRAWS)
                nll, ent = res["nll"], res["ent"]
                finite = bool(np.isfinite(nll).all() and np.isfinite(ent).all())
                fin_ok = fin_ok and finite
                max_pmf_sum_err = max(max_pmf_sum_err, res["max_pmf_sum_err"])
                risk1 = nll[:, :4, :].mean(axis=(0, 1))
                ent1 = ent[:, :4, :].mean(axis=(0, 1))
                rdiag = np.array([noise[int(u)] for u in subset],
                                 dtype=np.float64)
                P_ss = po.dare_steady_state(A, Q, params_S["C"], rdiag)
                e_ric = float(np.trace(w_task_fixed @ P_ss))
                # random-arm bitwise subset pairing with archived P2
                paired = None
                if strat == "random_nested":
                    arch_sub = arch_random.get((int(repinfo["rep"]), int(k)))
                    paired = bool(arch_sub is not None and arch_sub == subset)
                    pairing_ok = pairing_ok and paired
                    pairing_detail.append({
                        "rep": int(repinfo["rep"]), "k": int(k),
                        "paired_equal": paired,
                    })
                # sampled causality checks
                if ((strat == "random_nested" and repinfo["rep"] == 0 and k == 4)
                        or (strat == "task_riccati_probe" and k == 4)
                        or (strat == "loading_norm_desc" and k == pool_size)):
                    cw = causality_check_fixed(hist_full, subset, params_S,
                                               origins_sample, DT)
                    causal_worst = max(causal_worst, float(cw))
                    causal_detail.append({
                        "strategy": strat, "rep": int(repinfo["rep"]),
                        "k": int(k), "max_abs_diff": float(cw),
                        "origins_sample": [int(x) for x in origins_sample],
                    })
                strat_out.append({
                    "rep": int(repinfo["rep"]),
                    "k": int(k),
                    "subset": [int(x) for x in subset],
                    "risk1_per_probe": [float(x) for x in risk1],
                    "ent1_per_probe": [float(x) for x in ent1],
                    "E_REAL": float(risk1.mean()),
                    "E_BAYES_H": float(ent1.mean()),
                    "E_ENTROPY_GAP": float(risk1.mean() - ent1.mean()),
                    "E_BAYES_RICCATI_literal": e_ric,
                    "pmf_max_sum_err": float(res["max_pmf_sum_err"]),
                    "finite": finite,
                    "paired_archived_p2_subset": paired,
                })
            coverage["per_strategy"].setdefault(strat, []).append(cov_row)
        results[strat] = strat_out

    # fixedness gate: hashes after all scoring
    model_sha_after = _hash_arrays("model", {
        "A": params["A"], "Q": params["Q"], "mu0": params["mu0"],
        "V0": params["V0"], "C": C_pool, "b": b_pool,
    })
    dec_sha_after = _hash_arrays("decoder", {"a": dec["a"], "W": dec["W"]})
    fixed_ok = bool(model_sha_before == model_sha_after == model_sha
                    and dec_sha_before == dec_sha_after == dec_sha
                    and np.array_equal(np.asarray(params["C"]), C_pool)
                    and np.array_equal(np.asarray(dec["W"]), dec["W"]))

    # nestedness gate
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
                    nest_detail.append({
                        "strategy": strat, "rep": rep,
                        "k1": rr[i]["k"], "k2": rr[i + 1]["k"],
                    })

    # G-NLB: probe fit-window permutation leaves fixed pool PLDS params bitwise unchanged
    nlbt = gnlb_fixed_test(Yfit, pool, probes, fm["seed"], fm["fit"])
    nlb_ok = bool(nlbt["pass"])

    gates = {
        "G-PROTO": {"pass": True, "protocol_sha256": PROTOCOL_SHA256,
                    "recalculated_sha256": _sha_file(contract.ROOT / PROTOCOL_PATH)},
        "G-DATA": {"pass": True, "reference_artifacts": refs_detail,
                   "load_real_assets": "SHA-verified internally"},
        "G-FIXED": {"pass": fixed_ok,
                    "model_params_sha256_before": model_sha_before,
                    "model_params_sha256_after": model_sha_after,
                    "decoder_sha256_before": dec_sha_before,
                    "decoder_sha256_after": dec_sha_after},
        "G-PAIR": {"pass": bool(pairing_ok),
                   "n_checked": len(pairing_detail),
                   "detail": pairing_detail},
        "G-FIN": {"pass": bool(fin_ok and max_pmf_sum_err <= 1e-9),
                  "max_pmf_sum_err": float(max_pmf_sum_err)},
        "G-NEST": {"pass": bool(nest_ok), "violations": nest_detail},
        "G-CAUSAL": {"pass": bool(causal_worst == 0.0),
                     "max_abs_diff": float(causal_worst),
                     "detail": causal_detail},
        "G-NLB": {"pass": nlb_ok, "max_abs_diff": nlbt["max_abs_diff"],
                  "bitwise_equal": nlbt["bitwise_equal"]},
    }

    out = {
        "schema": "magi_hg.p2_fixed_model.animal_cell.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": _sha_file(contract.ROOT / PROTOCOL_PATH),
        "created_utc": _now(),
        "scored": False, "promotion": "none",
        "animal": animal,
        "disclosures": DISCLOSURES,
        "n_units": int(n_units), "pool_size": int(pool_size),
        "probes": probes, "pool": pool, "k_grid": kgrid,
        "origins_r0_abs": origins,
        "random_reps": RANDOM_REPS,
        "fixed_model": {
            "fit_seed": fm["seed"],
            "em_iterations": fm["em_iterations"],
            "converged": fm["converged"],
            "fit_loglik_laplace": fm["fit_loglik_laplace"],
            "spectral_radius_A": fm["spectral_radius_A"],
            "em_config": fm["em_config"],
            "model_params_sha256": model_sha,
            "decoder_sha256": dec_sha,
            "decoder_ridge": DECODER_RIDGE,
            "decoder_fit_converged": [bool(x) for x in dec["converged"]],
            "decoder_all_converged": bool(np.all(dec["converged"])),
            "seconds_fit_and_decoder": round(t_model, 2),
        },
        "loading_norms_pool": {str(k): v for k, v in ln_norms.items()},
        "strong_tercile": sorted(int(x) for x in strong_set),
        "riccati_order": [int(x) for x in ric_order],
        "results": results,
        "coverage": coverage,
        "gates": gates,
        "seconds": round(time.time() - t_all, 2),
    }
    _write_json(out_path, out)
    print(f"[fixed] {animal} done in {out['seconds']}s gates="
          f"{ {g: gates[g]['pass'] for g in gates} }", flush=True)
    return out


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def _animal_summary(cell):
    kgrid = [int(x) for x in cell["k_grid"]]
    a_out = {"k_grid": kgrid, "strategies": {}}
    for strat, rows in cell["results"].items():
        by_k = {}
        for row in rows:
            by_k.setdefault(int(row["k"]), []).append(row)
        s_out = {}
        for k in sorted(by_k):
            reps = by_k[k]
            e_real = float(np.mean([r["E_REAL"] for r in reps]))
            e_bayes_h = float(np.mean([r["E_BAYES_H"] for r in reps]))
            e_ric = float(np.mean([r["E_BAYES_RICCATI_literal"] for r in reps]))
            arr = np.mean([np.asarray(r["risk1_per_probe"], dtype=np.float64)
                           for r in reps], axis=0)
            s_out[str(k)] = {
                "E_REAL": e_real,
                "E_BAYES_H": e_bayes_h,
                "E_ENTROPY_GAP": e_real - e_bayes_h,
                "E_BAYES_RICCATI_literal": e_ric,
                "n_reps": len(reps),
                "risk1_per_probe_repmean": [float(x) for x in arr],
            }
        a_out["strategies"][strat] = s_out
    # saturation per strategy/doubling
    sat = {}
    for strat, s in a_out["strategies"].items():
        ks = sorted(int(x) for x in s.keys())
        transitions = []
        for a, b in ((4, 8), (8, 16), (16, 32)):
            if a in ks and b in ks:
                ra = np.asarray(s[str(a)]["risk1_per_probe_repmean"], dtype=np.float64)
                rb = np.asarray(s[str(b)]["risk1_per_probe_repmean"], dtype=np.float64)
                rel = (ra - rb) / np.maximum(ra, 1e-12)
                m = len(rel)
                seed = _seed_stream("boot", cell["animal"], strat, a, b)
                rng = np.random.default_rng(seed)
                boot = np.array([rel[rng.integers(0, m, m)].mean()
                                 for _ in range(N_BOOT)])
                transitions.append({
                    "from": int(a), "to": int(b),
                    "mean_rel_improvement": float(rel.mean()),
                    "ci95": [float(np.quantile(boot, 0.025)),
                             float(np.quantile(boot, 0.975))],
                    "saturated": bool(rel.mean() < 0.01
                                      and np.quantile(boot, 0.975) < 0.02),
                    "boot_seed": int(seed),
                })
        sat[strat] = transitions
    a_out["saturation"] = sat
    # u-shape per strategy
    ushape = {}
    for strat, s in a_out["strategies"].items():
        ks = sorted(int(x) for x in s.keys())
        curve = [(k, s[str(k)]["E_REAL"]) for k in ks]
        kmin, vmin = min(curve, key=lambda t: t[1])
        after = [(k, v) for k, v in curve if k > kmin]
        increases = sum(1 for i in range(len(after) - 1)
                        if after[i + 1][1] > after[i][1])
        end_higher = bool(after and after[-1][1] > vmin)
        ushape[strat] = {
            "k_star": int(kmin),
            "risk_at_k_star": float(vmin),
            "monotone_decrease": bool(kmin == ks[-1]),
            "n_increases_after_min": int(increases),
            "n_steps_after_min": int(max(len(after) - 1, 0)),
            "end_above_min": end_higher,
            "u_shape": bool(end_higher and increases > 0),
        }
    a_out["u_shape"] = ushape
    # riccati vs random
    rv = {}
    if "task_riccati_probe" in a_out["strategies"] and "random_nested" in a_out["strategies"]:
        for k in a_out["strategies"]["task_riccati_probe"]:
            if k in a_out["strategies"]["random_nested"]:
                er = a_out["strategies"]["random_nested"][k]["E_REAL"]
                et = a_out["strategies"]["task_riccati_probe"][k]["E_REAL"]
                rv[k] = {
                    "random": er, "riccati": et,
                    "rel_improvement": float((er - et) / max(er, 1e-12)),
                    "riccati_wins": bool(et < er),
                }
    a_out["riccati_vs_random"] = rv
    # saturation onset per strategy (earliest saturated transition)
    onsets = {}
    for strat, transitions in sat.items():
        onset = None
        for tr in transitions:
            if tr["saturated"]:
                onset = int(tr["from"])
                break
        onsets[strat] = onset
    a_out["saturation_onset_k"] = onsets
    return a_out


def aggregate():
    proto = verify_protocol()
    refs_detail = verify_reference_artifacts(proto)
    per_animal = {}
    cells = {}
    for animal in ANIMALS:
        p = contract.ROOT / CELL_DIR / f"{animal}_fixed_model_cell.json"
        _require(p.exists(), f"missing cell {animal}")
        cell = json.loads(p.read_text())
        _require(cell.get("protocol_sha256") == PROTOCOL_SHA256,
                 f"cell protocol sha mismatch {animal}")
        cells[animal] = cell
        per_animal[animal] = _animal_summary(cell)

    archived = json.loads((contract.ROOT / po.SCORE_PATH).read_text())

    # fixed vs archived subset-refit comparison
    fixed_vs_refit = {"per_animal": {}, "cohort_per_strategy_k": {}}
    strategies = ("random_nested", "task_riccati_probe", "loading_norm_desc")
    for animal in ANIMALS:
        a_fixed = per_animal[animal]["strategies"]
        a_arch = archived["per_animal"][animal]["strategies"]
        pa = {"strategies": {}}
        for strat in strategies:
            if strat not in a_fixed or strat not in a_arch:
                continue
            shared_k = sorted(set(int(k) for k in a_fixed[strat])
                              & set(int(k) for k in a_arch[strat]))
            deltas = {}
            for k in shared_k:
                ef = a_fixed[strat][str(k)]["E_REAL"]
                er = float(a_arch[strat][str(k)]["E_REAL"])
                deltas[str(k)] = {"E_REAL_fixed": ef, "E_REAL_refit": er,
                                  "delta_fixed_minus_refit": ef - er}
            vals = np.array([deltas[str(k)]["delta_fixed_minus_refit"]
                             for k in shared_k], dtype=np.float64)
            pa["strategies"][strat] = {
                "per_k": deltas,
                "median_over_k": float(np.median(vals)),
                "mean_over_k": float(vals.mean()),
                "n_fixed_better": int((vals < 0).sum()),
                "n_shared_k": len(shared_k),
                "subset_pairing": ("bitwise_paired" if strat == "random_nested"
                                   else "strategy_level_only"),
            }
        fixed_vs_refit["per_animal"][animal] = pa

    for strat in strategies:
        cohort_k = {}
        all_k = sorted({int(k) for a in ANIMALS
                        for k in fixed_vs_refit["per_animal"][a]["strategies"][strat]["per_k"]})
        for k in all_k:
            vals = []
            n_fixed_better = 0
            per_a = {}
            for a in ANIMALS:
                entry = fixed_vs_refit["per_animal"][a]["strategies"][strat]["per_k"].get(str(k))
                if entry is None:
                    continue
                d = entry["delta_fixed_minus_refit"]
                vals.append(d)
                n_fixed_better += int(d < 0)
                per_a[a] = d
            cohort_k[str(k)] = {
                "median": float(np.median(vals)),
                "mean": float(np.mean(vals)),
                "n_fixed_better_animals": int(n_fixed_better),
                "n_animals": len(vals),
                "per_animal": per_a,
            }
        fixed_vs_refit["cohort_per_strategy_k"][strat] = cohort_k

    # primary branch readouts on task_riccati_probe
    prim = "task_riccati_probe"
    onset = {a: per_animal[a]["saturation_onset_k"][prim] for a in ANIMALS}
    ushape = {a: bool(per_animal[a]["u_shape"][prim]["u_shape"]) for a in ANIMALS}
    early_count = int(sum(v is not None and v <= 8 for v in onset.values()))
    ushape_count = int(sum(ushape.values()))
    early = bool(early_count >= 5)
    no_u = bool(ushape_count <= 1)
    if early and no_u:
        profile = "early_saturation_no_ushape"
    elif early and not no_u:
        profile = "early_saturation_with_ushape"
    else:
        profile = "delayed_or_mixed"
    fixed_better_animals = int(sum(
        fixed_vs_refit["per_animal"][a]["strategies"][prim]["median_over_k"] < 0
        for a in ANIMALS
    ))
    branch = {
        "metric_strategy": prim,
        "per_animal_saturation_onset_k": onset,
        "n_early_saturation_onset_le_8": early_count,
        "fixed_model_early_saturation": early,
        "per_animal_u_shape": ushape,
        "n_u_shape": ushape_count,
        "fixed_model_no_ushape": no_u,
        "fixed_model_profile": profile,
        "n_animals_median_delta_fixed_minus_refit_lt_0": fixed_better_animals,
        "fixed_beats_refit_majority": bool(fixed_better_animals >= 5),
    }

    gates_summary = {
        a: {g: bool(cells[a]["gates"][g]["pass"])
            for g in cells[a]["gates"]}
        for a in ANIMALS
    }
    all_gates_pass = bool(all(all(v.values()) for v in gates_summary.values()))

    out = {
        "schema": "magi_hg.p2_fixed_model.score.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": _sha_file(contract.ROOT / PROTOCOL_PATH),
        "created_utc": _now(),
        "scored": False, "promotion": "none",
        "disclosures": DISCLOSURES,
        "reference_artifacts": refs_detail,
        "gates_summary": gates_summary,
        "all_gates_pass": all_gates_pass,
        "per_animal": per_animal,
        "fixed_vs_refit": fixed_vs_refit,
        "branch_readout": branch,
    }
    _write_json(contract.ROOT / SCORE_PATH, out)
    print(f"[aggregate] wrote {SCORE_PATH} profile={profile} "
          f"early={early_count}/7 ushape={ushape_count}/7", flush=True)
    return out


def validate():
    proto = verify_protocol()
    refs_detail = verify_reference_artifacts(proto)
    score = json.loads((contract.ROOT / SCORE_PATH).read_text())
    checks = {}
    checks["protocol_sha"] = bool(score["protocol_sha256"] == PROTOCOL_SHA256
                                  and score["protocol_recalculated_sha256"] == PROTOCOL_SHA256)
    cells = {}
    for animal in ANIMALS:
        cell = json.loads((contract.ROOT / CELL_DIR /
                           f"{animal}_fixed_model_cell.json").read_text())
        cells[animal] = cell
    checks["all_cells_protocol_sha"] = bool(all(
        c["protocol_sha256"] == PROTOCOL_SHA256 for c in cells.values()))
    checks["scored_false_promotion_none"] = bool(
        score["scored"] is False and score["promotion"] == "none"
        and all(c["scored"] is False and c["promotion"] == "none"
                for c in cells.values()))
    gates_all = bool(all(all(g["pass"] for g in c["gates"].values())
                         for c in cells.values()))
    checks["all_gates_pass"] = gates_all
    checks["gate_names"] = {a: sorted(cells[a]["gates"].keys()) for a in ANIMALS}

    # independently recompute aggregate summaries from cell rows
    per_animal_re = {}
    max_agg_diff = 0.0
    for animal in ANIMALS:
        cell = cells[animal]
        re_sum = _animal_summary(cell)
        per_animal_re[animal] = re_sum
        stored = score["per_animal"][animal]
        for strat, s in re_sum["strategies"].items():
            for k, entry in s.items():
                for field in ("E_REAL", "E_BAYES_H", "E_ENTROPY_GAP",
                              "E_BAYES_RICCATI_literal"):
                    diff = abs(entry[field] - stored["strategies"][strat][k][field])
                    max_agg_diff = max(max_agg_diff, float(diff))
        for strat, transitions in re_sum["saturation"].items():
            for tr, tr_st in zip(transitions, stored["saturation"][strat]):
                for field in ("mean_rel_improvement", "saturated"):
                    if field == "saturated":
                        _require(tr[field] == tr_st[field], "saturation flag mismatch")
                    else:
                        max_agg_diff = max(max_agg_diff,
                                           abs(tr[field] - tr_st[field]))
        for strat, u in re_sum["u_shape"].items():
            _require(bool(u["u_shape"]) == bool(stored["u_shape"][strat]["u_shape"]),
                     "u_shape mismatch")
    checks["aggregate_recompute_max_abs_diff"] = float(max_agg_diff)
    checks["aggregate_recompute_ok"] = bool(max_agg_diff <= 1e-12)

    # recompute fixed vs refit deltas directly from cells + archived score
    archived = json.loads((contract.ROOT / po.SCORE_PATH).read_text())
    max_delta_diff = 0.0
    n_delta = 0
    for animal in ANIMALS:
        cell = cells[animal]
        for strat, rows in cell["results"].items():
            by_k = {}
            for row in rows:
                by_k.setdefault(int(row["k"]), []).append(row["E_REAL"])
            for k, vals in by_k.items():
                ef = float(np.mean(vals))
                er = float(archived["per_animal"][animal]["strategies"][strat][str(k)]["E_REAL"])
                stored = score["fixed_vs_refit"]["per_animal"][animal]["strategies"][strat]["per_k"][str(k)]["delta_fixed_minus_refit"]
                max_delta_diff = max(max_delta_diff, abs((ef - er) - stored))
                n_delta += 1
    checks["fixed_vs_refit_max_abs_diff"] = float(max_delta_diff)
    checks["fixed_vs_refit_ok"] = bool(max_delta_diff <= 1e-12 and n_delta > 0)

    # independent branch readout recomputation from stored per-animal summaries
    prim = "task_riccati_probe"
    onset = [score["per_animal"][a]["saturation_onset_k"][prim] for a in ANIMALS]
    ushape = [bool(score["per_animal"][a]["u_shape"][prim]["u_shape"]) for a in ANIMALS]
    early_count = sum(v is not None and v <= 8 for v in onset)
    ushape_count = sum(ushape)
    early = early_count >= 5
    no_u = ushape_count <= 1
    profile = ("early_saturation_no_ushape" if early and no_u else
               "early_saturation_with_ushape" if early else "delayed_or_mixed")
    branch = score["branch_readout"]
    branch_ok = bool(
        branch["n_early_saturation_onset_le_8"] == early_count
        and branch["fixed_model_early_saturation"] == early
        and branch["n_u_shape"] == ushape_count
        and branch["fixed_model_no_ushape"] == no_u
        and branch["fixed_model_profile"] == profile)
    checks["branch_readout_ok"] = branch_ok
    checks["all_pass"] = bool(all([
        checks["protocol_sha"], checks["all_cells_protocol_sha"],
        checks["scored_false_promotion_none"], checks["all_gates_pass"],
        checks["aggregate_recompute_ok"], checks["fixed_vs_refit_ok"],
        checks["branch_readout_ok"],
    ]))
    out = {
        "schema": "magi_hg.p2_fixed_model.validation.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": _sha_file(contract.ROOT / PROTOCOL_PATH),
        "created_utc": _now(),
        "scored": False, "promotion": "none",
        "reference_artifacts": refs_detail,
        "checks": checks,
    }
    _write_json(contract.ROOT / VALIDATION_PATH, out)
    print("[validate] all_pass=", checks["all_pass"],
          "agg_max_diff=", checks["aggregate_recompute_max_abs_diff"],
          "delta_max_diff=", checks["fixed_vs_refit_max_abs_diff"], flush=True)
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
    elif cmd == "validate":
        validate()
    elif cmd == "check":
        verify_protocol()
        verify_reference_artifacts()
        print("protocol and reference artifacts sha ok")
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
