"""M8-RW-PLDS real-data strong-unit usability validation runner.

Frozen protocol: results/magi_hg/m8_rwplds_real_protocol.json
(protocol SHA pinned in PROTOCOL_SHA256 below; re-verified on every run).

Grids (140 cells total, see protocol 'grids'):
  main       7 animals x 2 arms x 3 seeds   bin250 fit window [0,440), strong subset S_a
  split_unit 7 animals x 2 arms x {A,B}     disjoint unit halves of S_a
  split_time 7 animals x 2 arms x {w1,w2}   [0,220) vs [220,440)
  long_t     7 animals x 2 arms             [0,720) fit+eval concatenated
  bin50      7 animals x 2 arms             bin50 [0,2200), dt=0.05, same units S_a
  pred       7 animals x 2 arms             held-out one-step predictive NLL on eval bins

CLI:
  python -m experiments.magi_hg_round.m8_rwplds_real grid
  python -m experiments.magi_hg_round.m8_rwplds_real run <idx>
  python -m experiments.magi_hg_round.m8_rwplds_real run-chunk <start> <end>
  python -m experiments.magi_hg_round.m8_rwplds_real aggregate
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_1a_horizon_v3 as hv3
from experiments.magi_hg_round import m6_1a_machinery_v3 as mach
from experiments.magi_hg_round import m6_count_lds_v3 as v3
from experiments.magi_hg_round import m6_plds
from experiments.magi_hg_round import p2_cosmoothing as p2

ROOT = contract.ROOT
PROTOCOL_PATH = "results/magi_hg/m8_rwplds_real_protocol.json"
PROTOCOL_SHA256 = "3f40130e7fdc910415a2407b7246b986d4a45601edaeb7acec0e1ca3199d59b7"
CELL_DIR = "results/magi_hg/m8_rwplds_real_cells"
SCORE_PATH = "results/magi_hg/m8_rwplds_real_score.json"
SCHEMA_CELL = "magi_hg.m8_rwplds_real.cell.v1"
SCHEMA_SCORE = "magi_hg.m8_rwplds_real.score.v1"
ARMS = ("F-CAP", "F-FREE")
SEEDS = (0, 1, 2)
GRID_ORDER = ("main", "split_unit", "split_time", "long_t", "bin50", "pred")
DT_FOR_GRID = {"main": 0.25, "split_unit": 0.25, "split_time": 0.25,
               "long_t": 0.25, "bin50": 0.05, "pred": 0.25}
N_GRID_MAX = 200
MC_DRAWS = 256


def _sha_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha_y(Y: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(Y, dtype="<i8").tobytes()).hexdigest()


def _seed_stream(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16) % (2 ** 31)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def verify_protocol() -> str:
    recalc = _sha_file(ROOT / PROTOCOL_PATH)
    if recalc != PROTOCOL_SHA256:
        raise RuntimeError(f"protocol sha mismatch: file={recalc} pinned={PROTOCOL_SHA256}")
    return recalc


def load_protocol() -> dict:
    verify_protocol()
    return json.loads((ROOT / PROTOCOL_PATH).read_text())


def fit_seed_for(grid: str, animal: str, seed_idx: int) -> int:
    base = "main" if grid == "pred" else grid
    return _seed_stream("fit", base, animal, f"s{seed_idx}")


def build_cells() -> list:
    proto = load_protocol()
    arms_cfg = proto["fitters"]
    cells = []
    cohort = proto["data"]["cohort"]
    for grid in GRID_ORDER:
        g = proto["grids"][grid]
        if grid == "main":
            for a in cohort:
                for arm in g["arms"]:
                    for si in g["seed_idx"]:
                        cells.append({
                            "grid": "main", "animal": a, "arm": arm, "variant": "full",
                            "seed_idx": int(si), "fit_seed": fit_seed_for("main", a, si),
                            "cell_key": f"main_{a}_{arm}_s{si}",
                            "cfg": dict(arms_cfg[arm]),
                        })
        elif grid == "split_unit":
            for a in cohort:
                for arm in g["arms"]:
                    for half in ("A", "B"):
                        cells.append({
                            "grid": "split_unit", "animal": a, "arm": arm, "variant": half,
                            "seed_idx": 0, "fit_seed": fit_seed_for("split_unit", a, 0),
                            "cell_key": f"split_unit_{a}_{arm}_{half}_s0",
                            "cfg": dict(arms_cfg[arm]),
                        })
        elif grid == "split_time":
            for a in cohort:
                for arm in g["arms"]:
                    for win in ("w1", "w2"):
                        cells.append({
                            "grid": "split_time", "animal": a, "arm": arm, "variant": win,
                            "seed_idx": 0, "fit_seed": fit_seed_for("split_time", a, 0),
                            "cell_key": f"split_time_{a}_{arm}_{win}_s0",
                            "cfg": dict(arms_cfg[arm]),
                        })
        elif grid == "long_t":
            for a in cohort:
                for arm in g["arms"]:
                    cells.append({
                        "grid": "long_t", "animal": a, "arm": arm, "variant": "x",
                        "seed_idx": 0, "fit_seed": fit_seed_for("long_t", a, 0),
                        "cell_key": f"long_t_{a}_{arm}_s0",
                        "cfg": dict(arms_cfg[arm]),
                    })
        elif grid == "bin50":
            for a in cohort:
                for arm in g["arms"]:
                    cells.append({
                        "grid": "bin50", "animal": a, "arm": arm, "variant": "x",
                        "seed_idx": 0, "fit_seed": fit_seed_for("bin50", a, 0),
                        "cell_key": f"bin50_{a}_{arm}_s0",
                        "cfg": dict(arms_cfg[arm]),
                    })
        elif grid == "pred":
            for a in cohort:
                for arm in g["arms"]:
                    cells.append({
                        "grid": "pred", "animal": a, "arm": arm, "variant": "x",
                        "seed_idx": 0, "fit_seed": fit_seed_for("pred", a, 0),
                        "cell_key": f"pred_{a}_{arm}",
                        "cfg": dict(arms_cfg[arm]),
                    })
    return cells


_DATA_CACHE: dict = {}


def load_verified_data(animal: str, res: str):
    key = (animal, res)
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]
    proto = load_protocol()
    e = proto["data"][res][animal]
    p_fit = ROOT / e["fit_counts_path"]
    p_eval = ROOT / e["eval_counts_path"]
    if _sha_file(p_fit) != e["fit_counts_sha256"]:
        raise RuntimeError(f"fit_counts sha mismatch {animal} {res}")
    if _sha_file(p_eval) != e["eval_counts_sha256"]:
        raise RuntimeError(f"eval_counts sha mismatch {animal} {res}")
    fit = np.load(p_fit).astype(np.int64)
    ev = np.load(p_eval).astype(np.int64)
    if _sha_y(fit) != e["fit_counts_y_sha256"] or _sha_y(ev) != e["eval_counts_y_sha256"]:
        raise RuntimeError(f"Y sha mismatch {animal} {res}")
    _DATA_CACHE[key] = (fit, ev)
    return fit, ev


_K4_CACHE: dict = {}


def load_k4_params(animal: str) -> dict:
    if animal in _K4_CACHE:
        return _K4_CACHE[animal]
    proto = load_protocol()
    e = proto["data"]["bin250"][animal]
    path = ROOT / e["plds_fit_path"]
    if _sha_file(path) != e["plds_fit_sha256"]:
        raise RuntimeError(f"k4 plds fit sha mismatch {animal}")
    npz = np.load(path)
    params = {k: np.asarray(npz[k], dtype=np.float64) for k in ("A", "Q", "C", "b", "mu0", "V0")}
    _K4_CACHE[animal] = params
    return params


def _params_from_fit(fit) -> dict:
    p = fit.params
    return {k: np.asarray(p[k], dtype=np.float64) for k in ("A", "Q", "C", "b", "mu0", "V0")}


def _fit_to_json(fit, cell, wall_s: float) -> dict:
    cfg = cell["cfg"]
    cap = float(cfg.get("spectral_cap", 0.995))
    a_hat = float(np.asarray(fit.params["A"]).reshape(-1)[0])
    q_hat = float(np.asarray(fit.params["Q"]).reshape(-1)[0])
    z = np.asarray(fit.z_mean, dtype=np.float64).reshape(-1)
    p = fit.params
    arrs = [np.asarray(p[k], dtype=np.float64).reshape(-1) for k in ("A", "Q", "C", "b", "mu0", "V0")]
    finite = bool(np.isfinite(np.concatenate([*arrs, z, [float(fit.fit_loglik_laplace)]])).all())
    return {
        "arm": cell["arm"],
        "fit_seed": int(cell["fit_seed"]),
        "dt": float(DT_FOR_GRID[cell["grid"]]),
        "k": 1,
        "max_iterations": int(cfg["max_iterations"]),
        "rel_tol": float(cfg["rel_tol"]),
        "spectral_cap": cap,
        "converged": bool(fit.converged),
        "em_iterations": int(fit.em_iterations),
        "fit_loglik_laplace": float(fit.fit_loglik_laplace),
        "a_hat": a_hat,
        "q_hat": q_hat,
        "hit_cap": bool(cap > 0.0 and abs(a_hat - cap) < 1e-9),
        "finite": finite,
        "params": {
            "A": np.asarray(p["A"], dtype=np.float64).tolist(),
            "Q": np.asarray(p["Q"], dtype=np.float64).tolist(),
            "C": np.asarray(p["C"], dtype=np.float64).tolist(),
            "b": np.asarray(p["b"], dtype=np.float64).tolist(),
            "mu0": np.asarray(p["mu0"], dtype=np.float64).tolist(),
            "V0": np.asarray(p["V0"], dtype=np.float64).tolist(),
        },
        "z_hat": z.tolist(),
        "z_std": float(np.std(z)),
        "z_min": float(np.min(z)),
        "z_max": float(np.max(z)),
        "walltime_s": round(float(wall_s), 3),
    }


def _atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    tmp.replace(path)


def _reuse_existing(cell: dict):
    out_path = ROOT / CELL_DIR / f"{cell['cell_key']}.json"
    if out_path.exists():
        old = json.loads(out_path.read_text())
        if old.get("protocol_sha256") != PROTOCOL_SHA256:
            raise RuntimeError(f"existing cell {cell['cell_key']} has different protocol sha")
        if old.get("protocol_recalculated_sha256") != PROTOCOL_SHA256:
            raise RuntimeError(f"existing cell {cell['cell_key']} recalc sha mismatch")
        if old.get("cell", {}).get("fit_seed") != cell["fit_seed"]:
            raise RuntimeError(f"existing cell {cell['cell_key']} fit_seed mismatch")
        return old
    return None


def _base_record(cell: dict) -> dict:
    return {
        "schema": SCHEMA_CELL,
        "cell_key": cell["cell_key"],
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": verify_protocol(),
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "cell": {k: cell[k] for k in ("grid", "animal", "arm", "variant", "seed_idx", "fit_seed", "cell_key", "cfg")},
    }


def _subset_spec(proto: dict, cell: dict):
    """Return (Y int64 array, source label, window, units list)."""
    a = cell["animal"]
    s_rule = proto["strong_unit_rule"]["per_animal"][a]
    units_full = list(s_rule["units"])
    grid = cell["grid"]
    if grid == "bin50":
        fit50, _ = load_verified_data(a, "bin50")
        units = units_full
        Y = fit50[:, units]
        return Y, "bin50_fit_counts", [0, 2200], units, 2200
    fit250, ev250 = load_verified_data(a, "bin250")
    if grid == "split_unit":
        units = list(s_rule["split_unit"][cell["variant"]])
        Y = fit250[:, units]
        return Y, "bin250_fit_counts", [0, 440], units, 440
    units = units_full
    if grid == "split_time":
        w1, w2 = proto["grids"]["split_time"]["windows"]
        a0, a1 = (w1 if cell["variant"] == "w1" else w2)
        Y = fit250[a0:a1][:, units]
        return Y, "bin250_fit_counts", [int(a0), int(a1)], units, int(a1 - a0)
    if grid == "long_t":
        Y = np.vstack([fit250, ev250])[:, units]
        return Y, "bin250_fit_counts+eval_counts", [0, 720], units, 720
    Y = fit250[:, units]
    return Y, "bin250_fit_counts", [0, 440], units, 440


def run_fit_cell(cell: dict) -> dict:
    proto = load_protocol()
    Y, source, win, units, n_bins = _subset_spec(proto, cell)
    dt = float(DT_FOR_GRID[cell["grid"]])
    t0 = time.time()
    fit = m6_plds.fit_plds(Y.astype(np.float64), 1, dt, "poisson", dict(cell["cfg"]),
                           np.random.default_rng(cell["fit_seed"]))
    wall = time.time() - t0
    rec = _base_record(cell)
    rec["data"] = {
        "source": source,
        "bin_window": win,
        "T_bins": n_bins,
        "n_units": len(units),
        "units": units,
        "dt": dt,
        "shape": list(Y.shape),
        "sum_counts": int(Y.sum()),
        "y_sha256": _sha_y(Y),
    }
    rec["fit"] = _fit_to_json(fit, cell, wall)
    return rec


def _poisson_nll_rows(mu: np.ndarray, obs_rows: np.ndarray, n_grid: int) -> np.ndarray:
    """Exact Poisson / tail-at-N NLL per row, log-space (matching frozen conventions)."""
    from scipy.special import gammainc, gammaln
    obs_rows = np.asarray(obs_rows, dtype=np.int64)
    capped = np.minimum(obs_rows, n_grid)
    mu = np.maximum(np.asarray(mu, dtype=np.float64), 1e-300)
    nll = -(capped * np.log(mu) - mu - gammaln(capped + 1.0))
    edge = capped == n_grid
    if np.any(edge):
        tail = np.maximum(gammainc(n_grid, mu), 1e-300)
        nll = np.where(edge, -np.log(tail), nll)
    return np.minimum(nll, -np.log(1e-300))


def run_pred_cell(cell: dict) -> dict:
    proto = load_protocol()
    a = cell["animal"]
    arm = cell["arm"]
    dt = 0.25
    fit250, ev250 = load_verified_data(a, "bin250")
    units = list(proto["strong_unit_rule"]["per_animal"][a]["units"])
    n = len(units)
    Yfit = fit250[:, units]
    Yev = ev250[:, units]
    hist = np.vstack([Yfit, Yev]).astype(np.float64)
    T_fit, T_ev = Yfit.shape[0], Yev.shape[0]

    # K1 fit (same as main seed0)
    t0 = time.time()
    fit = m6_plds.fit_plds(Yfit.astype(np.float64), 1, dt, "poisson", dict(cell["cfg"]),
                           np.random.default_rng(cell["fit_seed"]))
    wall_fit = time.time() - t0
    fit_json = _fit_to_json(fit, cell, wall_fit)
    params1 = _params_from_fit(fit)
    A1 = params1["A"]; Q1 = params1["Q"]; C1 = params1["C"]; b1 = params1["b"]

    main_match = None
    main_path = ROOT / CELL_DIR / f"main_{a}_{arm}_s0.json"
    if main_path.exists():
        mfit = json.loads(main_path.read_text())["fit"]
        main_match = bool(
            mfit["a_hat"] == fit_json["a_hat"] and mfit["q_hat"] == fit_json["q_hat"]
            and mfit["fit_loglik_laplace"] == fit_json["fit_loglik_laplace"]
            and mfit["em_iterations"] == fit_json["em_iterations"]
            and mfit["z_hat"] == fit_json["z_hat"]
        )

    obs = Yev
    capped = np.minimum(obs, N_GRID_MAX)
    ar_n = np.arange(n)

    # S0: homogeneous Poisson from fit-window mean rate
    rates = Yfit.mean(axis=0) / dt
    pmf_s0 = v3.poisson_homogeneous_pmf(rates, dt, N_GRID_MAX)
    nll_s0 = -np.log(pmf_s0[ar_n[None, :], capped])
    pm_s0 = np.broadcast_to(rates[None, :] * dt, (T_ev, n)).copy()

    # EWMA (frozen machinery, selected on subset fit window)
    ewma = mach.ewma_select_halflife(Yfit, dt)
    alpha = np.asarray(ewma["alpha"], dtype=np.float64)
    mubar = np.asarray(ewma["mubar"], dtype=np.float64)
    states = mach.ewma_states(hist, alpha, mubar)
    nll_ewma = np.empty((T_ev, n), dtype=np.float64)
    pm_ewma = np.empty((T_ev, n), dtype=np.float64)
    for r in range(T_ev):
        nll_ewma[r] = p2._ewma_predict_nll_safe(states[T_fit + r - 1], alpha, mubar,
                                                obs[r:r + 1], dt, N_GRID_MAX)[0]
        pm_ewma[r] = np.maximum(mubar + (states[T_fit + r - 1] - mubar) * (1.0 - alpha), 1e-300)

    # K1 filtered predictive
    t0 = time.time()
    _, _, sm1, sP1 = m6_plds._filter_history(hist, params1, "poisson", dt, return_series=True)
    wall_filt1 = time.time() - t0
    nll_k1 = np.empty((T_ev, n), dtype=np.float64)
    pm_k1 = np.empty((T_ev, n), dtype=np.float64)
    rowsum_err = 0.0
    t0 = time.time()
    for r in range(T_ev):
        j = T_fit + r
        mp, Pp = m6_plds._propagate_gaussian(sm1[j - 1].reshape(1), sP1[j - 1].reshape(1, 1), A1, Q1, 1)
        rng = np.random.default_rng(_seed_stream("pred", a, "K1-" + arm, f"j{j}"))
        pmf = m6_plds._pmf_from_gaussian(mp, Pp, C1, b1, dt, "poisson", None, N_GRID_MAX, MC_DRAWS, rng)
        rowsum_err = max(rowsum_err, float(np.max(np.abs(pmf.sum(axis=1) - 1.0))))
        nll_k1[r] = -np.log(pmf[ar_n, capped[r]])
        pm_k1[r] = dt * np.exp(b1 + C1 @ mp + 0.5 * np.sum((C1 @ Pp) * C1, axis=1))
    wall_pred1 = time.time() - t0

    # K4-FULL frozen full-panel baseline
    params4 = load_k4_params(a)
    A4, Q4, C4, b4 = params4["A"], params4["Q"], params4["C"], params4["b"]
    C4s = C4[units]; b4s = b4[units]
    full_hist = np.vstack([fit250, ev250]).astype(np.float64)
    t0 = time.time()
    _, _, sm4, sP4 = m6_plds._filter_history(full_hist, params4, "poisson", dt, return_series=True)
    wall_filt4 = time.time() - t0
    nll_k4 = np.empty((T_ev, n), dtype=np.float64)
    pm_k4 = np.empty((T_ev, n), dtype=np.float64)
    rowsum_err4 = 0.0
    t0 = time.time()
    for r in range(T_ev):
        j = T_fit + r
        mp, Pp = m6_plds._propagate_gaussian(sm4[j - 1], sP4[j - 1], A4, Q4, 1)
        rng = np.random.default_rng(_seed_stream("pred", a, "K4-FULL", f"j{j}"))
        pmf = m6_plds._pmf_from_gaussian(mp, Pp, C4s, b4s, dt, "poisson", None, N_GRID_MAX, MC_DRAWS, rng)
        rowsum_err4 = max(rowsum_err4, float(np.max(np.abs(pmf.sum(axis=1) - 1.0))))
        nll_k4[r] = -np.log(pmf[ar_n, capped[r]])
        pm_k4[r] = dt * np.exp(b4s + C4s @ mp + 0.5 * np.sum((C4s @ Pp) * C4s, axis=1))
    wall_pred4 = time.time() - t0

    finite = bool(
        np.isfinite(nll_k1).all() and np.isfinite(nll_s0).all() and np.isfinite(nll_ewma).all()
        and np.isfinite(nll_k4).all() and np.isfinite(pm_k1).all() and np.isfinite(pm_k4).all()
        and np.isfinite(pm_ewma).all() and np.isfinite(pm_s0).all()
    )
    obs_total = float(obs.sum())

    def _pack(nll, pm, label):
        return {
            "label": label,
            "mean_nll": float(nll.mean()),
            "mean_nll_per_unit": nll.mean(axis=0).tolist(),
            "mean_nll_per_bin": nll.mean(axis=1).tolist(),
            "mean_pred_total": float(pm.sum()),
            "pred_mean_ratio": float(pm.sum() / obs_total) if obs_total > 0 else None,
        }

    arms_out = {
        "K1": {**_pack(nll_k1, pm_k1, f"K1-{arm}"), "a_hat": fit_json["a_hat"], "q_hat": fit_json["q_hat"]},
        "S0": _pack(nll_s0, pm_s0, "S0-homogeneous-poisson"),
        "EWMA": {**_pack(nll_ewma, pm_ewma, "EWMA-C1"), "halflife_s": ewma["halflife_s"].tolist(),
                 "alpha": alpha.tolist()},
        "K4-FULL": _pack(nll_k4, pm_k4, "K4-FULL-frozen-full-panel"),
    }
    deltas = {
        "K1_minus_S0": arms_out["K1"]["mean_nll"] - arms_out["S0"]["mean_nll"],
        "K1_minus_EWMA": arms_out["K1"]["mean_nll"] - arms_out["EWMA"]["mean_nll"],
        "K1_minus_K4FULL": arms_out["K1"]["mean_nll"] - arms_out["K4-FULL"]["mean_nll"],
        "EWMA_minus_S0": arms_out["EWMA"]["mean_nll"] - arms_out["S0"]["mean_nll"],
        "K4FULL_minus_S0": arms_out["K4-FULL"]["mean_nll"] - arms_out["S0"]["mean_nll"],
    }
    rec = _base_record(cell)
    rec["data"] = {
        "units": units,
        "n_units": n,
        "dt": dt,
        "fit_bins": T_fit,
        "eval_bins": T_ev,
        "y_fit_sha256": _sha_y(Yfit),
        "y_eval_sha256": _sha_y(Yev),
        "eval_sum_counts": int(obs.sum()),
        "n_obs_at_cap": int((obs >= N_GRID_MAX).sum()),
        "n_grid_max": N_GRID_MAX,
        "mc_draws": MC_DRAWS,
    }
    rec["fit"] = fit_json
    rec["main_seed0_bitwise_match"] = main_match
    rec["arms"] = arms_out
    rec["deltas"] = deltas
    rec["frac_bins_better_vs_S0"] = float(np.mean(nll_k1.mean(axis=1) < nll_s0.mean(axis=1)))
    rec["frac_bins_better_vs_EWMA"] = float(np.mean(nll_k1.mean(axis=1) < nll_ewma.mean(axis=1)))
    rec["pmf_rowsum_max_err"] = max(rowsum_err, rowsum_err4)
    rec["finite"] = finite
    rec["timings_s"] = {
        "fit_k1": round(wall_fit, 3),
        "filter_k1": round(wall_filt1, 3),
        "pred_k1": round(wall_pred1, 3),
        "filter_k4full": round(wall_filt4, 3),
        "pred_k4full": round(wall_pred4, 3),
    }
    return rec


def run_cell(idx: int) -> dict:
    verify_protocol()
    cells = build_cells()
    cell = cells[idx]
    old = _reuse_existing(cell)
    if old is not None:
        return old
    if cell["grid"] == "pred":
        rec = run_pred_cell(cell)
    else:
        rec = run_fit_cell(cell)
    out_dir = ROOT / CELL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(out_dir / f"{cell['cell_key']}.json", rec)
    return rec


# ------------------------------- aggregate -------------------------------

def _med(vals):
    vals = [v for v in vals if v is not None]
    return float(statistics.median(vals)) if vals else None


def _corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.size < 3:
        return None
    x = x - x.mean()
    y = y - y.mean()
    sx = float(np.sqrt(np.mean(x * x)))
    sy = float(np.sqrt(np.mean(y * y)))
    if sx < 1e-12 or sy < 1e-12:
        return None
    return float(np.mean(x * y) / (sx * sy))


def _abs_corr(x, y):
    c = _corr(x, y)
    return None if c is None else float(abs(c))


def _band(a):
    if a is None:
        return None
    if a < 0.90:
        return "fast_lt_0.90"
    if a < 0.965:
        return "moderate_ou_0.90_0.965"
    if a < 0.985:
        return "slow_ou_0.965_0.985"
    return "near_unit_ge_0.985"


def aggregate() -> dict:
    recalc = verify_protocol()
    proto = load_protocol()
    cells = build_cells()
    idx: dict = {}
    missing = []
    loaded = 0
    for c in cells:
        p = ROOT / CELL_DIR / f"{c['cell_key']}.json"
        if not p.exists():
            missing.append(c["cell_key"])
            continue
        row = json.loads(p.read_text())
        if row.get("protocol_sha256") != PROTOCOL_SHA256 or row.get("protocol_recalculated_sha256") != PROTOCOL_SHA256:
            raise RuntimeError(f"cell protocol sha mismatch {c['cell_key']}")
        idx[(c["grid"], c["animal"], c["arm"], c["variant"], int(c["seed_idx"]))] = row
        loaded += 1
    print(f"[aggregate] loaded {loaded}/{len(cells)} cells, missing {len(missing)}", flush=True)
    if missing:
        raise SystemExit(f"[aggregate] missing cells: {missing[:20]}")

    cohort = proto["data"]["cohort"]

    def _c(grid, animal, arm, variant="full", seed_idx=0):
        return idx[(grid, animal, arm, variant, int(seed_idx))]["fit"]

    def _row(grid, animal, arm, variant="full", seed_idx=0):
        return idx[(grid, animal, arm, variant, int(seed_idx))]

    # ---- main: fit health, a/q, seed stability ----
    main_tbl: dict = {}
    for a in cohort:
        main_tbl[a] = {}
        for arm in ARMS:
            fs = [_c("main", a, arm, "full", si) for si in SEEDS]
            a_vals = [f["a_hat"] for f in fs]
            q_vals = [f["q_hat"] for f in fs]
            ll_vals = [f["fit_loglik_laplace"] for f in fs]
            zs = [np.asarray(f["z_hat"], dtype=np.float64) for f in fs]
            pairs = []
            for i in range(len(zs)):
                for j in range(i + 1, len(zs)):
                    pairs.append(_corr(zs[i], zs[j]))
            abs_pairs = [None if p is None else abs(p) for p in pairs]
            med_a = _med(a_vals)
            main_tbl[a][arm] = {
                "n_seeds": len(fs),
                "a_hat": a_vals,
                "q_hat": q_vals,
                "fit_loglik_laplace": ll_vals,
                "converged": [f["converged"] for f in fs],
                "converged_frac": float(np.mean([f["converged"] for f in fs])),
                "em_iterations": [f["em_iterations"] for f in fs],
                "finite": [f["finite"] for f in fs],
                "finite_all": bool(all(f["finite"] for f in fs)),
                "hit_cap": [f["hit_cap"] for f in fs],
                "hit_cap_count": int(sum(f["hit_cap"] for f in fs)),
                "hit_cap_any": bool(any(f["hit_cap"] for f in fs)),
                "a_hat_med": med_a,
                "a_hat_min": float(min(a_vals)),
                "a_hat_max": float(max(a_vals)),
                "a_hat_range": float(max(a_vals) - min(a_vals)),
                "q_hat_med": _med(q_vals),
                "ll_med": _med(ll_vals),
                "band_med": _band(med_a),
                "seed_pair_corr": pairs,
                "seed_min_abs_corr": (float(min(abs_pairs)) if all(p is not None for p in abs_pairs) else None),
                "z_std_med": _med([f["z_std"] for f in fs]),
                "distance_to_cap": (float(proto["fitters"][arm]["spectral_cap"]) - abs(med_a)) if med_a is not None else None,
            }

    # ---- E-CAPDIFF: paired same-seed differences ----
    capdiff: dict = {}
    for a in cohort:
        da, dq, dll = [], [], []
        hit_cap_cap, hit_cap_free = 0, 0
        for si in SEEDS:
            fc = _c("main", a, "F-CAP", "full", si)
            ff = _c("main", a, "F-FREE", "full", si)
            da.append(fc["a_hat"] - ff["a_hat"])
            dq.append(fc["q_hat"] - ff["q_hat"])
            dll.append(fc["fit_loglik_laplace"] - ff["fit_loglik_laplace"])
            hit_cap_cap += int(fc["hit_cap"])
            hit_cap_free += int(ff["hit_cap"])
        capdiff[a] = {
            "delta_a": da,
            "delta_q": dq,
            "delta_ll": dll,
            "med_abs_delta_a": _med([abs(x) for x in da]),
            "max_abs_delta_a": float(max(abs(x) for x in da)),
            "med_abs_delta_q": _med([abs(x) for x in dq]),
            "hit_cap_F_CAP": hit_cap_cap,
            "hit_cap_F_FREE": hit_cap_free,
        }

    # ---- E-TRACK: split-unit ----
    track: dict = {}
    for a in cohort:
        track[a] = {}
        for arm in ARMS:
            zA = np.asarray(_c("split_unit", a, arm, "A", 0)["z_hat"], dtype=np.float64)
            zB = np.asarray(_c("split_unit", a, arm, "B", 0)["z_hat"], dtype=np.float64)
            zF = np.asarray(_c("main", a, arm, "full", 0)["z_hat"], dtype=np.float64)
            track[a][arm] = {
                "a_A": _c("split_unit", a, arm, "A", 0)["a_hat"],
                "a_B": _c("split_unit", a, arm, "B", 0)["a_hat"],
                "q_A": _c("split_unit", a, arm, "A", 0)["q_hat"],
                "q_B": _c("split_unit", a, arm, "B", 0)["q_hat"],
                "rho_split": _abs_corr(zA, zB),
                "rho_A_full": _abs_corr(zA, zF),
                "rho_B_full": _abs_corr(zB, zF),
                "sign_split": (None if _corr(zA, zB) is None else ("same" if _corr(zA, zB) >= 0 else "flip")),
            }

    # ---- E-TIME: split window ----
    time_tbl: dict = {}
    for a in cohort:
        time_tbl[a] = {}
        for arm in ARMS:
            f1 = _c("split_time", a, arm, "w1", 0)
            f2 = _c("split_time", a, arm, "w2", 0)
            q1, q2 = f1["q_hat"], f2["q_hat"]
            time_tbl[a][arm] = {
                "a_w1": f1["a_hat"],
                "a_w2": f2["a_hat"],
                "abs_delta_a": float(abs(f1["a_hat"] - f2["a_hat"])),
                "q_w1": q1,
                "q_w2": q2,
                "q_ratio_w2_w1": (float(q2 / q1) if q1 > 0 else None),
                "ll_per_bin_w1": float(f1["fit_loglik_laplace"] / 220.0),
                "ll_per_bin_w2": float(f2["fit_loglik_laplace"] / 220.0),
                "converged_w1": f1["converged"],
                "converged_w2": f2["converged"],
            }

    # ---- E-T720: concatenated long window ----
    t720: dict = {}
    for a in cohort:
        t720[a] = {}
        for arm in ARMS:
            f720 = _c("long_t", a, arm, "x", 0)
            f440 = _c("main", a, arm, "full", 0)
            z720 = np.asarray(f720["z_hat"], dtype=np.float64)
            z440 = np.asarray(f440["z_hat"], dtype=np.float64)
            t720[a][arm] = {
                "a_720": f720["a_hat"],
                "a_440": f440["a_hat"],
                "delta_a": float(f720["a_hat"] - f440["a_hat"]),
                "q_720": f720["q_hat"],
                "q_440": f440["q_hat"],
                "q_ratio_720_440": (float(f720["q_hat"] / f440["q_hat"]) if f440["q_hat"] > 0 else None),
                "corr_track_0_440_signed": _corr(z720[:440], z440),
                "corr_track_0_440_abs": _abs_corr(z720[:440], z440),
                "converged": f720["converged"],
                "em_iterations": f720["em_iterations"],
                "hit_cap": f720["hit_cap"],
            }

    # ---- E-RES50: bin50 resolution consistency ----
    res50: dict = {}
    for a in cohort:
        res50[a] = {}
        units = proto["strong_unit_rule"]["per_animal"][a]["units"]
        for arm in ARMS:
            f50 = _c("bin50", a, arm, "x", 0)
            f250 = _c("main", a, arm, "full", 0)
            a50, q50 = f50["a_hat"], f50["q_hat"]
            a250, q250 = f250["a_hat"], f250["q_hat"]
            implied = float(a250 ** 0.2) if a250 > 0 else None
            z50 = np.asarray(f50["z_hat"], dtype=np.float64)
            z250 = np.asarray(f250["z_hat"], dtype=np.float64)
            z50_blk = z50.reshape(440, 5).mean(axis=1)
            C50 = np.asarray(f50["params"]["C"], dtype=np.float64).reshape(-1)
            C250 = np.asarray(f250["params"]["C"], dtype=np.float64).reshape(-1)
            b50 = np.asarray(f50["params"]["b"], dtype=np.float64).reshape(-1)
            b250 = np.asarray(f250["params"]["b"], dtype=np.float64).reshape(-1)
            stat50 = float(q50 / (1.0 - a50 * a50)) if abs(a50) < 1.0 else None
            stat250 = float(q250 / (1.0 - a250 * a250)) if abs(a250) < 1.0 else None
            q_implied = (float(q250 * (1.0 - a50 * a50) / (1.0 - a250 * a250))
                         if abs(a50) < 1.0 and abs(a250) < 1.0 else None)
            res50[a][arm] = {
                "a_50": a50,
                "q_50": q50,
                "a_250": a250,
                "q_250": q250,
                "implied_a50_from_a250": implied,
                "abs_delta_a": (None if implied is None else float(abs(a50 - implied))),
                "q_implied_from_q250": q_implied,
                "q_ratio_50_to_implied": (float(q50 / q_implied) if q_implied and q_implied > 0 else None),
                "stat_var_50": stat50,
                "stat_var_250": stat250,
                "stat_var_ratio": (float(stat50 / stat250) if stat50 is not None and stat250 else None),
                "corr_track_block5_signed": _corr(z50_blk, z250),
                "corr_track_block5_abs": _abs_corr(z50_blk, z250),
                "corr_C_signed": _corr(C50, C250),
                "corr_C_abs": _abs_corr(C50, C250),
                "med_b_shift_minus_log5": _med((b50 - b250 - float(np.log(5.0))).tolist()),
                "converged": f50["converged"],
                "em_iterations": f50["em_iterations"],
                "hit_cap": f50["hit_cap"],
            }

    # ---- E-PRED ----
    pred_tbl: dict = {}
    for a in cohort:
        pred_tbl[a] = {}
        for arm in ARMS:
            row = _row("pred", a, arm, "x", 0)
            arms_out = row["arms"]
            pred_tbl[a][arm] = {
                "mean_nll": {k: arms_out[k]["mean_nll"] for k in ("K1", "S0", "EWMA", "K4-FULL")},
                "delta_K1_minus_S0": row["deltas"]["K1_minus_S0"],
                "delta_K1_minus_EWMA": row["deltas"]["K1_minus_EWMA"],
                "delta_K1_minus_K4FULL": row["deltas"]["K1_minus_K4FULL"],
                "delta_EWMA_minus_S0": row["deltas"]["EWMA_minus_S0"],
                "delta_K4FULL_minus_S0": row["deltas"]["K4FULL_minus_S0"],
                "frac_bins_better_vs_S0": row["frac_bins_better_vs_S0"],
                "frac_bins_better_vs_EWMA": row["frac_bins_better_vs_EWMA"],
                "pred_mean_ratio": {k: arms_out[k]["pred_mean_ratio"] for k in ("K1", "S0", "EWMA", "K4-FULL")},
                "pmf_rowsum_max_err": row["pmf_rowsum_max_err"],
                "finite": row["finite"],
                "main_seed0_bitwise_match": row.get("main_seed0_bitwise_match"),
                "a_hat": row["fit"]["a_hat"],
                "q_hat": row["fit"]["q_hat"],
                "halflife_s": arms_out["EWMA"]["halflife_s"],
            }
        rc, rf = _row("pred", a, "F-CAP", "x", 0), _row("pred", a, "F-FREE", "x", 0)
        pred_tbl[a]["baseline_max_abs_diff_CAP_vs_FREE"] = max(
            abs(rc["arms"][k]["mean_nll"] - rf["arms"][k]["mean_nll"]) for k in ("S0", "EWMA", "K4-FULL")
        )
        pred_tbl[a]["paired_delta_K1_CAP_minus_FREE"] = (
            rc["arms"]["K1"]["mean_nll"] - rf["arms"]["K1"]["mean_nll"]
        )

    # ---- usability gates ----
    all_main = [main_tbl[a][arm] for a in cohort for arm in ARMS]
    finite_frac = float(np.mean([1.0 if m["finite_all"] else 0.0 for m in all_main]))
    conv_frac = float(np.mean([m["converged_frac"] for m in all_main]))
    conv_frac_by_arm = {arm: float(np.mean([main_tbl[a][arm]["converged_frac"] for a in cohort])) for arm in ARMS}
    u1_pass = bool(finite_frac == 1.0 and conv_frac >= 0.90)

    def _gate(name, kind, values, good, criterion):
        passes = [a for a in cohort if values.get(a) is not None and good(values[a])]
        fails = [a for a in cohort if a not in passes]
        return {
            "criterion": criterion,
            "kind": kind,
            "values": values,
            "animals_pass": passes,
            "animals_fail": fails,
            "n_pass": len(passes),
            "n_animals": len(cohort),
            "pass": bool(len(passes) >= 5),
        }

    gates = {
        "U1-FIT": {
            "criterion": proto["usability_gates"]["U1-FIT"]["criterion"],
            "kind": "verdict",
            "finite_fraction_main": finite_frac,
            "converged_fraction_main": conv_frac,
            "converged_fraction_by_arm": conv_frac_by_arm,
            "pass": u1_pass,
        },
        "U2-SEED": _gate(
            "U2-SEED", "verdict",
            {a: main_tbl[a]["F-CAP"]["seed_min_abs_corr"] for a in cohort},
            lambda v: v >= 0.80,
            proto["usability_gates"]["U2-SEED"]["criterion"],
        ),
        "U3-TRACK": _gate(
            "U3-TRACK", "verdict",
            {a: track[a]["F-CAP"]["rho_split"] for a in cohort},
            lambda v: v >= 0.80,
            proto["usability_gates"]["U3-TRACK"]["criterion"],
        ),
        "U4-PRED": _gate(
            "U4-PRED", "verdict",
            {a: pred_tbl[a]["F-CAP"]["delta_K1_minus_S0"] for a in cohort},
            lambda v: v < 0.0,
            proto["usability_gates"]["U4-PRED"]["criterion"],
        ),
        "U5-TIME": _gate(
            "U5-TIME", "verdict",
            {a: time_tbl[a]["F-CAP"]["abs_delta_a"] for a in cohort},
            lambda v: v <= 0.05,
            proto["usability_gates"]["U5-TIME"]["criterion"],
        ),
        "U6-RES50": _gate(
            "U6-RES50", "advisory",
            {a: res50[a]["F-CAP"]["abs_delta_a"] for a in cohort},
            lambda v: v <= 0.02,
            proto["usability_gates"]["U6-RES50"]["criterion"],
        ),
        "U7-T720": _gate(
            "U7-T720", "advisory",
            {a: abs(t720[a]["F-CAP"]["delta_a"]) for a in cohort},
            lambda v: v <= 0.05,
            proto["usability_gates"]["U7-T720"]["criterion"],
        ),
        "U8-CAP": {
            "criterion": proto["usability_gates"]["U8-CAP"]["criterion"],
            "kind": "descriptive",
            "hit_cap_cells": {a: {arm: main_tbl[a][arm]["hit_cap_count"] for arm in ARMS} for a in cohort},
            "med_abs_delta_a": {a: capdiff[a]["med_abs_delta_a"] for a in cohort},
            "max_abs_delta_a": {a: capdiff[a]["max_abs_delta_a"] for a in cohort},
        },
    }
    advisory = ("U6-RES50", "U7-T720")
    verdict_gates = ("U1-FIT", "U2-SEED", "U3-TRACK", "U4-PRED", "U5-TIME")
    n_pass_verdict = sum(1 for g in verdict_gates if gates[g]["pass"])
    if all(gates[g]["pass"] for g in verdict_gates):
        verdict = "usable_within_scope"
    elif gates["U1-FIT"]["pass"] and n_pass_verdict >= 4:
        verdict = "partially_usable"
    else:
        verdict = "not_usable"

    summary = {
        "verdict": verdict,
        "n_pass_verdict_gates": n_pass_verdict,
        "converged_fraction_main": conv_frac,
        "converged_fraction_by_arm": conv_frac_by_arm,
        "finite_fraction_main": finite_frac,
        "hit_cap_fraction_main": {
            arm: float(np.mean([main_tbl[a][arm]["hit_cap_count"] / 3.0 for a in cohort])) for arm in ARMS
        },
        "a_hat_med_F-CAP": {a: main_tbl[a]["F-CAP"]["a_hat_med"] for a in cohort},
        "a_hat_med_F-FREE": {a: main_tbl[a]["F-FREE"]["a_hat_med"] for a in cohort},
        "q_hat_med_F-CAP": {a: main_tbl[a]["F-CAP"]["q_hat_med"] for a in cohort},
        "q_hat_med_F-FREE": {a: main_tbl[a]["F-FREE"]["q_hat_med"] for a in cohort},
        "band_med_F-CAP": {a: main_tbl[a]["F-CAP"]["band_med"] for a in cohort},
        "band_med_F-FREE": {a: main_tbl[a]["F-FREE"]["band_med"] for a in cohort},
        "seed_min_abs_corr_F-CAP": {a: main_tbl[a]["F-CAP"]["seed_min_abs_corr"] for a in cohort},
        "rho_split_F-CAP": {a: track[a]["F-CAP"]["rho_split"] for a in cohort},
        "delta_K1_minus_S0_F-CAP": {a: pred_tbl[a]["F-CAP"]["delta_K1_minus_S0"] for a in cohort},
        "abs_delta_time_F-CAP": {a: time_tbl[a]["F-CAP"]["abs_delta_a"] for a in cohort},
    }

    score = {
        "schema": SCHEMA_SCORE,
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": recalc,
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "cells": {"expected": len(cells), "loaded": loaded, "complete": True},
        "cohort": cohort,
        "usability_gates": gates,
        "overall_verdict": verdict,
        "summary": summary,
        "tables": {
            "main": main_tbl,
            "capdiff": capdiff,
            "track": track,
            "time": time_tbl,
            "t720": t720,
            "res50": res50,
            "pred": pred_tbl,
        },
    }
    _atomic_write_json(ROOT / SCORE_PATH, score)
    print(f"[aggregate] wrote {SCORE_PATH} verdict={verdict} gates_pass={n_pass_verdict}/5", flush=True)
    return score


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    if cmd == "grid":
        cells = build_cells()
        print(len(cells))
        for i, c in enumerate(cells):
            print(i, c["cell_key"])
        return
    if cmd == "run":
        rec = run_cell(int(sys.argv[2]))
        c = rec["cell"]
        f = rec["fit"]
        print(f"done {c['cell_key']} a={f['a_hat']:.5f} q={f['q_hat']:.5f} "
              f"conv={f['converged']} it={f['em_iterations']} hit_cap={f['hit_cap']}", flush=True)
        return
    if cmd == "run-chunk":
        start, end = int(sys.argv[2]), int(sys.argv[3])
        t0 = time.time()
        for i in range(start, end):
            rec = run_cell(i)
            c = rec["cell"]
            if c["grid"] == "pred":
                print(f"[chunk {start}:{end}] {i} {c['cell_key']} nll_delta={rec['deltas']['K1_minus_S0']:+.4f} "
                      f"t={time.time()-t0:.0f}s", flush=True)
            else:
                f = rec["fit"]
                print(f"[chunk {start}:{end}] {i} {c['cell_key']} a={f['a_hat']:.5f} q={f['q_hat']:.5f} "
                      f"conv={f['converged']} it={f['em_iterations']} hit_cap={f['hit_cap']} "
                      f"t={time.time()-t0:.0f}s", flush=True)
        print(f"[chunk {start}:{end}] complete in {time.time()-t0:.0f}s", flush=True)
        return
    if cmd == "aggregate":
        aggregate()
        return
    raise SystemExit(f"unknown cmd {cmd}")


if __name__ == "__main__":
    main()
