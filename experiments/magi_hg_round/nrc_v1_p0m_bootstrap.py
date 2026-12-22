"""NRC v1 P0-M parametric bootstrap max-T joint null calibration (new files only).

This module never modifies old P0-M cells/results and never re-scores the old
M-MC gate.  It simulates B independent parametric bootstrap replicates with the
new pre-registered prefix, strictly following p0m._simulate_one semantics.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from experiments.magi_hg_round import nrc_v1_common as N
from experiments.magi_hg_round import p0defg_common as C
from experiments.magi_hg_round import p0klmnop_common as K

SCORE_PATH = "results/magi_hg/nrc_v1_p0m_bootstrap_score.json"
VALIDATION_PATH = "results/magi_hg/nrc_v1_p0m_bootstrap_validation.json"

_WORKER_SPECS = None
_WORKER_CFG = None


def _seed_rule(prefix: str, animal: str, arm: str, seed_index: int,
               global_draw: int) -> int:
    # Frozen protocol gives seed_for(prefix, animal, arm, seed_index, draw).
    # For B distinct bootstrap replicates we use a single global draw stream:
    # global_draw = boot_rep * draws + draw.  This keeps the frozen prefix,
    # animal, arm and seed_index arguments unchanged and makes each replicate's
    # 128 draws disjoint.
    return N.seed_for(prefix, animal, arm, int(seed_index), int(global_draw))


def _load_params_from_p0h(p0h_path: str, arm_name: str) -> dict:
    p0h = N.load_json(p0h_path)
    arm = p0h["arms"][arm_name]
    params = {k: np.asarray(arm["params"][k], dtype=np.float64)
              for k in ("A", "Q", "mu0", "V0", "C", "b")}
    if arm["params"].get("r") is not None:
        params["r"] = np.asarray(arm["params"]["r"], dtype=np.float64)
    return params


def _check_old_cells(proto: dict):
    """Verify the 12 frozen old P0-M cells and their observed max |z|."""
    p0m = proto["p0m_bootstrap"]
    tol = 1e-12
    per_cell = {}
    problems = []
    global_max = -1.0
    global_label = None
    for key in sorted(p0m["cells"].keys()):
        rec = p0m["cells"][key]
        path = rec["cell_path"]
        got_sha = N.sha_file(path)
        sha_ok = bool(got_sha == rec["cell_sha256"])
        if not sha_ok:
            problems.append(f"{key}: cell sha mismatch")
        cell = N.load_json(path)
        z_vals = []
        old_gates = cell.get("gates", {})
        for seed in cell.get("seeds", []):
            z_vals.extend([float(x) for x in seed.get("z_mean", [])])
            z_vals.extend([float(x) for x in seed.get("z_var", [])])
        z_count = len(z_vals)
        cell_max = float(max(abs(x) for x in z_vals)) if z_vals else float("nan")
        max_diff = abs(cell_max - float(rec["old_observed_cell_max_abs_z"]))
        if z_count != int(rec["old_observed_z_count"]):
            problems.append(f"{key}: z_count {z_count} != {rec['old_observed_z_count']}")
        if max_diff > tol:
            problems.append(f"{key}: cell max diff {max_diff} > {tol}")
        if cell_max > global_max:
            global_max = cell_max
            global_label = key
        per_cell[key] = {
            "cell_path": path,
            "cell_sha256_expected": rec["cell_sha256"],
            "cell_sha256_got": got_sha,
            "cell_sha_ok": sha_ok,
            "z_count": z_count,
            "old_observed_cell_max_abs_z": float(rec["old_observed_cell_max_abs_z"]),
            "old_cell_max_abs_z_recomputed": cell_max,
            "old_cell_max_abs_diff": float(max_diff),
            "model": rec["model"],
            "old_gates": {k: bool(v) for k, v in sorted(old_gates.items())},
            "old_M_MC": bool(old_gates.get("M-MC", False)),
            "old_M_GH": bool(old_gates.get("M-GH", False)),
        }
    obs = float(p0m["observed_T_max"])
    global_diff = abs(global_max - obs)
    if global_diff > tol:
        problems.append(f"global observed max diff {global_diff} > {tol}")
    if global_label != p0m["observed_T_max_label"]:
        problems.append(
            f"global observed max label {global_label} != {p0m['observed_T_max_label']}")
    summary = {
        "per_cell": per_cell,
        "global_max": global_max,
        "global_label": global_label,
        "protocol_observed_T_max": obs,
        "protocol_observed_label": p0m["observed_T_max_label"],
        "global_max_abs_diff": float(global_diff),
        "all_z_counts": int(sum(v["z_count"] for v in per_cell.values())),
        "all_sha_ok": bool(all(v["cell_sha_ok"] for v in per_cell.values())),
        "all_old_M_MC_false": bool(all(not v["old_M_MC"] for v in per_cell.values())),
        "all_old_M_GH_false": bool(all(not v["old_M_GH"] for v in per_cell.values())),
        "tol": tol,
        "problems": problems,
        "ok": bool(len(problems) == 0),
    }
    return summary


def _build_specs(proto: dict):
    p0m = proto["p0m_bootstrap"]
    old_checks = _check_old_cells(proto)
    if not old_checks["ok"]:
        raise RuntimeError(f"old P0-M cell checks failed: {old_checks['problems']}")
    specs = []
    for key in sorted(p0m["cells"].keys()):
        rec = p0m["cells"][key]
        cell = N.load_json(rec["cell_path"])
        dc = cell.get("data_checks", {})
        p0h_path = dc.get("p0h_cell_path")
        if not p0h_path:
            raise RuntimeError(f"{key}: missing p0h_cell_path in old p0m cell")
        p0h_sha = N.sha_file(p0h_path)
        if dc.get("p0h_cell_sha256") and p0h_sha != dc["p0h_cell_sha256"]:
            raise RuntimeError(f"{key}: p0h cell sha mismatch")
        model = str(rec["model"])
        if model != str(cell.get("model")):
            raise RuntimeError(f"{key}: model mismatch protocol vs old cell")
        animal = str(rec["animal"])
        arm_name = str(rec["arm"])
        if cell.get("animal") != animal or cell.get("arm") != arm_name:
            raise RuntimeError(f"{key}: animal/arm mismatch protocol vs old cell")
        link, family = C.model_link_family(model)
        if link != "softplus":
            raise RuntimeError(f"{key}: unexpected link {link}")
        if family not in ("poisson", "nb"):
            raise RuntimeError(f"{key}: unexpected family {family}")
        params = _load_params_from_p0h(p0h_path, arm_name)
        A = params["A"]
        Q = K.sym_floor(params["Q"], 1e-12)
        Cmat = params["C"]
        b = params["b"]
        k = int(A.shape[0])
        n = int(Cmat.shape[0])
        a_mean = np.asarray(rec["analytic_mean_order1024"], dtype=np.float64)
        a_var = np.asarray(rec["analytic_var_order1024"], dtype=np.float64)
        if a_mean.shape != (n,) or a_var.shape != (n,):
            raise RuntimeError(
                f"{key}: analytic shape mismatch mean={a_mean.shape} var={a_var.shape} n={n}")
        if model == "E3_frozen" or model == "E3":
            if "r" not in params:
                raise RuntimeError(f"{key}: E3 missing r")
            if family != "nb":
                raise RuntimeError(f"{key}: E3 family {family} != nb")
            if params["r"].shape != (n,):
                raise RuntimeError(f"{key}: r shape mismatch")
        elif family != "poisson":
            raise RuntimeError(f"{key}: E1 family {family} != poisson")
        Pinf = K.sym_floor(K.stationary_geometry(params)["Pinf"], 1e-12)
        Lp = np.linalg.cholesky(Pinf)
        Lq = np.linalg.cholesky(Q)
        specs.append({
            "key": key,
            "animal": animal,
            "arm": arm_name,
            "model": model,
            "family": family,
            "link": link,
            "params": params,
            "A": A,
            "C": Cmat,
            "b": b,
            "r": params.get("r"),
            "Lp": Lp,
            "Lq": Lq,
            "k": k,
            "n": n,
            "analytic_mean": a_mean,
            "analytic_var": a_var,
            "p0h_cell_path": p0h_path,
            "p0h_cell_sha256": p0h_sha,
        })
    return specs, old_checks


def _init_worker(specs, cfg):
    global _WORKER_SPECS, _WORKER_CFG
    _WORKER_SPECS = specs
    _WORKER_CFG = cfg


def _simulate_seed_group(spec: dict, seed_index: int, boot_rep: int,
                         draws: int, steps: int, prefix: str):
    """Vectorized z path + exact per-draw RNG stream replication of _simulate_one."""
    A = spec["A"]
    Cmat = spec["C"]
    b = spec["b"]
    Lp = spec["Lp"]
    Lq = spec["Lq"]
    k = spec["k"]
    n = spec["n"]
    model = spec["model"]
    family = spec["family"]
    link = spec["link"]
    animal = spec["animal"]
    arm = spec["arm"]
    r_vec = spec["r"]

    rngs = []
    for d in range(draws):
        global_draw = boot_rep * draws + d
        seed = _seed_rule(prefix, animal, arm, seed_index, global_draw)
        rngs.append(np.random.default_rng(seed))

    eps = np.empty((draws, steps, k), dtype=np.float64)
    for d in range(draws):
        eps[d] = rngs[d].standard_normal((steps, k))

    z = np.empty((draws, steps, k), dtype=np.float64)
    z[:, 0, :] = eps[:, 0, :] @ Lp.T
    ELq = eps @ Lq.T
    AT = A.T
    for t in range(1, steps):
        z[:, t, :] = z[:, t - 1, :] @ AT + ELq[:, t, :]

    eta = z @ Cmat.T + b
    g, _, _, _ = C.link_eval(eta, link, K.LMAX)
    lam = np.clip(K.DT * g, 0.0, 1e7)

    d_means = np.empty((draws, n), dtype=np.float64)
    d_vars = np.empty((draws, n), dtype=np.float64)
    if family == "poisson":
        for d in range(draws):
            Y = rngs[d].poisson(lam[d])
            d_means[d] = np.mean(Y, axis=0)
            d_vars[d] = np.var(Y, axis=0, ddof=0)
    else:
        for d in range(draws):
            Y = np.empty((steps, n), dtype=np.float64)
            for u in range(n):
                rr = float(r_vec[u])
                rate = rngs[d].gamma(shape=rr, scale=lam[d, :, u] / rr)
                Y[:, u] = rngs[d].poisson(np.clip(rate, 0.0, 1e7))
            d_means[d] = np.mean(Y, axis=0)
            d_vars[d] = np.var(Y, axis=0, ddof=0)
    return d_means, d_vars


def _compute_replicate(boot_rep: int):
    """Compute one bootstrap replicate: returns (T_b, per_cell_T dict)."""
    specs = _WORKER_SPECS
    cfg = _WORKER_CFG
    draws = int(cfg["draws"])
    seeds = int(cfg["seeds"])
    steps = int(cfg["steps"])
    prefix = str(cfg["seed_prefix"])
    per_cell_T = {}
    T_b = -1.0
    for spec in specs:
        z_abs = []
        for si in range(seeds):
            d_means, d_vars = _simulate_seed_group(
                spec, si, boot_rep, draws, steps, prefix)
            gen_mean = np.mean(d_means, axis=0)
            gen_mean_se = np.std(d_means, axis=0, ddof=1) / math.sqrt(draws)
            z_mean = (gen_mean - spec["analytic_mean"]) / np.maximum(
                gen_mean_se, 1e-15)
            gen_var = np.mean(d_vars, axis=0)
            gen_var_se = np.std(d_vars, axis=0, ddof=1) / math.sqrt(draws)
            z_var = (gen_var - spec["analytic_var"]) / np.maximum(
                gen_var_se, 1e-15)
            z_abs.extend(np.abs(z_mean).tolist())
            z_abs.extend(np.abs(z_var).tolist())
        cell_T = float(max(z_abs))
        per_cell_T[spec["key"]] = cell_T
        if cell_T > T_b:
            T_b = cell_T
    return float(T_b), per_cell_T


def _summary(vals) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std_ddof1": float(np.std(arr, ddof=1)),
        "q90": float(np.quantile(arr, 0.90, method="linear")),
        "q95": float(np.quantile(arr, 0.95, method="linear")),
        "q99": float(np.quantile(arr, 0.99, method="linear")),
    }


def _top_common(proto_sha: str, design_sha: str, fchecks: dict):
    return {
        "schema": N.SCHEMA + ".p0m_bootstrap",
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "protocol_path": N.PROTOCOL_PATH,
        "protocol_sha256": proto_sha,
        "design_doc": N.DESIGN_DOC,
        "design_sha256": design_sha,
        "frozen_checks": {
            "frozen_count": fchecks["frozen_count"],
            "old_readonly_count": fchecks["old_readonly_count"],
            "frozen_all_ok": bool(fchecks["frozen_all_ok"]),
            "old_all_ok": bool(fchecks["old_all_ok"]),
        },
    }


def run(workers: int | None = None) -> int:
    t0 = time.time()
    proto, fchecks = N.load_protocol()
    proto_sha = N.sha_file(N.PROTOCOL_PATH)
    design_sha = N.sha_file(N.DESIGN_DOC)
    p0m = proto["p0m_bootstrap"]
    B = int(p0m["B"])
    alpha = float(p0m["alpha"])
    draws = int(p0m["draws"])
    seeds = int(p0m["seeds"])
    steps = int(p0m["steps"])
    prefix = str(p0m["seed_prefix"])
    T_obs = float(p0m["observed_T_max"])
    specs, old_checks = _build_specs(proto)
    cfg = {
        "draws": draws,
        "seeds": seeds,
        "steps": steps,
        "seed_prefix": prefix,
    }
    max_workers = min(6, os.cpu_count() or 1)
    if workers is not None and workers > 0:
        max_workers = min(6, int(workers))
    print(f"[bootstrap] B={B} cells={len(specs)} draws={draws} seeds={seeds} "
          f"steps={steps} workers={max_workers}", flush=True)

    T_values = [None] * B
    per_cell_values = {s["key"]: [None] * B for s in specs}
    done = 0
    with cf.ProcessPoolExecutor(
            max_workers=max_workers, initializer=_init_worker,
            initargs=(specs, cfg)) as ex:
        futures = {ex.submit(_compute_replicate, b): b for b in range(B)}
        for fut in cf.as_completed(futures):
            b = futures[fut]
            T_b, cell_T = fut.result()
            T_values[b] = float(T_b)
            for key, val in cell_T.items():
                per_cell_values[key][b] = float(val)
            done += 1
            if done % 20 == 0 or done == B:
                print(f"[bootstrap] completed {done}/{B} t={time.time() - t0:.1f}s",
                      flush=True)

    T_arr = np.asarray(T_values, dtype=np.float64)
    count_ge = int(np.sum(T_arr >= T_obs))
    p_value = float((1.0 + count_ge) / (B + 1.0))
    q95 = float(np.quantile(T_arr, 0.95, method="linear"))
    gate = bool(p_value > alpha and T_obs <= q95)
    global_summary = _summary(T_arr)
    global_summary.update({
        "count_ge_observed": count_ge,
        "p_value": p_value,
        "q95_method": "linear",
        "T_obs": T_obs,
        "alpha": alpha,
        "gate_p_gt_alpha": bool(p_value > alpha),
        "gate_T_obs_le_q95": bool(T_obs <= q95),
    })
    per_cell = {}
    for key in sorted(per_cell_values.keys()):
        vals = per_cell_values[key]
        s = _summary(vals)
        s["T_values"] = [float(x) for x in vals]
        per_cell[key] = s
    elapsed = float(time.time() - t0)
    total_draws = int(B * len(specs) * seeds * draws)
    doc = _top_common(proto_sha, design_sha, fchecks)
    doc.update({
        "elapsed_sec": elapsed,
        "all_finite": False,
        "method": {
            "B": B,
            "alpha": alpha,
            "draws": draws,
            "seeds": seeds,
            "steps": steps,
            "stats": list(p0m["stats"]),
            "z_grid_count": int(p0m["z_grid_count"]),
            "observed_z_count": int(p0m["observed_z_count"]),
            "seed_prefix": prefix,
            "seed_rule": (
                "np.random.default_rng(nrc_v1_common.seed_for(prefix, animal, "
                "arm, seed_index, global_draw))"),
            "draw_index_rule": "global_draw = boot_rep * draws + draw",
            "replicate_seed_note": (
                "Frozen design text lists seed_for(prefix, animal, arm, seed_index, "
                "draw) without a replicate index; a single global draw stream "
                "(boot_rep*draws + draw) is used so the B bootstrap replicates are "
                "independent and no threshold/scale is changed."),
            "workers": int(max_workers),
            "total_trajectories": total_draws,
            "total_draws_definition": (
                "B * 12 cells * 3 seed_index * 128 draws; each trajectory has "
                "steps=1024 observations for 12 neurons"),
            "strict_simulation_semantics": (
                "Lp=chol(Pinf), Lq=chol(Q), eps=rng.standard_normal((steps,k)), "
                "z0=Lp@eps0, zt=A z_{t-1}+Lq eps_t, eta=z C^T+b, softplus link "
                "(C.link_eval), lam=clip(DT*g,0,1e7); Poisson rng.poisson(lam); "
                "NB per-neuron rng.gamma(r, lam/r) then rng.poisson(clip(rate,0,1e7))"),
            "link_family": "E1=softplus/Poisson, E3_frozen=softplus/NB",
        },
        "old_cells_check": old_checks,
        "T_obs": T_obs,
        "T_obs_label": p0m["observed_T_max_label"],
        "T_values": [float(x) for x in T_values],
        "global": global_summary,
        "per_cell": per_cell,
        "gates": {
            "P2-MAXT": gate,
            "old_M_MC_all_false": bool(old_checks["all_old_M_MC_false"]),
            "old_M_GH_all_false": bool(old_checks["all_old_M_GH_false"]),
        },
        "interpretation": (
            "P2-MAXT=true only means the old observed max|z| is not rejected "
            "against this new parametric joint null; it does not overturn or "
            "re-open the old per-item M-MC FAIL."),
        "units": (
            "Same 6 mice, different endpoints/arms/dimensions in the old cells; "
            "not an independent cohort replication."),
    })
    doc["all_finite"] = bool(N.all_finite(
        {k: v for k, v in doc.items() if k != "all_finite"}))
    N.require_top_level(doc)
    N.write_json(SCORE_PATH, doc)
    print(f"[bootstrap] wrote {SCORE_PATH} p={p_value:.6f} q95={q95:.6f} "
          f"T_obs={T_obs:.6f} gate={gate} all_finite={doc['all_finite']} "
          f"elapsed={elapsed:.1f}s", flush=True)
    return 0


def validate() -> int:
    proto, fchecks = N.load_protocol()
    doc = N.load_json(SCORE_PATH)
    problems = []
    proto_sha = N.sha_file(N.PROTOCOL_PATH)
    design_sha = N.sha_file(N.DESIGN_DOC)
    try:
        N.require_top_level(doc)
    except Exception as exc:
        problems.append(f"top-level violation: {exc}")
    if doc.get("protocol_sha256") != proto_sha:
        problems.append("protocol_sha256 mismatch")
    if doc.get("design_sha256") != design_sha:
        problems.append("design_sha256 mismatch")
    fc = doc.get("frozen_checks", {})
    if not (fc.get("frozen_all_ok") and fc.get("old_all_ok")):
        problems.append("frozen_checks not all ok")
    if int(fc.get("frozen_count", -1)) != int(fchecks["frozen_count"]):
        problems.append("frozen_count mismatch")
    if int(fc.get("old_readonly_count", -1)) != int(fchecks["old_readonly_count"]):
        problems.append("old_readonly_count mismatch")
    if not N.all_finite({k: v for k, v in doc.items() if k != "all_finite"}):
        problems.append("non-finite value in score")
    if doc.get("all_finite") is not True:
        problems.append("all_finite flag false")

    p0m = proto["p0m_bootstrap"]
    B = int(p0m["B"])
    alpha = float(p0m["alpha"])
    T_obs = float(p0m["observed_T_max"])
    old_checks = _check_old_cells(proto)
    if not old_checks["ok"]:
        problems.extend([f"old_cells: {p}" for p in old_checks["problems"]])
    stored_T = doc.get("T_values", [])
    if len(stored_T) != B:
        problems.append(f"T_values length {len(stored_T)} != {B}")
    T_arr = np.asarray(stored_T, dtype=np.float64) if stored_T else np.zeros(0)
    if T_arr.size and not np.isfinite(T_arr).all():
        problems.append("non-finite T_values")
    if T_arr.size:
        count_ge = int(np.sum(T_arr >= T_obs))
        p_re = float((1.0 + count_ge) / (B + 1.0))
        q95_re = float(np.quantile(T_arr, 0.95, method="linear"))
        stored_g = doc.get("global", {})
        if abs(float(stored_g.get("p_value", -1.0)) - p_re) > 1e-12:
            problems.append("p_value mismatch")
        if abs(float(stored_g.get("q95", -1.0)) - q95_re) > 1e-12:
            problems.append("q95 mismatch")
        if int(stored_g.get("count_ge_observed", -1)) != count_ge:
            problems.append("count_ge_observed mismatch")
        gate_re = bool(p_re > alpha and T_obs <= q95_re)
        if bool(doc.get("gates", {}).get("P2-MAXT")) != gate_re:
            problems.append("P2-MAXT gate mismatch")
        if len(set(float(x) for x in T_arr.tolist())) < 2:
            problems.append("bootstrap replicates are not distinct")
        stored_gate = bool(doc.get("gates", {}).get("P2-MAXT"))
        if stored_gate != gate_re:
            problems.append("stored P2-MAXT inconsistent")
    else:
        p_re = float("nan")
        q95_re = float("nan")
        gate_re = False

    # Per-cell consistency and quantiles.
    per_cell = doc.get("per_cell", {})
    expected_keys = sorted(p0m["cells"].keys())
    if sorted(per_cell.keys()) != expected_keys:
        problems.append("per_cell keys mismatch")
    for key in expected_keys:
        rec = per_cell.get(key, {})
        vals = rec.get("T_values", [])
        if len(vals) != B:
            problems.append(f"per_cell {key}: T_values length {len(vals)} != {B}")
            continue
        a = np.asarray(vals, dtype=np.float64)
        if not np.isfinite(a).all():
            problems.append(f"per_cell {key}: non-finite")
        for field, fn in (
            ("max", lambda x: float(np.max(x))),
            ("mean", lambda x: float(np.mean(x))),
            ("std_ddof1", lambda x: float(np.std(x, ddof=1))),
            ("q90", lambda x: float(np.quantile(x, 0.90, method="linear"))),
            ("q95", lambda x: float(np.quantile(x, 0.95, method="linear"))),
            ("q99", lambda x: float(np.quantile(x, 0.99, method="linear"))),
        ):
            if abs(float(rec.get(field, -1.0)) - fn(a)) > 1e-12:
                problems.append(f"per_cell {key}: {field} mismatch")
    if stored_T and per_cell:
        for b in range(B):
            cell_max = max(float(per_cell[k]["T_values"][b]) for k in expected_keys)
            if abs(cell_max - float(T_arr[b])) > 1e-12:
                problems.append(f"replicate {b}: global max != max per-cell")
                break

    # Independent recomputation of one stored replicate using the exact rule.
    specs, _ = _build_specs(proto)
    cfg = {
        "draws": int(p0m["draws"]),
        "seeds": int(p0m["seeds"]),
        "steps": int(p0m["steps"]),
        "seed_prefix": str(p0m["seed_prefix"]),
    }
    _init_worker(specs, cfg)
    rec_rep = min(37, B - 1)
    rec_T, rec_cells = _compute_replicate(rec_rep)
    stored_rep_T = float(T_arr[rec_rep]) if T_arr.size > rec_rep else float("nan")
    rep_abs_diff = abs(rec_T - stored_rep_T)
    if rep_abs_diff > 1e-12:
        problems.append(f"recomputed replicate {rec_rep} T diff {rep_abs_diff}")
    cell_diffs = {}
    for key in expected_keys:
        sv = float(per_cell.get(key, {}).get("T_values", [float("nan")] * B)[rec_rep])
        d = abs(rec_cells[key] - sv)
        cell_diffs[key] = float(d)
        if d > 1e-12:
            problems.append(f"recomputed replicate {rec_rep} cell {key} diff {d}")

    val = _top_common(proto_sha, design_sha, fchecks)
    val.update({
        "schema": N.SCHEMA + ".p0m_bootstrap.validation",
        "score_path": SCORE_PATH,
        "score_sha256": N.sha_file(SCORE_PATH),
        "old_cells_ok": bool(old_checks["ok"]),
        "recomputed_global": {
            "p_value": p_re,
            "q95": q95_re,
            "P2-MAXT": bool(gate_re),
            "count_ge_observed": int(np.sum(T_arr >= T_obs)) if T_arr.size else None,
        },
        "recomputed_replicate": {
            "boot_rep": int(rec_rep),
            "stored_T": stored_rep_T,
            "recomputed_T": rec_T,
            "abs_diff": float(rep_abs_diff),
            "per_cell_abs_diff": cell_diffs,
            "per_cell_recomputed": rec_cells,
        },
        "problems": problems,
        "all_checks_pass": bool(len(problems) == 0),
    })
    val["all_finite"] = bool(N.all_finite(
        {k: v for k, v in val.items() if k != "all_finite"}))
    N.require_top_level(val)
    N.write_json(VALIDATION_PATH, val)
    print(f"[bootstrap] validation all_checks_pass={val['all_checks_pass']} "
          f"problems={len(problems)}", flush=True)
    return 0 if val["all_checks_pass"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "validate"])
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        return run(workers=args.workers)
    return validate()


if __name__ == "__main__":
    raise SystemExit(main())
