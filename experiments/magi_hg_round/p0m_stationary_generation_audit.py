"""P0-M: stationary analytic moments vs free-generation mismatch audit (new files only).

Read-only P0-H parameters; no dynamics enhancement.  Multi-draw/multi-seed
stationary simulation with per-draw standard errors and explanatory old-record
(16 draws x 280 steps) small-sample SE attribution.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math

import numpy as np

from experiments.magi_hg_round import p0klmnop_common as K
from experiments.magi_hg_round import p0defg_common as C

SCHEMA_CELL = "magi_hg.p0m.cell.v1"
SCHEMA_SCORE = "magi_hg.p0m.score.v1"
SCHEMA_VALIDATION = "magi_hg.p0m.validation.v1"
CELL_DIR = "results/magi_hg/p0m_stationary_generation_audit_cells"
SCORE_PATH = "results/magi_hg/p0m_stationary_generation_audit_score.json"
VALIDATION_PATH = "results/magi_hg/p0m_stationary_generation_audit_validation.json"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _base_doc(schema: str) -> dict:
    return {
        "schema": schema,
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "scope_note": (
            "Exploratory stationary generation audit; scored=false, promotion=none. "
            "Same 6 animals, different endpoint/dimension comparison, not independent replication. "
            "Dynamics unchanged; old P0-H verdict/thresholds preserved; "
            "real 6-mouse joint drift fit remains on HOLD."
        ),
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
    }


def _config_key(animal: str, arm: str) -> str:
    return f"{animal}_{arm}"


def _cell_path(key: str) -> str:
    return f"{CELL_DIR}/{key}_p0m_stationary_generation_audit_cell.json"


def _params_np(arm: dict) -> dict:
    p = {k: np.asarray(arm["params"][k], dtype=np.float64)
         for k in ("A", "Q", "mu0", "V0", "C", "b")}
    if arm["params"].get("r") is not None:
        p["r"] = np.asarray(arm["params"]["r"], dtype=np.float64)
    return p


def _rel_max(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))


def _pair_cov(params: dict, model: str, h: int, order: int = 32) -> np.ndarray:
    A = np.asarray(params["A"], dtype=np.float64)
    Cmat = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    link, family = C.model_link_family(model)
    Pinf = K.stationary_geometry(params)["Pinf"]
    v = np.maximum(np.einsum("ui,ij,uj->u", Cmat, Pinf, Cmat, optimize=True), 0.0)
    Ah = np.linalg.matrix_power(A, h)
    B = Cmat @ Pinf @ Ah.T @ Cmat.T
    denom = np.sqrt(np.maximum(np.outer(v, v), 1e-300))
    rho = np.clip(B / denom, -1.0, 1.0)
    z, w = K.stable_gh_nodes(order)
    Z1, Z2 = np.meshgrid(z, z, indexing="ij")
    W = np.outer(w, w).reshape(-1)
    Z1f = Z1.reshape(-1)
    Z2f = Z2.reshape(-1)
    n = Cmat.shape[0]
    r_vec = params.get("r")
    means = np.zeros(n, dtype=np.float64)
    g1_list = []
    for u in range(n):
        eta1 = b[u] + math.sqrt(max(v[u], 0.0)) * Z1f
        e1 = eta1 if link == "softplus" else np.clip(eta1, -C.ETA_CLIP, C.ETA_CLIP)
        g1, _, _, _ = C.link_eval(e1, link, K.LMAX)
        g1_list.append(g1)
        means[u] = float(np.sum(W * (K.DT * g1)))
    cov = np.zeros((n, n), dtype=np.float64)
    for u in range(n):
        sd_u = math.sqrt(max(v[u], 0.0))
        for vv in range(n):
            rr = float(rho[u, vv])
            sd_v = math.sqrt(max(v[vv], 0.0))
            eta2 = b[vv] + sd_v * (rr * Z1f + math.sqrt(max(1.0 - rr * rr, 0.0)) * Z2f)
            e2 = eta2 if link == "softplus" else np.clip(eta2, -C.ETA_CLIP, C.ETA_CLIP)
            g2, _, _, _ = C.link_eval(e2, link, K.LMAX)
            lam1 = K.DT * g1_list[u]
            lam2 = K.DT * g2
            c = float(np.sum(W * lam1 * lam2) - means[u] * means[vv])
            if h == 0 and u == vv:
                if family == "poisson":
                    ev = lam1
                else:
                    rv = float(r_vec[u])
                    ev = lam1 + (lam1 ** 2) / rv
                c += float(np.sum(W * ev))
            cov[u, vv] = c
    return cov


def _simulate_one(params: dict, model: str, steps: int, rng: np.random.Generator) -> np.ndarray:
    A = np.asarray(params["A"], dtype=np.float64)
    Q = K.sym_floor(params["Q"], 1e-12)
    Cmat = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    link, family = C.model_link_family(model)
    Pinf = K.sym_floor(K.stationary_geometry(params)["Pinf"], 1e-12)
    Lp = np.linalg.cholesky(Pinf)
    Lq = np.linalg.cholesky(Q)
    k = A.shape[0]
    eps = rng.standard_normal((steps, k))
    z = np.empty((steps, k), dtype=np.float64)
    z[0] = Lp @ eps[0]
    for t in range(1, steps):
        z[t] = A @ z[t - 1] + Lq @ eps[t]
    eta = z @ Cmat.T + b
    e = eta if link == "softplus" else np.clip(eta, -C.ETA_CLIP, C.ETA_CLIP)
    g, _, _, _ = C.link_eval(e, link, K.LMAX)
    lam = np.clip(K.DT * g, 0.0, 1e7)
    if family == "poisson":
        return rng.poisson(lam).astype(np.float64)
    r_vec = np.asarray(params["r"], dtype=np.float64)
    out = np.empty_like(lam, dtype=np.float64)
    for u in range(lam.shape[1]):
        rate = rng.gamma(shape=r_vec[u], scale=lam[:, u] / r_vec[u])
        out[:, u] = rng.poisson(np.clip(rate, 0.0, 1e7))
    return out


def _seed_rule(prefix: str, animal: str, arm: str, seed_index: int, draw: int) -> int:
    return K.seed_for(prefix, animal, arm, int(seed_index), int(draw))


def _old_seed_rule(prefix: str, animal: str, arm: str, seed_index: int, draw: int) -> int:
    return K.seed_for(prefix, animal, arm, "old_16x280", int(seed_index), int(draw))


def _build_cell(proto: dict, animal: str, arm_name: str, p0h: dict | None = None) -> dict:
    p0m = proto["p0m"]
    arms = list(p0m["arms"])
    draws = int(p0m["draws"])
    steps = int(p0m["steps"])
    seeds = int(p0m["seeds"])
    prefix = str(p0m["seed_prefix"])
    orders = [int(x) for x in p0m["gh_order_grid"]]
    gh_tol = float(p0m["gh_rel_tol"])
    z_tol = float(p0m["z_tol"])
    rho_max = float(p0m["spectral_radius_max"])
    half_tol = float(p0m["half_window_z_tol"])
    old_draws = int(p0m["old_draws"])
    old_steps = int(p0m["old_steps"])
    lags = [1, 2, 4, 8]

    proto_info = K.sha_check_protocol(proto)
    p0h_path = K.old_p0h_cell_path(animal)
    if not (K.ROOT / p0h_path).is_file():
        raise RuntimeError(f"missing P0-H cell {p0h_path}")
    if p0h is None:
        p0h = K.load_json(p0h_path)
    if arm_name not in p0h.get("arms", {}):
        raise RuntimeError(f"missing arm {arm_name} in {p0h_path}")
    arm = p0h["arms"][arm_name]
    model = str(arm["model"])
    params = _params_np(arm)
    counts = K.load_animal_counts(animal)
    dc = p0h.get("data_checks", {})
    data_checks = {
        "p0h_cell_path": p0h_path,
        "p0h_cell_sha256": K.sha_file(p0h_path),
        "p0h_scored": p0h.get("scored"),
        "p0h_promotion": p0h.get("promotion"),
        "p0h_all_finite": K.all_finite(p0h),
        "yprobes_sha256": K.array_sha_float64(counts["Yprobes"]),
        "yprobes_sha_match_p0h": bool(
            K.array_sha_float64(counts["Yprobes"]) == dc.get("Yprobes_sha256")),
        "yfit_sha256": K.array_sha_float64(counts["Yfit"]),
        "yfit_sha_match_p0h": bool(
            K.array_sha_float64(counts["Yfit"]) == dc.get("Yfit_sha256")),
        "arm_present": True,
        "model": model,
        "old_archive_sha_check_ok": bool(proto_info["ok"]),
    }

    # Analytic stationary moments and GH order audit
    stat_by_order = {o: K.stationary_moments_stable(params, model, order=o)
                     for o in orders}
    gh_steps = {}
    for i in range(len(orders) - 1):
        o0, o1 = orders[i], orders[i + 1]
        gh_steps[f"{o0}_{o1}"] = {
            "mean_rel_max": _rel_max(stat_by_order[o0]["mean"], stat_by_order[o1]["mean"]),
            "var_rel_max": _rel_max(stat_by_order[o0]["var"], stat_by_order[o1]["var"]),
        }
    ref_order = max(orders)
    stat_ref = stat_by_order[ref_order]
    prev_order = orders[-2] if len(orders) >= 2 else ref_order
    gh_last = gh_steps.get(f"{prev_order}_{ref_order}", {"mean_rel_max": 0.0, "var_rel_max": 0.0})
    gh_ok = bool(gh_last["mean_rel_max"] <= gh_tol and gh_last["var_rel_max"] <= gh_tol)
    analytic_mean = np.asarray(stat_ref["mean"], dtype=np.float64)
    analytic_var = np.asarray(stat_ref["var"], dtype=np.float64)

    # spectral diagnostics
    A = np.asarray(params["A"], dtype=np.float64)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    timescale = float(-1.0 / math.log(rho)) if 0.0 < rho < 1.0 else None
    Pinf = K.stationary_geometry(params)["Pinf"]
    latent_rho = Pinf @ A.T
    corr_latent = float(np.linalg.norm(latent_rho) / max(float(np.linalg.norm(Pinf)), 1e-12))

    # Analytic lag covariances
    ana_lag = {h: _pair_cov(params, model, h, order=32) for h in lags}
    ana_h0 = _pair_cov(params, model, 0, order=32)
    ana_autocorr = {h: np.diag(ana_lag[h]) / np.maximum(np.diag(ana_h0), 1e-12)
                    for h in lags}

    per_seed = []
    pooled_means = []
    pooled_vars = []
    mc_ok = True
    half_ok = True
    finite_ok = True
    for si in range(seeds):
        d_means = np.empty((draws, len(K.PROBES)), dtype=np.float64)
        d_vars = np.empty((draws, len(K.PROBES)), dtype=np.float64)
        d_half = np.empty((draws, len(K.PROBES)), dtype=np.float64)
        cov_sum = {h: np.zeros((len(K.PROBES), len(K.PROBES)), dtype=np.float64)
                   for h in lags}
        for d in range(draws):
            seed = _seed_rule(prefix, animal, arm_name, si, d)
            rng = np.random.default_rng(seed)
            Y = _simulate_one(params, model, steps, rng)
            mu_d = np.mean(Y, axis=0)
            var_d = np.var(Y, axis=0, ddof=0)
            d_means[d] = mu_d
            d_vars[d] = var_d
            half = steps // 2
            d_half[d] = np.mean(Y[:half], axis=0) - np.mean(Y[half:], axis=0)
            Yc = Y - mu_d[None, :]
            for h in lags:
                cov_sum[h] += (Yc[:-h].T @ Yc[h:]) / float(steps - h)
        gen_mean = np.mean(d_means, axis=0)
        gen_mean_se = np.std(d_means, axis=0, ddof=1) / math.sqrt(draws)
        gen_var = np.mean(d_vars, axis=0)
        gen_var_se = np.std(d_vars, axis=0, ddof=1) / math.sqrt(draws)
        z_mean = (gen_mean - analytic_mean) / np.maximum(gen_mean_se, 1e-15)
        z_var = (gen_var - analytic_var) / np.maximum(gen_var_se, 1e-15)
        half_mean = np.mean(d_half, axis=0)
        half_se = np.std(d_half, axis=0, ddof=1) / math.sqrt(draws)
        z_half = half_mean / np.maximum(half_se, 1e-15)
        lag_records = {}
        for h in lags:
            emp_cov = cov_sum[h] / float(draws)
            ana_cov = ana_lag[h]
            emp_ac = np.diag(emp_cov) / np.maximum(np.diag(ana_h0), 1e-12)
            ac = ana_autocorr[h]
            lag_records[str(h)] = {
                "cov_fro_rel": float(np.linalg.norm(emp_cov - ana_cov)
                                     / max(float(np.linalg.norm(ana_cov)), 1e-12)),
                "cov_max_abs": float(np.max(np.abs(emp_cov - ana_cov))),
                "autocorr_gen": [float(x) for x in emp_ac],
                "autocorr_analytic": [float(x) for x in ac],
                "autocorr_max_abs_diff": float(np.max(np.abs(emp_ac - ac))),
            }
        seed_doc = {
            "seed_index": si,
            "seed_rule": "seed_for(prefix, animal, arm, seed_index, draw_index)",
            "draws": draws,
            "steps": steps,
            "gen_mean": [float(x) for x in gen_mean],
            "gen_mean_se": [float(x) for x in gen_mean_se],
            "analytic_mean": [float(x) for x in analytic_mean],
            "mean_rel_err": [float(x) for x in np.abs(gen_mean - analytic_mean)
                             / np.maximum(np.abs(analytic_mean), 1e-12)],
            "mean_rel_err_max": _rel_max(gen_mean, analytic_mean),
            "z_mean": [float(x) for x in z_mean],
            "max_abs_z_mean": float(np.max(np.abs(z_mean))),
            "gen_var": [float(x) for x in gen_var],
            "gen_var_se": [float(x) for x in gen_var_se],
            "analytic_var": [float(x) for x in analytic_var],
            "var_rel_err": [float(x) for x in np.abs(gen_var - analytic_var)
                            / np.maximum(np.abs(analytic_var), 1e-12)],
            "var_rel_err_max": _rel_max(gen_var, analytic_var),
            "z_var": [float(x) for x in z_var],
            "max_abs_z_var": float(np.max(np.abs(z_var))),
            "half_window_mean_diff": [float(x) for x in half_mean],
            "half_window_se": [float(x) for x in half_se],
            "half_window_z": [float(x) for x in z_half],
            "max_abs_half_window_z": float(np.max(np.abs(z_half))),
            "lags": K.json_safe(lag_records),
            "mc_seed_ok": bool(
                float(np.max(np.abs(z_mean))) <= z_tol
                and float(np.max(np.abs(z_var))) <= z_tol),
            "half_window_ok": bool(float(np.max(np.abs(z_half))) <= half_tol),
        }
        per_seed.append(seed_doc)
        pooled_means.append(d_means)
        pooled_vars.append(d_vars)
        if not seed_doc["mc_seed_ok"]:
            mc_ok = False
        if not seed_doc["half_window_ok"]:
            half_ok = False
        if not K.all_finite(seed_doc):
            finite_ok = False

    # pooled across seeds (all draws)
    all_means = np.concatenate(pooled_means, axis=0)
    all_vars = np.concatenate(pooled_vars, axis=0)
    pooled_mean = np.mean(all_means, axis=0)
    pooled_mean_se = np.std(all_means, axis=0, ddof=1) / math.sqrt(all_means.shape[0])
    pooled_var = np.mean(all_vars, axis=0)
    pooled_var_se = np.std(all_vars, axis=0, ddof=1) / math.sqrt(all_vars.shape[0])
    pooled_z_mean = (pooled_mean - analytic_mean) / np.maximum(pooled_mean_se, 1e-15)
    pooled_z_var = (pooled_var - analytic_var) / np.maximum(pooled_var_se, 1e-15)

    # old P0-H 16x280 record and small-sample SE
    fg = arm.get("free_generation", {})
    old_metrics = fg.get("metrics", {})
    old_mean_rec = np.asarray(old_metrics.get("gen_mean_by_probe", []), dtype=np.float64)
    old_fano_rec = np.asarray(old_metrics.get("gen_fano_by_probe", []), dtype=np.float64)
    old_var_rec = old_mean_rec * old_fano_rec
    old_small_seeds = []
    if old_mean_rec.size == len(K.PROBES):
        for si in range(seeds):
            om = np.empty((old_draws, len(K.PROBES)), dtype=np.float64)
            ov = np.empty((old_draws, len(K.PROBES)), dtype=np.float64)
            for d in range(old_draws):
                rng = np.random.default_rng(
                    _old_seed_rule(prefix, animal, arm_name, si, d))
                Y = _simulate_one(params, model, old_steps, rng)
                om[d] = np.mean(Y, axis=0)
                ov[d] = np.var(Y, axis=0, ddof=0)
            se_m = np.std(om, axis=0, ddof=1) / math.sqrt(old_draws)
            se_v = np.std(ov, axis=0, ddof=1) / math.sqrt(old_draws)
            old_small_seeds.append({
                "seed_index": si,
                "small_gen_mean": [float(x) for x in np.mean(om, axis=0)],
                "small_gen_var": [float(x) for x in np.mean(ov, axis=0)],
                "small_mean_se": [float(x) for x in se_m],
                "small_var_se": [float(x) for x in se_v],
                "z_old_mean": [float(x) for x in (
                    (old_mean_rec - analytic_mean) / np.maximum(se_m, 1e-15))],
                "z_old_var": [float(x) for x in (
                    (old_var_rec - analytic_var) / np.maximum(se_v, 1e-15))],
            })
        se_m_avg = np.mean([np.asarray(x["small_mean_se"]) for x in old_small_seeds], axis=0)
        se_v_avg = np.mean([np.asarray(x["small_var_se"]) for x in old_small_seeds], axis=0)
        z_old_mean = (old_mean_rec - analytic_mean) / np.maximum(se_m_avg, 1e-15)
        z_old_var = (old_var_rec - analytic_var) / np.maximum(se_v_avg, 1e-15)
        old_record = {
            "old_draws": old_draws,
            "old_steps": old_steps,
            "old_method": fg.get("method", {}),
            "old_recorded_gen_mean": [float(x) for x in old_mean_rec],
            "old_recorded_gen_fano": [float(x) for x in old_fano_rec],
            "old_reconstructed_gen_var": [float(x) for x in old_var_rec],
            "old_reconstruct_note": "gen_var = gen_fano_by_probe * gen_mean_by_probe",
            "old_small_sample_runs": old_small_seeds,
            "small_sample_mean_se_avg": [float(x) for x in se_m_avg],
            "small_sample_var_se_avg": [float(x) for x in se_v_avg],
            "z_old_mean": [float(x) for x in z_old_mean],
            "z_old_var": [float(x) for x in z_old_var],
            "max_abs_z_old_mean": float(np.max(np.abs(z_old_mean))),
            "max_abs_z_old_var": float(np.max(np.abs(z_old_var))),
            "old_within_3": bool(
                float(np.max(np.abs(z_old_mean))) <= z_tol
                and float(np.max(np.abs(z_old_var))) <= z_tol),
            "z_old_mean_vs_old_mean_rel": [float(x) for x in (
                old_mean_rec - np.mean([np.asarray(y["small_gen_mean"])
                                        for y in old_small_seeds], axis=0))]
            if old_small_seeds else [],
            "fields_complete": True,
        }
    else:
        old_record = {"fields_complete": False, "old_within_3": False}
        z_old_mean = np.full(len(K.PROBES), np.nan)
        z_old_var = np.full(len(K.PROBES), np.nan)
        finite_ok = False

    # gates
    data_ok = bool(
        proto_info["ok"]
        and data_checks["yprobes_sha_match_p0h"]
        and data_checks["yfit_sha_match_p0h"]
        and p0h.get("scored") is False
        and p0h.get("promotion") == "none"
        and p0h.get("all_finite") is True
        and p0h.get("checks", {}).get("protocol_ok", False) is True
        and data_checks["old_archive_sha_check_ok"])
    m_old_ok = bool(old_record.get("fields_complete") is True and K.all_finite(old_record))
    slow_ok = bool(rho < rho_max and half_ok)
    gates = {
        "M-PROTO": bool(proto_info["ok"]),
        "M-DATA": data_ok,
        "M-GH": bool(gh_ok),
        "M-MC": bool(mc_ok),
        "M-SLOW": slow_ok,
        "M-OLD": m_old_ok,
        "M-FINITE": bool(finite_ok),
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"
    mc_explained = bool(
        gates["M-MC"] and gates["M-SLOW"] and gates["M-OLD"] and gates["M-FINITE"])
    doc = _base_doc(SCHEMA_CELL)
    doc.update({
        "animal": animal,
        "arm": arm_name,
        "key": _config_key(animal, arm_name),
        "model": model,
        "protocol_path": str(K.PROTOCOL_PATH),
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_sha256": proto_info["design_sha256"],
        "protocol_checks": proto_info,
        "data_checks": K.json_safe(data_checks),
        "analytic": {
            "gh_orders": orders,
            "gh_steps": K.json_safe(gh_steps),
            "gh_last_step": gh_last,
            "gh_ref_order": ref_order,
            "ref_mean": [float(x) for x in analytic_mean],
            "ref_var": [float(x) for x in analytic_var],
            "ref_emit_var": [float(x) for x in stat_ref["emit_var"]],
            "ref_lam_var": [float(x) for x in stat_ref["lam_var"]],
            "gh_ok": bool(gh_ok),
        },
        "spectral": {
            "rho_A": rho,
            "timescale_steps": timescale,
            "latent_corr_norm_over_Pinf_norm": corr_latent,
            "rho_below_cap": bool(rho < rho_max),
        },
        "seeds": per_seed,
        "pooled": {
            "draws_total": int(all_means.shape[0]),
            "gen_mean": [float(x) for x in pooled_mean],
            "gen_mean_se": [float(x) for x in pooled_mean_se],
            "z_mean": [float(x) for x in pooled_z_mean],
            "max_abs_z_mean": float(np.max(np.abs(pooled_z_mean))),
            "gen_var": [float(x) for x in pooled_var],
            "gen_var_se": [float(x) for x in pooled_var_se],
            "z_var": [float(x) for x in pooled_z_var],
            "max_abs_z_var": float(np.max(np.abs(pooled_z_var))),
        },
        "old_record": K.json_safe(old_record),
        "gates": gates,
        "mc_explained": mc_explained,
        "verdict": verdict,
        "all_finite": bool(finite_ok and K.all_finite(per_seed)
                           and K.all_finite(old_record) and K.all_finite(gates)
                           and all(math.isfinite(float(x)) for x in analytic_mean)
                           and all(math.isfinite(float(x)) for x in analytic_var)),
    })
    doc["verdict"] = "PASS" if all(doc["gates"].values()) else "FAIL"
    return doc



def _validate_cell_doc(doc: dict, proto: dict) -> dict:
    p0m = proto["p0m"]
    arms = list(p0m["arms"])
    z_tol = float(p0m["z_tol"])
    half_tol = float(p0m["half_window_z_tol"])
    reasons = {}
    checks = {}
    checks["schema_ok"] = doc.get("schema") == SCHEMA_CELL
    checks["scored_false"] = doc.get("scored") is False
    checks["promotion_none"] = doc.get("promotion") == "none"
    checks["hold_fields"] = bool(
        doc.get("real_panel_joint_fit_authorized") is False
        and doc.get("real_panel_joint_fit_executed") is False)
    checks["all_finite"] = bool(K.all_finite(doc))
    checks["arms_expected"] = bool(doc.get("arm") in arms)
    checks["counts"] = bool(
        len(doc.get("seeds", [])) == int(p0m["seeds"])
        and all(s.get("draws") == int(p0m["draws"]) and s.get("steps") == int(p0m["steps"])
                for s in doc.get("seeds", [])))
    dm = doc.get("data_checks", {})
    animal = doc.get("animal", "")
    p0h_path = K.old_p0h_cell_path(animal)
    data_ok = bool(
        dm.get("yprobes_sha_match_p0h") is True
        and dm.get("yfit_sha_match_p0h") is True
        and dm.get("p0h_scored") is False
        and dm.get("p0h_promotion") == "none"
        and dm.get("p0h_all_finite") is True
        and dm.get("old_archive_sha_check_ok") is True
        and (K.ROOT / p0h_path).is_file()
        and K.sha_file(p0h_path) == dm.get("p0h_cell_sha256"))
    gh_ok = bool(doc.get("analytic", {}).get("gh_ok") is True)
    mc_ok = bool(
        len(doc.get("seeds", [])) == int(p0m["seeds"])
        and all(float(s.get("max_abs_z_mean", float("inf"))) <= z_tol
                and float(s.get("max_abs_z_var", float("inf"))) <= z_tol
                for s in doc.get("seeds", [])))
    slow_ok = bool(
        float(doc.get("spectral", {}).get("rho_A", float("inf"))) < float(p0m["spectral_radius_max"])
        and len(doc.get("seeds", [])) == int(p0m["seeds"])
        and all(float(s.get("max_abs_half_window_z", float("inf"))) <= half_tol
                for s in doc.get("seeds", [])))
    old_rec = doc.get("old_record", {})
    m_old_ok = bool(old_rec.get("fields_complete") is True and K.all_finite(old_rec))
    gates = {
        "M-PROTO": doc.get("protocol_checks", {}).get("ok") is True,
        "M-DATA": data_ok,
        "M-GH": gh_ok,
        "M-MC": mc_ok,
        "M-SLOW": slow_ok,
        "M-OLD": m_old_ok,
        "M-FINITE": bool(K.all_finite(doc)),
    }
    checks["gates_match"] = bool(doc.get("gates") == gates)
    checks["verdict_match"] = bool(doc.get("verdict") == ("PASS" if all(gates.values()) else "FAIL"))
    checks["all_checks_pass"] = bool(all(checks.values()))
    return {"checks": checks, "all_checks_pass": bool(all(checks.values())),
            "recomputed_gates": gates,
            "recomputed_verdict": "PASS" if all(gates.values()) else "FAIL"}


def _all_keys(proto: dict) -> list[str]:
    arms = list(proto["p0m"]["arms"])
    return [_config_key(a, arm) for a in K.ANIMALS for arm in arms]


def cmd_check(proto: dict) -> None:
    info = K.sha_check_protocol(proto)
    print(json.dumps({"protocol_ok": info["ok"], "protocol_sha256": info["protocol_sha256"],
                      "design_sha256": info["design_sha256"],
                      "failed_checks": [k for k, v in info["checks"].items() if not v]}, indent=2))


def cmd_cell(proto: dict, key: str) -> None:
    if "_" not in key:
        raise SystemExit("key must be ANIMAL_ARM")
    # parse from right using known arms
    arms = list(proto["p0m"]["arms"])
    found = None
    for arm in arms:
        suffix = "_" + arm
        if key.endswith(suffix):
            found = (key[:-len(suffix)], arm)
            break
    if found is None:
        raise SystemExit(f"invalid key {key}")
    animal, arm = found
    doc = _build_cell(proto, animal, arm)
    K.write_json(K.ROOT / _cell_path(key), doc)
    val = _validate_cell_doc(doc, proto)
    print(json.dumps({"key": key, "path": _cell_path(key), "verdict": doc["verdict"],
                      "gates": doc["gates"], "all_finite": doc["all_finite"],
                      "validation": val["all_checks_pass"]}, indent=2))


def cmd_cells(proto: dict) -> None:
    for key in _all_keys(proto):
        cmd_cell(proto, key)


def cmd_aggregate(proto: dict) -> None:
    proto_info = K.sha_check_protocol(proto)
    keys = _all_keys(proto)
    cells = {}
    for key in keys:
        path = _cell_path(key)
        if not (K.ROOT / path).is_file():
            raise RuntimeError(f"missing cell {path}")
        cell = K.load_json(path)
        cells[key] = {
            "path": path,
            "sha256": K.sha_file(path),
            "verdict": cell.get("verdict"),
            "gates": cell.get("gates"),
            "all_finite": cell.get("all_finite"),
            "mc_explained": cell.get("mc_explained"),
        }
    gate_keys = ["M-PROTO", "M-DATA", "M-GH", "M-MC", "M-SLOW", "M-OLD", "M-FINITE"]
    score_gates = {g: bool(len(cells) == len(keys)
                           and all(c["gates"].get(g) is True for c in cells.values()))
                   for g in gate_keys}
    score_gates["M-PROTO"] = bool(proto_info["ok"] and score_gates["M-PROTO"])
    verdict = "PASS" if all(score_gates.values()) else "FAIL"
    doc = _base_doc(SCHEMA_SCORE)
    doc.update({
        "protocol_path": str(K.PROTOCOL_PATH),
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_sha256": proto_info["design_sha256"],
        "protocol_checks": proto_info,
        "cells": cells,
        "gates": score_gates,
        "verdict": verdict,
        "mc_explained_all": bool(all(c["mc_explained"] is True for c in cells.values())),
        "all_finite": bool(all(c["all_finite"] is True for c in cells.values())
                           and K.all_finite(score_gates)),
        "old_p0h_verdict_preserved": "FAIL",
        "old_p0h_thresholds_preserved": True,
        "caveat": (
            "Diagnostic audit only; no dynamics change. Old P0-H verdicts and thresholds "
            "remain unchanged. scored=false, promotion=none; real joint drift fit HOLD."
        ),
    })
    K.write_json(K.ROOT / SCORE_PATH, doc)
    print(json.dumps({"path": SCORE_PATH, "verdict": verdict, "gates": score_gates,
                      "all_finite": doc["all_finite"]}, indent=2))


def cmd_validate(proto: dict) -> None:
    proto_info = K.sha_check_protocol(proto)
    keys = _all_keys(proto)
    fails = []
    cell_results = {}
    for key in keys:
        path = _cell_path(key)
        if not (K.ROOT / path).is_file():
            fails.append(f"missing cell {path}")
            continue
        cell = K.load_json(path)
        val = _validate_cell_doc(cell, proto)
        cell_results[key] = {"all_checks_pass": val["all_checks_pass"],
                             "checks": val["checks"]}
        if not val["all_checks_pass"]:
            fails.append(f"cell {key} failed validation")
    score = K.load_json(K.ROOT / SCORE_PATH)
    score_checks = {
        "schema_ok": score.get("schema") == SCHEMA_SCORE,
        "scored_false": score.get("scored") is False,
        "promotion_none": score.get("promotion") == "none",
        "all_finite": bool(K.all_finite(score)),
        "protocol_ok": bool(proto_info["ok"] and score.get("protocol_checks", {}).get("ok") is True),
        "hold_fields": bool(score.get("real_panel_joint_fit_authorized") is False
                            and score.get("real_panel_joint_fit_executed") is False),
    }
    recomputed = {}
    for key in keys:
        if (K.ROOT / _cell_path(key)).is_file():
            recomputed[key] = _validate_cell_doc(K.load_json(_cell_path(key)), proto)["recomputed_gates"]
    gate_keys = ["M-PROTO", "M-DATA", "M-GH", "M-MC", "M-SLOW", "M-OLD", "M-FINITE"]
    score_gates = {g: bool(len(recomputed) == len(keys)
                           and all(recomputed[k].get(g) is True for k in recomputed))
                   for g in gate_keys}
    score_gates["M-PROTO"] = bool(proto_info["ok"] and score_gates["M-PROTO"])
    score_verdict = "PASS" if all(score_gates.values()) else "FAIL"
    score_checks["gates_match"] = bool(score.get("gates") == score_gates)
    score_checks["verdict_match"] = bool(score.get("verdict") == score_verdict)
    score_checks["cell_sha_match"] = bool(all(
        score.get("cells", {}).get(k, {}).get("sha256") == K.sha_file(_cell_path(k))
        for k in keys if (K.ROOT / _cell_path(k)).is_file()))
    score_checks["cells_complete"] = bool(len(recomputed) == len(keys))
    all_ok = bool(proto_info["ok"] and not fails and all(c["all_checks_pass"] for c in cell_results.values())
                  and len(cell_results) == len(keys) and all(score_checks.values()))
    doc = _base_doc(SCHEMA_VALIDATION)
    doc.update({
        "protocol_path": str(K.PROTOCOL_PATH),
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_sha256": proto_info["design_sha256"],
        "protocol_checks": proto_info,
        "cell_results": cell_results,
        "score_checks": score_checks,
        "recomputed_score_gates": score_gates,
        "recomputed_score_verdict": score_verdict,
        "fails": fails,
        "all_checks_pass": all_ok,
        "all_finite": True,
    })
    K.write_json(K.ROOT / VALIDATION_PATH, doc)
    print(json.dumps({"path": VALIDATION_PATH, "all_checks_pass": all_ok,
                      "fails": fails, "score_checks": score_checks}, indent=2))
    if not all_ok:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "cell", "cells", "aggregate", "validate"])
    ap.add_argument("--key", default=None)
    args = ap.parse_args()
    proto = K.require_protocol()
    if args.cmd == "check":
        cmd_check(proto)
    elif args.cmd == "cell":
        if not args.key:
            raise SystemExit("--key required")
        cmd_cell(proto, args.key)
    elif args.cmd == "cells":
        cmd_cells(proto)
    elif args.cmd == "aggregate":
        cmd_aggregate(proto)
    else:
        cmd_validate(proto)


if __name__ == "__main__":
    main()
