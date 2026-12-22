"""MAGI Numerical Reference Core v1 -- Phase 2 gates (read/aggregate + fixed sims).

Reads Phase 1 and Laplace reference results, independently recomputes gate
summaries, runs the three fixed Phase 2 simulation diagnostics mandated by the
frozen protocol (residual moments, reliability, held-out probability score),
and records diagnostic Laplace-vs-grid comparisons.  It never executes Phase 3
or any real-panel joint fit, and never modifies old artifacts.
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import torch
from scipy.special import gammaln, logsumexp, ndtr, ndtri

from experiments.magi_hg_round import nrc_v1_common as N
from experiments.magi_hg_round import nrc_v1_phase1 as P

torch.set_num_threads(1)

SCORE_PATH = "results/magi_hg/nrc_v1_gates_score.json"
VALIDATION_PATH = "results/magi_hg/nrc_v1_gates_validation.json"
PHASE1_SCORE = "results/magi_hg/nrc_v1_phase1_score.json"
PHASE1_VALIDATION = "results/magi_hg/nrc_v1_phase1_validation.json"
LAPLACE_SCORE = "results/magi_hg/nrc_v1_laplace_ref_score.json"
LAPLACE_VALIDATION = "results/magi_hg/nrc_v1_laplace_ref_validation.json"
BOOT_SCORE = "results/magi_hg/nrc_v1_p0m_bootstrap_score.json"
BOOT_VALIDATION = "results/magi_hg/nrc_v1_p0m_bootstrap_validation.json"
SEED_PREFIX = "nrc_v1_phase2_v1"
TWO_PI = 2.0 * math.pi
DT = N.DT


def _top_common(proto_sha: str, design_sha: str, fchecks: dict) -> dict:
    return {
        "schema": N.SCHEMA + ".gates",
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "protocol_sha256": proto_sha,
        "design_sha256": design_sha,
        "frozen_checks": {
            "frozen_count": fchecks["frozen_count"],
            "old_readonly_count": fchecks["old_readonly_count"],
            "frozen_all_ok": bool(fchecks["frozen_all_ok"]),
            "old_all_ok": bool(fchecks["old_all_ok"]),
        },
    }


def _case_params(proto: dict, name: str):
    case = proto["small_cases"][name]
    model = str(case["model"])
    k = int(case["k"])
    n = int(case["n"])
    theta = np.asarray(case["theta_eval"], dtype=np.float64)
    params = N.unpack_params(theta, k, n, model)
    return case, params, theta


# ---------------------------------------------------------------------------
# P2-EMIT-REF and P2-QUAD-REF: independently recompute from Phase 1 records
# ---------------------------------------------------------------------------
def _gate_emit_ref(proto: dict, phase1: dict) -> tuple[bool, dict]:
    em = phase1.get("emission", {})
    tol_abs = float(proto["phase1"]["emit_tolerances"]["abs"])
    tol_rel = float(proto["phase1"]["emit_tolerances"]["scale_rel"])
    expected_counts = {
        "poisson": len(proto["phase1"]["emit_points"]["poisson_k"])
        * len(proto["phase1"]["emit_points"]["poisson_lam"]),
        "nb": len(proto["phase1"]["emit_points"]["nb_k"])
        * len(proto["phase1"]["emit_points"]["nb_r"])
        * len(proto["phase1"]["emit_points"]["nb_lam"]),
    }
    details = {}
    all_ok = True
    for family in ("poisson", "nb"):
        points = em.get(family, [])
        max_abs = {lbl + "_" + kind: 0.0 for lbl in ("old", "new")
                   for kind in ("pmf", "tail")}
        max_rel = dict(max_abs)
        n_points = len(points)
        count_ok = n_points == expected_counts[family]
        cross_ok = True
        finite_ok = True
        stored_consistency_max = 0.0
        for pt in points:
            for lbl in ("old", "new"):
                for kind in ("pmf", "tail"):
                    ref_v = float(pt[f"ref_{kind}"])
                    val = float(pt[f"{lbl}_{kind}"])
                    abs_err = abs(val - ref_v)
                    rel_err = abs_err / max(abs(ref_v), 1e-12)
                    key = f"{lbl}_{kind}"
                    max_abs[key] = max(max_abs[key], abs_err)
                    max_rel[key] = max(max_rel[key], rel_err)
                    stored_consistency_max = max(
                        stored_consistency_max,
                        abs(float(pt[f"{lbl}_{kind}_abs_err"]) - abs_err),
                        abs(float(pt[f"{lbl}_{kind}_scale_rel"]) - rel_err),
                    )
                    if not (math.isfinite(val) and math.isfinite(ref_v)):
                        finite_ok = False
            if not bool(pt.get("cross_ok")):
                cross_ok = False
        family_ok = bool(
            count_ok and finite_ok and cross_ok
            and max(max_abs.values()) <= tol_abs
            and max(max_rel.values()) <= tol_rel
            and stored_consistency_max <= 1e-15
        )
        all_ok = all_ok and family_ok
        details[family] = {
            "n_points": n_points,
            "expected_n_points": expected_counts[family],
            "max_abs_err": max_abs,
            "max_scale_rel": max_rel,
            "stored_consistency_max": float(stored_consistency_max),
            "cross_ok": bool(cross_ok),
            "finite_ok": bool(finite_ok),
            "ok": bool(family_ok),
        }
    details.update({
        "tolerances": {"abs": tol_abs, "scale_rel": tol_rel},
        "phase1_emission_gate_ok": bool(em.get("gate_ok")),
        "ok": bool(all_ok and max(
            max(v["max_abs_err"].values()) for v in
            (details["poisson"], details["nb"])) <= tol_abs
            and max(max(v["max_scale_rel"].values()) for v in
                    (details["poisson"], details["nb"])) <= tol_rel),
    })
    return bool(details["ok"]), details


def _gate_quad_ref(proto: dict, phase1: dict) -> tuple[bool, dict]:
    pred = phase1.get("predictive_mixture", {})
    moms = phase1.get("stationary_moments", {})
    p_tol = proto["phase1"]["predictive_tolerances"]
    p_abs = float(p_tol["abs"])
    p_rel = float(p_tol["scale_rel"])
    pred_ok = True
    pred_cases = {}
    for cname in ("E1_d1_T6_n2", "E3_d1_T6_n2"):
        c = pred.get("cases", {}).get(cname, {})
        recs = c.get("records", [])
        max_abs = {"old": 0.0, "new": 0.0}
        max_rel = {"old": 0.0, "new": 0.0}
        finite_ok = True
        consistency = 0.0
        for rec in recs:
            ref = float(rec["ref_prob"])
            for lbl in ("old", "new"):
                val = float(rec[f"{lbl}_o512"])
                ae = abs(val - ref)
                re = ae / max(abs(ref), 1e-12)
                max_abs[lbl] = max(max_abs[lbl], ae)
                max_rel[lbl] = max(max_rel[lbl], re)
                consistency = max(
                    consistency,
                    abs(float(rec[f"{lbl}_o512_abs_err"]) - ae),
                    abs(float(rec[f"{lbl}_o512_scale_rel"]) - re),
                )
                if not (math.isfinite(val) and math.isfinite(ref)):
                    finite_ok = False
        ok = bool(
            len(recs) == len(proto["phase1"]["predictive_probe_y"]) * 2
            and finite_ok and max(max_abs.values()) <= p_abs
            and max(max_rel.values()) <= p_rel and consistency <= 1e-15
        )
        pred_ok = pred_ok and ok
        pred_cases[cname] = {
            "n_records": len(recs),
            "max_abs_err": max_abs,
            "max_scale_rel": max_rel,
            "consistency_max": float(consistency),
            "finite_ok": bool(finite_ok),
            "stored_gate_ok": bool(c.get("gate_ok")),
            "ok": bool(ok),
        }
    pred_ok = pred_ok and bool(pred.get("gate_ok"))

    d1_tol = proto["phase1"]["moments_tolerances_d1"]
    d2_tol = proto["phase1"]["moments_tolerances_d2"]
    mom_cases = {}
    mom_ok = True
    tol_map = {"d1": (float(d1_tol["abs"]), float(d1_tol["scale_rel"]), "new_o256"),
               "d2": (float(d2_tol["abs"]), float(d2_tol["scale_rel"]), "new_o256")}
    for dim in ("d1", "d2"):
        ta, tr, new_lbl = tol_map[dim]
        cases = moms.get(dim, {}).get("cases", {})
        expected_case_names = (
            ["E1_d1_T6_n2", "E3_d1_T6_n2"] if dim == "d1"
            else ["P_ref_d2_T2_n2_E1", "P_ref_d2_T2_n2_E3"]
        )
        for cname in expected_case_names:
            c = cases.get(cname, {})
            recs = c.get("records", [])
            max_abs = {"old": 0.0, "new": 0.0}
            max_rel = {"old": 0.0, "new": 0.0}
            finite_ok = True
            consistency = 0.0
            for rec in recs:
                for lbl, prefix in (("old", "old_o512"), ("new", new_lbl)):
                    for stat in ("mean", "var"):
                        val = float(rec[f"{prefix}_{stat}"])
                        ref = float(rec[f"ref_{stat}"])
                        ae = abs(val - ref)
                        re = ae / max(abs(ref), 1e-12)
                        max_abs[lbl] = max(max_abs[lbl], ae)
                        max_rel[lbl] = max(max_rel[lbl], re)
                        consistency = max(
                            consistency,
                            abs(float(rec[f"{prefix}_{stat}_abs_err"]) - ae),
                            abs(float(rec[f"{prefix}_{stat}_scale_rel"]) - re),
                        )
                        if not (math.isfinite(val) and math.isfinite(ref)):
                            finite_ok = False
            ok = bool(
                len(recs) == 2 and finite_ok
                and max(max_abs.values()) <= ta
                and max(max_rel.values()) <= tr
                and consistency <= 1e-15
            )
            mom_ok = mom_ok and ok
            mom_cases[f"{dim}:{cname}"] = {
                "n_records": len(recs),
                "max_abs_err": max_abs,
                "max_scale_rel": max_rel,
                "consistency_max": float(consistency),
                "finite_ok": bool(finite_ok),
                "stored_gate_ok": bool(c.get("gate_ok")),
                "ok": bool(ok),
            }
    mom_ok = mom_ok and bool(moms.get("gate_ok"))
    details = {
        "predictive": {
            "tolerances": {"abs": p_abs, "scale_rel": p_rel},
            "cases": pred_cases,
            "stored_gate_ok": bool(pred.get("gate_ok")),
            "ok": bool(pred_ok),
        },
        "moments": {
            "tolerances_d1": {"abs": float(d1_tol["abs"]),
                              "scale_rel": float(d1_tol["scale_rel"])},
            "tolerances_d2": {"abs": float(d2_tol["abs"]),
                              "scale_rel": float(d2_tol["scale_rel"])},
            "cases": mom_cases,
            "stored_gate_ok": bool(moms.get("gate_ok")),
            "ok": bool(mom_ok),
        },
        "ok": bool(pred_ok and mom_ok),
    }
    return bool(details["ok"]), details


# ---------------------------------------------------------------------------
# Stationary predictive PMF (independent GH reference for all y)
# ---------------------------------------------------------------------------
def _stationary_pinf(params: dict) -> float:
    a = float(np.asarray(params["A"], dtype=np.float64)[0, 0])
    q = float(np.asarray(params["Q"], dtype=np.float64)[0, 0])
    return q / (1.0 - a * a)


def _stationary_mixture_pmf(model: str, params: dict, order: int = 512,
                            ymax: int = 400) -> dict:
    pinf = _stationary_pinf(params)
    sd = math.sqrt(max(pinf, 0.0))
    b = np.asarray(params["b"], dtype=np.float64)
    c = np.asarray(params["C"], dtype=np.float64)[:, 0]
    r = params.get("r")
    n = b.size
    z, w = P.stable_gh_normal(order)
    eta = b[:, None] + c[:, None] * (sd * z[None, :])  # (n, J)
    ys = np.arange(ymax + 1, dtype=np.float64)[:, None, None]
    eta3 = eta[None, :, :]  # (1, n, J)
    if model == "E3":
        rr = np.asarray(r, dtype=np.float64)[None, :, None]  # (1, n, 1)
        logp = P.emission_logpmf(ys, eta3, model, r=rr)
    else:
        logp = P.emission_logpmf(ys, eta3, model)
    node_pmf = np.exp(logp)  # (Y, n, J)
    mix = np.einsum("yuj,j->uy", node_pmf, w)  # (n, Y)
    totals = mix.sum(axis=1)
    tail_mass = float(1.0 - float(np.min(totals)))
    norm = mix / totals[:, None]
    cdf = np.cumsum(norm, axis=1)
    cdf[:, -1] = 1.0
    return {
        "pmf": norm,
        "cdf": cdf,
        "ymax": int(ymax),
        "order": int(order),
        "pinf": float(pinf),
        "node_total_min": float(np.min(totals)),
        "node_total_max": float(np.max(totals)),
        "tail_mass_before_norm": tail_mass,
        "gh_nodes": z,
        "gh_weights": w,
        "eta_nodes": eta,
    }


def _pit_stats(U: np.ndarray, bins: int) -> dict:
    u = np.asarray(U, dtype=np.float64)
    n = int(u.size)
    edges = np.linspace(0.0, 1.0, bins + 1)
    counts, _ = np.histogram(u, bins=edges)
    freq = counts.astype(np.float64) / float(n)
    nominal = 1.0 / float(bins)
    diff = freq - nominal
    se = math.sqrt(nominal * (1.0 - nominal) / float(n))
    z = diff / max(se, 1e-300)
    emp_cdf_edges = np.cumsum(counts).astype(np.float64) / float(n)
    grid_edges = np.arange(1, bins + 1, dtype=np.float64) / float(bins)
    edge_cdf_diff = np.abs(emp_cdf_edges - grid_edges)
    sorted_u = np.sort(u)
    i = np.arange(1, n + 1, dtype=np.float64)
    ks = float(max(np.max(i / n - sorted_u), np.max(sorted_u - (i - 1.0) / n), 0.0))
    max_bin_diff = float(np.max(np.abs(diff)))
    max_edge_cdf_diff = float(np.max(edge_cdf_diff))
    return {
        "n": n,
        "bins": int(bins),
        "bin_edges": edges.tolist(),
        "bin_counts": counts.tolist(),
        "bin_freq": freq.tolist(),
        "bin_nominal": nominal,
        "bin_max_abs_freq_diff": max_bin_diff,
        "bin_max_abs_z": float(np.max(np.abs(z))),
        "bin_z": z.tolist(),
        "edge_cdf_max_abs_diff": max_edge_cdf_diff,
        "ks_max_abs_diff": ks,
        "max_abs_pit_cdf_diff": float(max(max_edge_cdf_diff, ks)),
        "bin_se": float(se),
    }


def _pit_for_counts(pmf: np.ndarray, cdf: np.ndarray, Y: np.ndarray,
                    rng: np.random.Generator) -> dict:
    Y = np.asarray(Y, dtype=np.int64)
    n = pmf.shape[0]
    per_neuron = []
    for u in range(n):
        yy = Y[:, u]
        lo = np.zeros(Y.shape[0], dtype=np.float64)
        nz = yy > 0
        lo[nz] = cdf[u, yy[nz] - 1]
        p = pmf[u, yy]
        v = rng.random(Y.shape[0])
        per_neuron.append(lo + v * p)
    return {
        "U_per_neuron": per_neuron,
        "U_pooled": np.concatenate(per_neuron),
    }




# ---------------------------------------------------------------------------
# P2-RESID-MOM
# ---------------------------------------------------------------------------
def _gate_resid_mom(proto: dict) -> tuple[bool, dict]:
    p2 = proto["phase2"]
    bins = int(p2["resid_moment_bins"])
    n_per_bin = int(p2["resid_moment_n"])
    var_tol = float(p2["resid_moment_var_ratio_tol"])
    z_tol = float(p2["resid_moment_z_tol"])
    cases = {}
    all_ok = True
    for model in ("E1", "E3"):
        name = f"{model}_d1_T6_n2"
        _, params, _ = _case_params(proto, name)
        pinf = _stationary_pinf(params)
        sd = math.sqrt(max(pinf, 0.0))
        b = np.asarray(params["b"], dtype=np.float64)
        c = np.asarray(params["C"], dtype=np.float64)[:, 0]
        r_vec = params.get("r")
        n = b.size
        q_edges = np.linspace(0.0, 1.0, bins + 1)
        z_edges = sd * ndtri(np.clip(q_edges, 1e-12, 1.0 - 1e-12))
        per_neuron = []
        for u in range(n):
            bin_recs = []
            for k in range(bins):
                rng = np.random.default_rng(
                    N.seed_for(SEED_PREFIX, "resid_mom", model, u, k))
                uq = (float(k) + rng.random(n_per_bin)) / float(bins)
                z = sd * ndtri(uq)
                eta = b[u] + c[u] * z
                lam = DT * P.softplus_np(eta)
                if model == "E1":
                    y = rng.poisson(lam)
                    mu = lam
                    var = lam
                else:
                    rr = float(r_vec[u])
                    rate = rng.gamma(shape=rr, scale=lam / rr)
                    y = rng.poisson(np.clip(rate, 0.0, 1e7))
                    mu = lam
                    var = lam + lam * lam / rr
                resid = (y.astype(np.float64) - mu) / np.sqrt(var)
                mean_r = float(np.mean(resid))
                se_mean = float(np.std(resid, ddof=1) / math.sqrt(n_per_bin))
                mean_z = mean_r / max(se_mean, 1e-300)
                var_ratio = float(np.var(resid, ddof=1))
                m4 = float(np.mean((resid - mean_r) ** 4))
                var_se = math.sqrt(max((m4 - var_ratio * var_ratio)
                                       / float(n_per_bin), 0.0))
                var_z = (var_ratio - 1.0) / max(var_se, 1e-300)
                mean_ok = bool(abs(mean_z) <= z_tol)
                var_abs_ok = bool(abs(var_ratio - 1.0) <= var_tol)
                var_z_ok = bool(abs(var_z) <= z_tol)
                ok = bool(mean_ok and var_abs_ok and var_z_ok)
                bin_recs.append({
                    "bin": int(k),
                    "n": int(n_per_bin),
                    "mean": mean_r,
                    "mean_se": se_mean,
                    "mean_z": float(mean_z),
                    "var_ratio": var_ratio,
                    "var_ratio_abs_err": float(abs(var_ratio - 1.0)),
                    "var_se": float(var_se),
                    "var_z": float(var_z),
                    "mean_z_ok": mean_ok,
                    "var_ratio_abs_ok": var_abs_ok,
                    "var_z_ok": var_z_ok,
                    "ok": ok,
                })
            neuron_ok = all(r["ok"] for r in bin_recs)
            all_ok = all_ok and neuron_ok
            per_neuron.append({
                "neuron": int(u),
                "residual_definition": "(Y-mu(z))/sqrt(v(z))",
                "binning": "equal-probability stationary z quantile bins; mu(z) monotone in z",
                "quantile_prob_edges": q_edges.tolist(),
                "z_edges_clipped_for_display": z_edges.tolist(),
                "bins": bin_recs,
                "max_abs_mean_z": max(abs(r["mean_z"]) for r in bin_recs),
                "max_abs_var_ratio_err": max(abs(r["var_ratio"] - 1.0)
                                             for r in bin_recs),
                "max_abs_var_z": max(abs(r["var_z"]) for r in bin_recs),
                "ok": bool(neuron_ok),
            })
        cases[model] = {
            "model": model,
            "case": name,
            "pinf": float(pinf),
            "n_per_bin": int(n_per_bin),
            "bins": int(bins),
            "total_samples_per_neuron": int(n_per_bin * bins),
            "neurons": per_neuron,
            "ok": bool(all(r["ok"] for r in per_neuron)),
        }
        all_ok = all_ok and cases[model]["ok"]
    details = {
        "tolerances": {
            "var_ratio_abs": var_tol,
            "z": z_tol,
            "bins": bins,
            "n_per_bin": n_per_bin,
        },
        "definition": {
            "conditional_mean": "mu_u(z)=DT*softplus(b_u+C_u*z)",
            "conditional_var": "Poisson: mu; NB: mu+mu^2/r_u",
            "residual": "(Y-mu(z))/sqrt(v(z))",
            "bin_sample_size_note": (
                "protocol resid_moment_n=20000 applied per equal-probability bin "
                "(5 bins x 20000 = 100000 samples per neuron); never compares "
                "conditional variance directly to total empirical variance"
            ),
            "seed_prefix": SEED_PREFIX,
        },
        "cases": cases,
        "not_total_variance_comparison": True,
        "ok": bool(all_ok),
    }
    return bool(all_ok), details


# ---------------------------------------------------------------------------
# Posterior grid weights + Laplace diagnostic helpers
# ---------------------------------------------------------------------------
def _grid_posterior_weights_d1(Y: np.ndarray, params: dict, model: str,
                               M: int = 801,
                               range_lim=(-6.0, 6.0)) -> tuple[np.ndarray, np.ndarray]:
    Y = np.asarray(Y, dtype=np.float64)
    T_ = Y.shape[0]
    A = float(params["A"][0, 0])
    Q = float(params["Q"][0, 0])
    V0 = float(params["V0"][0, 0])
    mu0 = float(params["mu0"][0])
    c0 = np.asarray(params["C"], dtype=np.float64)[:, 0]
    b = np.asarray(params["b"], dtype=np.float64)
    r = np.asarray(params.get("r", [np.nan] * len(b)), dtype=np.float64)
    g = np.linspace(range_lim[0], range_lim[1], int(M))
    log_prior = -0.5 * (math.log(TWO_PI * V0) + (g - mu0) ** 2 / V0)
    log_trans = -0.5 * (math.log(TWO_PI * Q) + (g[None, :] - A * g[:, None]) ** 2 / Q)
    log_emit = np.empty((T_, M), dtype=np.float64)
    for t in range(T_):
        eta = b[None, :] + g[:, None] * c0[None, :]
        log_emit[t] = P.emission_logpmf(Y[t][None, :], eta, model,
                                        r=r[None, :]).sum(axis=1)
    alpha = np.empty((T_, M), dtype=np.float64)
    alpha[0] = log_prior + log_emit[0]
    for t in range(1, T_):
        alpha[t] = logsumexp(alpha[t - 1][:, None] + log_trans, axis=0) + log_emit[t]
    beta = np.zeros((T_, M), dtype=np.float64)
    for t in range(T_ - 2, -1, -1):
        beta[t] = logsumexp(log_trans + (log_emit[t + 1] + beta[t + 1])[None, :], axis=1)
    W = np.empty((T_, M), dtype=np.float64)
    for t in range(T_):
        lw = alpha[t] + beta[t]
        W[t] = np.exp(lw - logsumexp(lw))
    return W, g


def _emission_pmf_grid(ymax: int, eta: np.ndarray, model: str, r=None) -> np.ndarray:
    ys = np.arange(ymax + 1, dtype=np.float64)[:, None, None]
    eta3 = np.asarray(eta, dtype=np.float64)[None, :, :]
    if model == "E3":
        rr = np.asarray(r, dtype=np.float64)[None, None, :]
        return np.exp(P.emission_logpmf(ys, eta3, model, r=rr))
    return np.exp(P.emission_logpmf(ys, eta3, model))


def _laplace_grid_diagnostic(proto: dict, lap_score: dict,
                             ymax: int = 200) -> dict:
    import torch as _torch
    from experiments.magi_hg_round import nrc_v1_laplace_ref as L
    out = {}
    for model in ("E1", "E3"):
        name = f"{model}_d1_T6_n2"
        case, params, theta = _case_params(proto, name)
        Y = np.asarray(case["Y"], dtype=np.int64)
        T_, n = Y.shape
        W, g = _grid_posterior_weights_d1(Y, params, model, M=801,
                                         range_lim=(-6.0, 6.0))
        c = np.asarray(params["C"], dtype=np.float64)[:, 0]
        b = np.asarray(params["b"], dtype=np.float64)
        r = params.get("r")
        eta_grid = b[None, :] + g[:, None] * c[None, :]  # (M, n)
        pmf_nodes = _emission_pmf_grid(ymax, eta_grid, model, r=r)  # (Y,M,n)
        # grid posterior predictive pmf: sum_z W[t,z] pmf(y|z)
        G_grid = np.einsum("tz,yzu->tyu", W, pmf_nodes)  # (T, Y, n)
        obs_p = np.empty((T_, n), dtype=np.float64)
        for t in range(T_):
            for u in range(n):
                obs_p[t, u] = G_grid[t, Y[t, u], u]
        grid_nll = float(-np.mean(np.log(np.maximum(obs_p, 1e-300))))

        # Laplace Gaussian posterior: stored exact mode + torch exact Hessian
        z_mode = np.asarray(lap_score["small_cases"][name]["mode"]["z"],
                            dtype=np.float64)
        th_t = _torch.as_tensor(theta, dtype=_torch.float64)
        Y_t = _torch.as_tensor(Y.astype(np.float64), dtype=_torch.float64)
        z_t = _torch.as_tensor(z_mode, dtype=_torch.float64)
        H_t = -_torch.autograd.functional.hessian(
            lambda zz: L.torch_logjoint(zz, th_t, Y_t, model, 1, 2, DT), z_t)
        H = H_t.detach().numpy()
        eigs = np.linalg.eigvalsh(H)
        cov = np.linalg.inv(H)
        var_diag = np.diag(cov)
        # GH marginal integration under N(z_mode[t], cov_tt)
        zq, wq = P.stable_gh_normal(128)
        G_lap = np.zeros((T_, ymax + 1, n), dtype=np.float64)
        for t in range(T_):
            sd = math.sqrt(max(float(var_diag[t]), 0.0))
            eta_t = b[None, :] + (z_mode[t] + sd * zq)[:, None] * c[None, :]
            pmf_t = _emission_pmf_grid(ymax, eta_t, model, r=r)  # (Y,M,n)
            G_lap[t] = np.einsum("ymu,m->yu", pmf_t, wq)
        obs_p_lap = np.empty((T_, n), dtype=np.float64)
        for t in range(T_):
            for u in range(n):
                obs_p_lap[t, u] = G_lap[t, Y[t, u], u]
        lap_nll = float(-np.mean(np.log(np.maximum(obs_p_lap, 1e-300))))
        # reliability diagnostic on pooled (t,u) predictive distributions
        cdf_grid = np.cumsum(G_grid, axis=1)
        cdf_grid[:, -1, :] = 1.0
        cdf_lap = np.cumsum(G_lap, axis=1)
        cdf_lap[:, -1, :] = 1.0
        flat_grid = G_grid.transpose(0, 2, 1).reshape(T_ * n, ymax + 1)
        flat_lap = G_lap.transpose(0, 2, 1).reshape(T_ * n, ymax + 1)
        flat_cdf_grid = cdf_grid.transpose(0, 2, 1).reshape(T_ * n, ymax + 1)
        flat_cdf_lap = cdf_lap.transpose(0, 2, 1).reshape(T_ * n, ymax + 1)
        rng = np.random.default_rng(
            N.seed_for(SEED_PREFIX, "laplace_grid_reliability_diag", model))
        Ns = 20000
        idx = rng.integers(0, T_ * n, size=Ns)
        uu = rng.random(Ns)
        ys = np.empty(Ns, dtype=np.int64)
        for k in range(T_ * n):
            sel = idx == k
            if np.any(sel):
                ys[sel] = np.searchsorted(flat_cdf_grid[k], uu[sel])
        # randomized PIT under grid and under Laplace
        vv = rng.random(Ns)
        U_grid = np.empty(Ns, dtype=np.float64)
        U_lap = np.empty(Ns, dtype=np.float64)
        for k in range(T_ * n):
            sel = idx == k
            if not np.any(sel):
                continue
            yk = ys[sel]
            lo_g = np.where(yk > 0, flat_cdf_grid[k, np.maximum(yk - 1, 0)], 0.0)
            lo_l = np.where(yk > 0, flat_cdf_lap[k, np.maximum(yk - 1, 0)], 0.0)
            U_grid[sel] = lo_g + vv[sel] * flat_grid[k, yk]
            U_lap[sel] = lo_l + vv[sel] * flat_lap[k, yk]
        stats_grid = _pit_stats(U_grid, 20)
        stats_lap = _pit_stats(U_lap, 20)
        out[model] = {
            "case": name,
            "grid_M": 801,
            "ymax": int(ymax),
            "laplace_mode_gz_inf": float(lap_score["small_cases"][name]["mode"]["gz_inf"]),
            "laplace_hessian_min_eig": float(np.min(eigs)),
            "laplace_hessian_max_eig": float(np.max(eigs)),
            "grid_mean_nll": grid_nll,
            "laplace_mean_nll": lap_nll,
            "laplace_minus_grid_nll": float(lap_nll - grid_nll),
            "max_abs_predictive_pmf_diff": float(np.max(np.abs(G_grid - G_lap))),
            "max_abs_predictive_cdf_diff": float(np.max(np.abs(cdf_grid - cdf_lap))),
            "reliability_grid_on_grid_samples": {
                "bin_max_abs_freq_diff": stats_grid["bin_max_abs_freq_diff"],
                "max_abs_pit_cdf_diff": stats_grid["max_abs_pit_cdf_diff"],
            },
            "reliability_laplace_on_grid_samples": {
                "bin_max_abs_freq_diff": stats_lap["bin_max_abs_freq_diff"],
                "max_abs_pit_cdf_diff": stats_lap["max_abs_pit_cdf_diff"],
            },
            "reliability_calibration_diff_laplace_vs_grid": float(
                max(abs(a - b_) for a, b_ in zip(stats_lap["bin_freq"],
                                                 stats_grid["bin_freq"]))),
            "diagnostic_only": True,
        }
    return out


# ---------------------------------------------------------------------------
# P2-RELIABILITY
# ---------------------------------------------------------------------------
def _gate_reliability(proto: dict, diag: dict) -> tuple[bool, dict]:
    p2 = proto["phase2"]
    Ns = int(p2["reliability_n"])
    bins = int(p2["reliability_bins"])
    abs_tol = float(p2["reliability_abs_tol"])
    z_tol = float(p2["reliability_z_tol"])
    cases = {}
    all_ok = True
    for model in ("E1", "E3"):
        name = f"{model}_d1_T6_n2"
        _, params, _ = _case_params(proto, name)
        mix = _stationary_mixture_pmf(model, params, order=512)
        pmf, cdf = mix["pmf"], mix["cdf"]
        pinf = _stationary_pinf(params)
        sd = math.sqrt(max(pinf, 0.0))
        b = np.asarray(params["b"], dtype=np.float64)
        c = np.asarray(params["C"], dtype=np.float64)[:, 0]
        r_vec = params.get("r")
        rng = np.random.default_rng(
            N.seed_for(SEED_PREFIX, "reliability", model, "samples"))
        z = sd * rng.standard_normal(Ns)
        eta = b[None, :] + z[:, None] * c[None, :]
        lam = DT * P.softplus_np(eta)
        Y = np.empty((Ns, b.size), dtype=np.int64)
        for u in range(b.size):
            if model == "E1":
                Y[:, u] = rng.poisson(lam[:, u])
            else:
                rr = float(r_vec[u])
                rate = rng.gamma(shape=rr, scale=lam[:, u] / rr)
                Y[:, u] = rng.poisson(np.clip(rate, 0.0, 1e7))
        pit = _pit_for_counts(pmf, cdf, Y, rng)
        per_neuron = []
        for u in range(b.size):
            st = _pit_stats(pit["U_per_neuron"][u], bins)
            ok = bool(st["bin_max_abs_freq_diff"] <= abs_tol
                      and st["bin_max_abs_z"] <= z_tol)
            all_ok = all_ok and ok
            per_neuron.append({
                "neuron": int(u),
                "ok": ok,
                **st,
            })
        pooled = _pit_stats(pit["U_pooled"], bins)
        cases[model] = {
            "model": model,
            "case": name,
            "n_per_neuron": int(Ns),
            "bins": int(bins),
            "pit_method": "randomized PIT of stationary mixture predictive PMF on true model samples",
            "predictive_reference": {
                "method": "GH stationary mixture order=512 over all y grid",
                "y_grid_max": mix["ymax"],
                "tail_mass_before_norm": mix["tail_mass_before_norm"],
                "node_total_min": mix["node_total_min"],
                "node_total_max": mix["node_total_max"],
            },
            "neurons": per_neuron,
            "pooled": {
                "n": pooled["n"],
                "bin_max_abs_freq_diff": pooled["bin_max_abs_freq_diff"],
                "max_abs_pit_cdf_diff": pooled["max_abs_pit_cdf_diff"],
                "bin_max_abs_z": pooled["bin_max_abs_z"],
            },
            "ok": bool(all(n["ok"] for n in per_neuron)),
        }
        all_ok = all_ok and cases[model]["ok"]
    details = {
        "tolerances": {"abs": abs_tol, "z": z_tol,
                       "n": Ns, "bins": bins},
        "seed_prefix": SEED_PREFIX,
        "cases": cases,
        "diagnostic_laplace_vs_grid": diag,
        "diagnostic_only_note": (
            "Laplace-vs-grid posterior predictive reliability/score differences "
            "are diagnostic only and do not gate P2-RELIABILITY/P2-PROB-SCORE."
        ),
        "ok": bool(all_ok),
    }
    return bool(all_ok), details


# ---------------------------------------------------------------------------
# P2-PROB-SCORE
# ---------------------------------------------------------------------------
def _generate_holdout(model: str, params: dict, T_: int = 6) -> dict:
    rng = np.random.default_rng(
        N.seed_for(SEED_PREFIX, "prob_score_holdout", model))
    A = float(params["A"][0, 0])
    Q = float(params["Q"][0, 0])
    V0 = float(params["V0"][0, 0])
    mu0 = float(params["mu0"][0])
    b = np.asarray(params["b"], dtype=np.float64)
    c = np.asarray(params["C"], dtype=np.float64)[:, 0]
    r_vec = params.get("r")
    n = b.size
    z = np.empty(T_, dtype=np.float64)
    Y = np.empty((T_, n), dtype=np.int64)
    z[0] = mu0 + math.sqrt(V0) * rng.standard_normal()
    for t in range(T_):
        if t > 0:
            z[t] = A * z[t - 1] + math.sqrt(Q) * rng.standard_normal()
        eta = b + c * z[t]
        lam = DT * P.softplus_np(eta)
        for u in range(n):
            if model == "E1":
                Y[t, u] = rng.poisson(lam[u])
            else:
                rr = float(r_vec[u])
                rate = rng.gamma(shape=rr, scale=lam[u] / rr)
                Y[t, u] = rng.poisson(min(max(float(rate), 0.0), 1e7))
    return {
        "T": int(T_),
        "n": int(n),
        "Y": Y.tolist(),
        "z": z.tolist(),
        "seed_rule": f"nrc_v1_common.seed_for({SEED_PREFIX!r}, 'prob_score_holdout', model)",
    }


def _gate_prob_score(proto: dict, diag: dict) -> tuple[bool, dict]:
    p2 = proto["phase2"]
    Ns = int(p2["prob_score_n"])
    tol = float(p2["prob_score_reliability_abs_tol"])
    cases = {}
    all_ok = True
    for model in ("E1", "E3"):
        name = f"{model}_d1_T6_n2"
        _, params, _ = _case_params(proto, name)
        mix = _stationary_mixture_pmf(model, params, order=512)
        pmf, cdf = mix["pmf"], mix["cdf"]
        hold = _generate_holdout(model, params, T_=6)
        Y = np.asarray(hold["Y"], dtype=np.int64)
        T_, n = Y.shape
        logp_obs = np.empty((T_, n), dtype=np.float64)
        for t in range(T_):
            for u in range(n):
                logp_obs[t, u] = math.log(max(float(pmf[u, Y[t, u]]), 1e-300))
        mean_nll = float(-np.mean(logp_obs))
        log_score = float(-mean_nll)
        # independent N=20000 generated samples from reference predictive PMF
        calib = {}
        rng = np.random.default_rng(
            N.seed_for(SEED_PREFIX, "prob_score_pit", model, "calib_final"))
        per_neuron_stats = []
        U_list = []
        for u in range(n):
            uu = rng.random(Ns)
            ys = np.minimum(np.searchsorted(cdf[u], uu), mix["ymax"])
            vv = rng.random(Ns)
            lo = np.zeros(Ns, dtype=np.float64)
            nz = ys > 0
            lo[nz] = cdf[u, ys[nz] - 1]
            U = lo + vv * pmf[u, ys]
            U_list.append(U)
            st = _pit_stats(U, 20)
            st["neuron"] = int(u)
            per_neuron_stats.append(st)
        pooled = _pit_stats(np.concatenate(U_list), 20)
        calib["final"] = {
            "n_per_neuron": int(Ns),
            "neurons": per_neuron_stats,
            "pooled": {
                "n": pooled["n"],
                "bin_max_abs_freq_diff": pooled["bin_max_abs_freq_diff"],
                "max_abs_pit_cdf_diff": pooled["max_abs_pit_cdf_diff"],
                "ks_max_abs_diff": pooled["ks_max_abs_diff"],
                "edge_cdf_max_abs_diff": pooled["edge_cdf_max_abs_diff"],
            },
            "max_abs_pit_cdf_diff": float(max(
                st["max_abs_pit_cdf_diff"] for st in per_neuron_stats)),
            "bin_max_abs_freq_diff": float(max(
                st["bin_max_abs_freq_diff"] for st in per_neuron_stats)),
            "ok": bool(all(
                st["max_abs_pit_cdf_diff"] <= tol
                and st["bin_max_abs_freq_diff"] <= tol
                for st in per_neuron_stats)),
        }
        score_finite = bool(math.isfinite(mean_nll) and math.isfinite(log_score)
                            and np.all(np.isfinite(logp_obs)))
        ok = bool(score_finite and calib["final"]["ok"])
        all_ok = all_ok and ok
        cases[model] = {
            "model": model,
            "case": name,
            "holdout_generation": hold,
            "holdout_y": hold["Y"],
            "predictive_reference": {
                "method": "independent GH order=512 stationary mixture over all y",
                "y_grid_max": mix["ymax"],
                "tail_mass_before_norm": mix["tail_mass_before_norm"],
            },
            "logp_obs": logp_obs.tolist(),
            "mean_predictive_nll": mean_nll,
            "log_score": log_score,
            "score_finite": score_finite,
            "pit_calibration": calib,
            "max_abs_pit_cdf_diff": calib["final"]["max_abs_pit_cdf_diff"],
            "ok": ok,
        }
    details = {
        "tolerances": {"pit_cdf_abs": tol, "n": Ns},
        "score_definition": (
            "mean held-out predictive NLL = -mean log G_u(Y_hold[t,u]) using "
            "independent stationary mixture predictive PMF; log_score is its negative"
        ),
        "heldout_is_synthetic_not_training_objective": True,
        "seed_prefix": SEED_PREFIX,
        "cases": cases,
        "diagnostic_laplace_vs_grid": diag,
        "diagnostic_only_note": (
            "Laplace vs grid posterior predictive score difference is diagnostic "
            "only; Laplace is not required to win."
        ),
        "ok": bool(all_ok),
    }
    return bool(all_ok), details


# ---------------------------------------------------------------------------
def _gate_maxt(proto: dict, boot: dict) -> tuple[bool, dict]:
    B = int(proto["p0m_bootstrap"]["B"])
    alpha = float(proto["p0m_bootstrap"]["alpha"])
    T_obs_proto = float(proto["p0m_bootstrap"]["observed_T_max"])
    T_vals = np.asarray(boot.get("T_values", []), dtype=np.float64)
    T_obs = float(boot.get("T_obs", float("nan")))
    length_ok = len(T_vals) == B and T_vals.size == B
    finite_ok = bool(np.all(np.isfinite(T_vals)))
    count_ge = int(np.sum(T_vals >= T_obs)) if finite_ok else -1
    p_value = float((1.0 + count_ge) / (B + 1.0))
    q95 = float(np.quantile(T_vals, 0.95, method="linear"))
    gate = bool(p_value > alpha and T_obs <= q95)
    stored_global = boot.get("global", {})
    stored_gate = bool(boot.get("gates", {}).get("P2-MAXT"))
    consistency = {
        "p_value_diff": abs(float(stored_global.get("p_value", -1.0)) - p_value),
        "q95_diff": abs(float(stored_global.get("q95", -1.0)) - q95),
        "count_ge_diff": int(stored_global.get("count_ge_observed", -999)) - count_ge,
        "T_obs_matches_proto": abs(T_obs - T_obs_proto) <= 1e-15,
        "stored_gate_matches": stored_gate == gate,
    }
    ok = bool(length_ok and finite_ok and T_obs == T_obs_proto
              and consistency["p_value_diff"] <= 1e-12
              and consistency["q95_diff"] <= 1e-12
              and consistency["count_ge_diff"] == 0
              and stored_gate == gate)
    details = {
        "B": B,
        "alpha": alpha,
        "T_obs": T_obs,
        "T_obs_proto": T_obs_proto,
        "count_ge_observed": count_ge,
        "p_value": p_value,
        "q95": q95,
        "q95_method": "linear",
        "gate_p_gt_alpha": bool(p_value > alpha),
        "gate_T_obs_le_q95": bool(T_obs <= q95),
        "recomputed_gate": bool(gate),
        "stored_gate": stored_gate,
        "length_ok": bool(length_ok),
        "finite_ok": bool(finite_ok),
        "consistency": consistency,
        "old_M_MC_all_false": bool(boot.get("gates", {}).get("old_M_MC_all_false")),
        "old_M_GH_all_false": bool(boot.get("gates", {}).get("old_M_GH_all_false")),
        "interpretation": boot.get("interpretation"),
        "ok": bool(ok and gate),
    }
    return bool(details["ok"]), details


# ---------------------------------------------------------------------------
# P2-DIRECTIONAL, P2-WHITEN-LOCATE, P2-I3-REFONLY
# ---------------------------------------------------------------------------
def _gate_directional(proto: dict, lap_score: dict) -> tuple[bool, dict]:
    small = lap_score.get("small_cases", {})
    names = ["E1_d1_T6_n2", "E3_d1_T6_n2", "E1_d2_T4_n2", "E3_d2_T4_n2"]
    gz_tol = 1e-8
    fixed_tol = 1e-6
    prof_tol = 2e-5
    cases = {}
    all_ok = True
    for name in names:
        sc = small.get(name, {})
        mode = sc.get("mode", {})
        gz = float(mode.get("gz_inf", float("nan")))
        conv = bool(mode.get("converged"))
        fsel = sc.get("fixedz", {}).get("selected", {})
        psel = sc.get("profile", {}).get("selected", {})
        fmax = float(fsel.get("max_abs_diff", float("nan")))
        pmax = float(psel.get("max_abs_diff", float("nan")))
        fok = bool(fsel.get("ok") and fmax <= fixed_tol)
        pok = bool(psel.get("ok") and pmax <= prof_tol)
        gzok = bool(conv and gz <= gz_tol)
        ok = bool(gzok and fok and pok)
        all_ok = all_ok and ok
        cases[name] = {
            "mode_converged": conv,
            "gz_inf": gz,
            "gz_inf_ok": gzok,
            "fixedz_selected_eps": fsel.get("eps"),
            "fixedz_max_abs_diff": fmax,
            "fixedz_tol": fixed_tol,
            "fixedz_ok": fok,
            "profile_selected_eps": psel.get("eps"),
            "profile_max_abs_diff": pmax,
            "profile_tol": prof_tol,
            "profile_ok": pok,
            "implicit_to_fixed_max_ratio": float(
                sc.get("profile", {}).get("impl_to_fixed_max_ratio",
                                          float("nan"))),
            "ok": ok,
        }
    gauge = lap_score.get("gauge_tests", {})
    gauge_out = {}
    for name in ("E1_d1_T6_n2", "E3_d1_T6_n2"):
        g = gauge.get(name, {})
        dirs = g.get("directions", [])
        ad_diffs = []
        fd_diffs = []
        for rec in dirs:
            ad_diffs.append(abs(float(rec["dF_white_ad"]) - float(rec["dF_orig_ad"])))
            fd_diffs.append(abs(float(rec["dF_white_fd"]) - float(rec["dF_orig_fd"])))
        max_ad = float(max(ad_diffs)) if ad_diffs else float("nan")
        max_fd = float(max(fd_diffs)) if fd_diffs else float("nan")
        gz_o = float(g.get("mode_orig_gz_inf", float("nan")))
        gz_w = float(g.get("mode_white_gz_inf", float("nan")))
        ok = bool(
            len(dirs) == 4
            and gz_o <= gz_tol and gz_w <= gz_tol
            and max_ad <= 1e-6 and max_fd <= 1e-5
            and bool(g.get("gate_ok"))
        )
        all_ok = all_ok and ok
        gauge_out[name] = {
            "n_directions": len(dirs),
            "mode_orig_gz_inf": gz_o,
            "mode_white_gz_inf": gz_w,
            "max_dF_ad_diff": max_ad,
            "max_dF_fd_diff": max_fd,
            "ad_tol": 1e-6,
            "fd_tol": 1e-5,
            "stored_gate_ok": bool(g.get("gate_ok")),
            "ok": ok,
        }
    details = {
        "tolerances": {"gz_inf": gz_tol, "fixedz": fixed_tol,
                       "profile": prof_tol, "gauge_ad": 1e-6,
                       "gauge_fd": 1e-5},
        "small_cases": cases,
        "gauge_tests": gauge_out,
        "coordinate_note": (
            "Directional derivatives are compared along the same physical fixed "
            "parameter directions and in d=1 whitened coordinates; norm comparisons "
            "across coordinates are not used."
        ),
        "ok": bool(all_ok),
    }
    max_gz = max([v["gz_inf"] for v in cases.values()]
                 + [v["mode_orig_gz_inf"] for v in gauge_out.values()]
                 + [v["mode_white_gz_inf"] for v in gauge_out.values()])
    details["max_gz_inf"] = float(max_gz)
    return bool(all_ok), details


def _gate_whiten_locate(proto: dict, lap_score: dict) -> tuple[bool, dict]:
    ucla = lap_score.get("ucla", {})
    mo = ucla.get("mode_orig", {})
    wh = ucla.get("whiten", {})
    old = ucla.get("old_p0n_equivalence_readonly", {})
    old_p0n_path = "results/magi_hg/p0n_gauge_whitening_cells/UCLA034_E3_frozen_p0n_gauge_whitening_cell.json"
    proto_old = proto["old_readonly_expected"]
    expected_sha = proto_old.get(old_p0n_path)
    actual_sha = N.sha_file(old_p0n_path)
    F_exact_o = float(mo.get("F_exact", float("nan")))
    F_exact_w = float(wh.get("F_exact", float("nan")))
    F_diff = abs(F_exact_w - F_exact_o)
    F_diff_rel = F_diff / max(1.0, abs(F_exact_o))
    exact_white_ok = bool(F_diff <= 1e-6 and F_diff_rel <= 1e-9)
    old_abs = float(old.get("laplace_F_diff_abs", float("nan")))
    old_rel = float(old.get("laplace_F_diff_rel", float("nan")))
    old_recorded = bool(abs(old_abs - 3.698292130138725e-05) <= 1e-15
                        and abs(old_rel - 3.864423740590802e-09) <= 1e-18)
    old_sha_ok = bool(
        old.get("cell_sha256") == actual_sha == expected_sha
    )
    logdet_ok = bool(
        math.isfinite(float(mo.get("logdet_exact", float("nan"))))
        and math.isfinite(float(mo.get("logdet_fisher", float("nan"))))
        and float(mo.get("logdet_exact")) > 0.0
        and float(mo.get("logdet_fisher")) > 0.0
    )
    gz_ok = bool(
        float(mo.get("gz_inf", float("nan"))) <= 1e-8
        and float(wh.get("gz_inf", float("nan"))) <= 1e-8
    )
    hvp_ok = bool(ucla.get("hvp_check", {}).get("ok"))
    pd_ok = bool(float(mo.get("D_exact_min_eig", -1.0)) > 0.0
                 and float(mo.get("D_fisher_min_eig", -1.0)) > 0.0)
    boundary_floor = {
        "ucla_P0N_boundary_floor_fields_present": False,
        "note": (
            "P0-N cell reports equivalence fields only (no boundary/floor flags); "
            "new exact/Fisher modes are interior with positive-definite D blocks and "
            "old frozen Fisher Laplace reports 500 Newton iterations, unconverged."
        ),
        "old_fisher_newton_iters": int(ucla.get("old_fisher_laplace_record", {})
                                       .get("newton_iters", -1)),
        "old_fisher_newton_converged": bool(
            ucla.get("old_fisher_laplace_record", {}).get("newton_converged")),
    }
    ok = bool(
        bool(ucla.get("gate_ok")) and exact_white_ok and old_recorded
        and old_sha_ok and logdet_ok and gz_ok and hvp_ok and pd_ok
        and bool(wh.get("exact_white_F_ok"))
    )
    details = {
        "old_p0n_cell_path": old_p0n_path,
        "old_p0n_cell_sha256": actual_sha,
        "old_p0n_expected_sha256": expected_sha,
        "old_p0n_sha_ok": old_sha_ok,
        "old_p0n_laplace_F_diff_abs": old_abs,
        "old_p0n_laplace_F_diff_rel": old_rel,
        "old_p0n_recorded": old_recorded,
        "old_p0n_threshold_laplace": float(
            old.get("thresholds", {}).get("laplace", float("nan"))),
        "F_exact_orig": F_exact_o,
        "F_exact_white": F_exact_w,
        "F_exact_diff_abs": F_diff,
        "F_exact_diff_rel": F_diff_rel,
        "exact_white_F_abs_tol": 1e-6,
        "exact_white_F_scale_rel_tol": 1e-9,
        "exact_white_F_ok": exact_white_ok,
        "logdet_exact": float(mo.get("logdet_exact", float("nan"))),
        "logdet_fisher": float(mo.get("logdet_fisher", float("nan"))),
        "logdet_exact_minus_fisher": float(
            mo.get("exact_minus_fisher_logdet", float("nan"))),
        "F_fisher_at_exact_mode": float(
            mo.get("F_fisher_at_exact_mode", float("nan"))),
        "mode_orig_gz_inf": float(mo.get("gz_inf", float("nan"))),
        "mode_white_gz_inf": float(wh.get("gz_inf", float("nan"))),
        "hvp_ok": hvp_ok,
        "positive_definite_D_blocks": pd_ok,
        "boundary_floor": boundary_floor,
        "conclusion": (
            "Old UCLA034 E3 P0-N Fisher Laplace difference 3.698e-5 is localized "
            "to old Newton convergence/precision (500 iters, unconverged) and "
            "Fisher-vs-exact Hessian choice; exact whitening invariance passes, "
            "so this is not evidence of an altered observation probability law."
        ),
        "note": (
            "Same UCLA034 mouse, same Yfit; endpoint/coordinate diagnostic, not an "
            "independent cohort replication."
        ),
        "ok": ok,
    }
    return ok, details


def _gate_i3_refonly(proto: dict, lap_score: dict) -> tuple[bool, dict]:
    i3 = lap_score.get("i3_diag", {})
    p0o = "results/magi_hg/p0o_gradient_mode_audit_cells/sim_d2_p0o_gradient_mode_audit_cell.json"
    p0i = "results/magi_hg/p0i_laplace_direct_cells/sim_d2_p0i_laplace_direct_cell.json"
    proto_old = proto["old_readonly_expected"]
    ok_o = N.sha_file(p0o)
    ok_i = N.sha_file(p0i)
    sha_ok = bool(
        ok_o == proto_old.get(p0o) == i3.get("source_p0o_cell_sha256")
        and ok_i == proto_old.get(p0i) == i3.get("source_p0i_cell_sha256")
    )
    strict = i3.get("strict_mode", {})
    boundary = i3.get("boundary", {})
    ok = bool(
        i3.get("reference_only") is True
        and i3.get("is_strict_optimization_truth") is False
        and bool(i3.get("gate_ok"))
        and bool(i3.get("raw_chain_fd_compat", {}).get("ok"))
        and sha_ok
        and bool(strict.get("converged") is False)
    )
    details = {
        "key": i3.get("key"),
        "model": i3.get("model"),
        "shape": i3.get("shape"),
        "position": i3.get("position"),
        "reference_only": i3.get("reference_only"),
        "is_strict_optimization_truth": i3.get("is_strict_optimization_truth"),
        "gate_ok": i3.get("gate_ok"),
        "strict_mode_converged": strict.get("converged"),
        "strict_mode_iters": strict.get("iters"),
        "strict_mode_gz_inf": strict.get("gz_inf"),
        "raw_chain_fd_compat_ok": i3.get("raw_chain_fd_compat", {}).get("ok"),
        "v0_min_eig": boundary.get("v0_min_eig"),
        "v0_max_eig": boundary.get("v0_max_eig"),
        "fixedz_frac_triggered_eps_count": boundary.get("fixedz_frac_triggered_eps_count"),
        "profile_floor_triggered_eps_count": boundary.get("profile_floor_triggered_eps_count"),
        "source_p0i_cell": p0i,
        "source_p0i_sha": ok_i,
        "source_p0o_cell": p0o,
        "source_p0o_sha": ok_o,
        "sha_ok": sha_ok,
        "note": (
            "sim_d2:ref:I3 remains reference-only and is not strict optimization "
            "truth; it is not promoted to PASS or used for optimization."
        ),
        "ok": ok,
    }
    return ok, details


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run() -> int:
    t0 = time.time()
    proto, fchecks = N.load_protocol()
    proto_sha = N.sha_file(N.PROTOCOL_PATH)
    design_sha = N.sha_file(N.DESIGN_DOC)
    phase1 = N.load_json(PHASE1_SCORE)
    phase1_val = N.load_json(PHASE1_VALIDATION)
    lap_score = N.load_json(LAPLACE_SCORE)
    lap_val = N.load_json(LAPLACE_VALIDATION)
    boot = N.load_json(BOOT_SCORE)
    boot_val = N.load_json(BOOT_VALIDATION)

    print("[gates] reading Phase 1 / Laplace / bootstrap results...", flush=True)
    p2_emit, d_emit = _gate_emit_ref(proto, phase1)
    p2_quad, d_quad = _gate_quad_ref(proto, phase1)
    p2_maxt, d_maxt = _gate_maxt(proto, boot)
    p2_dir, d_dir = _gate_directional(proto, lap_score)
    p2_white, d_white = _gate_whiten_locate(proto, lap_score)
    p2_i3, d_i3 = _gate_i3_refonly(proto, lap_score)
    print(f"[gates] refs: emit={p2_emit} quad={p2_quad} maxt={p2_maxt} "
          f"directional={p2_dir} white={p2_white} i3={p2_i3}", flush=True)

    print("[gates] computing Laplace-vs-grid diagnostics...", flush=True)
    diag = _laplace_grid_diagnostic(proto, lap_score)
    print("[gates] running P2-RESID-MOM...", flush=True)
    p2_resid, d_resid = _gate_resid_mom(proto)
    print(f"[gates] resid_mom ok={p2_resid} t={time.time() - t0:.2f}s", flush=True)
    print("[gates] running P2-RELIABILITY...", flush=True)
    p2_rel, d_rel = _gate_reliability(proto, diag)
    print(f"[gates] reliability ok={p2_rel} t={time.time() - t0:.2f}s", flush=True)
    print("[gates] running P2-PROB-SCORE...", flush=True)
    p2_prob, d_prob = _gate_prob_score(proto, diag)
    print(f"[gates] prob_score ok={p2_prob} t={time.time() - t0:.2f}s", flush=True)

    phase2_names = list(proto["gates"]["phase2"])
    phase2_gates = {
        "P2-EMIT-REF": bool(p2_emit),
        "P2-QUAD-REF": bool(p2_quad),
        "P2-RESID-MOM": bool(p2_resid),
        "P2-RELIABILITY": bool(p2_rel),
        "P2-MAXT": bool(p2_maxt),
        "P2-PROB-SCORE": bool(p2_prob),
        "P2-DIRECTIONAL": bool(p2_dir),
        "P2-WHITEN-LOCATE": bool(p2_white),
        "P2-I3-REFONLY": bool(p2_i3),
    }
    if set(phase2_gates) != set(phase2_names):
        raise RuntimeError("phase2 gate name mismatch with protocol")
    p2_all = bool(all(phase2_gates[g] for g in phase2_names))
    p1_gates = phase1.get("gates", {})
    p1_names = list(proto["gates"]["phase1"])
    p1_recomputed = bool(all(bool(p1_gates.get(g)) for g in p1_names))
    p1_all = bool(p1_gates.get("P1-ALL")) and p1_recomputed
    phase3_entry = bool(p1_all and p2_all)

    gates = dict(phase2_gates)
    gates["P1-ALL"] = p1_all
    gates["P2-ALL"] = p2_all
    gates["phase3_entry_allowed"] = phase3_entry
    details = {
        "P2-EMIT-REF": d_emit,
        "P2-QUAD-REF": d_quad,
        "P2-RESID-MOM": d_resid,
        "P2-RELIABILITY": d_rel,
        "P2-MAXT": d_maxt,
        "P2-PROB-SCORE": d_prob,
        "P2-DIRECTIONAL": d_dir,
        "P2-WHITEN-LOCATE": d_white,
        "P2-I3-REFONLY": d_i3,
    }
    doc = _top_common(proto_sha, design_sha, fchecks)
    doc.update({
        "elapsed_sec": float(time.time() - t0),
        "source_artifacts": {
            "phase1_score": PHASE1_SCORE,
            "phase1_score_sha256": N.sha_file(PHASE1_SCORE),
            "phase1_validation": PHASE1_VALIDATION,
            "phase1_validation_sha256": N.sha_file(PHASE1_VALIDATION),
            "phase1_validation_all_checks_pass": bool(
                phase1_val.get("all_checks_pass")),
            "laplace_score": LAPLACE_SCORE,
            "laplace_score_sha256": N.sha_file(LAPLACE_SCORE),
            "laplace_validation": LAPLACE_VALIDATION,
            "laplace_validation_sha256": N.sha_file(LAPLACE_VALIDATION),
            "laplace_validation_all_checks_pass": bool(
                lap_val.get("all_checks_pass")),
            "bootstrap_score": BOOT_SCORE,
            "bootstrap_score_sha256": N.sha_file(BOOT_SCORE),
            "bootstrap_validation": BOOT_VALIDATION,
            "bootstrap_validation_sha256": N.sha_file(BOOT_VALIDATION),
            "bootstrap_validation_all_checks_pass": bool(
                boot_val.get("all_checks_pass")),
        },
        "gates": gates,
        "gate_details": details,
        "phase2_gate_names_protocol": phase2_names,
        "phase1_gate_names_protocol": p1_names,
        "phase1_gate_source": {
            "stored": {g: bool(p1_gates.get(g)) for g in p1_names + ["P1-ALL"]},
            "recomputed_all": p1_recomputed,
        },
        "phase3": {
            "executed": False,
            "entry_allowed": phase3_entry,
            "scope_note": (
                "Phase 3 is gate logic only in this round; no NB variance-budget "
                "joint estimation, H2 re-validation, shared-state/independent-drift "
                "identifiability analysis, or real-panel joint drift fit is executed."
            ),
            "real_panel_joint_fit_authorized": False,
            "real_panel_joint_fit_executed": False,
        },
        "design_doc_erratum_note": (
            "docs/MAGI_HG_NUMERICAL_REFERENCE_CORE_V1_DESIGN.zh-CN.md section 3 "
            "says '十一项' in the P2-ALL line; the frozen protocol gates.phase2 "
            "lists 9 Phase 2 gates, and this module implements all 9. The '十一项' "
            "text is a typo and was not edited because the design doc is frozen."
        ),
        "scope_note": (
            "All Phase 2 gates are new-protocol gate results. Old P0-M per-item "
            "FAILs and old artifacts remain read-only and unchanged. P2-MAXT=true "
            "only means the old observed max|z| is not rejected against the new "
            "parametric joint null bootstrap; it cannot overturn the old per-item "
            "FAIL or infer that old per-item gates pass. UCLA034 diagnostics are "
            "same-mouse different-endpoint/dimension diagnostics, not independent "
            "cohort replication. sim_d2 I3 remains reference-only."
        ),
        "promotion_note": "promotion remains none; scored remains false.",
    })
    doc["all_finite"] = bool(N.all_finite(
        {k: v for k, v in doc.items() if k != "all_finite"}))
    N.require_top_level(doc)
    N.write_json(SCORE_PATH, doc)
    print(f"[gates] wrote {SCORE_PATH} gates={gates} "
          f"all_finite={doc['all_finite']} elapsed={time.time() - t0:.2f}s",
          flush=True)
    return 0


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _recompute_stored_gates(doc: dict, proto: dict) -> dict:
    gd = doc.get("gate_details", {})
    out = {}
    # emit
    de = gd.get("P2-EMIT-REF", {})
    ok = bool(de.get("ok"))
    for fam in ("poisson", "nb"):
        f = de.get(fam, {})
        ok = ok and bool(f.get("ok")) and bool(f.get("count_ok", True))
        ok = ok and float(f.get("n_points", -1)) == float(f.get("expected_n_points", -2))
        for key in ("max_abs_err", "max_scale_rel"):
            vals = f.get(key, {})
            ok = ok and all(math.isfinite(float(v)) for v in vals.values())
        tol = proto["phase1"]["emit_tolerances"]
        ok = ok and max(f.get("max_abs_err", {}).values()) <= tol["abs"]
        ok = ok and max(f.get("max_scale_rel", {}).values()) <= tol["scale_rel"]
    out["P2-EMIT-REF"] = bool(ok)
    # quad
    dq = gd.get("P2-QUAD-REF", {})
    ok = bool(dq.get("ok")) and bool(dq.get("predictive", {}).get("ok")) \
        and bool(dq.get("moments", {}).get("ok"))
    pt = proto["phase1"]["predictive_tolerances"]
    for c in dq.get("predictive", {}).get("cases", {}).values():
        ok = ok and bool(c.get("ok")) and c.get("n_records") == 6
        ok = ok and max(c.get("max_abs_err", {}).values()) <= pt["abs"]
        ok = ok and max(c.get("max_scale_rel", {}).values()) <= pt["scale_rel"]
    mt1 = proto["phase1"]["moments_tolerances_d1"]
    mt2 = proto["phase1"]["moments_tolerances_d2"]
    for key, c in dq.get("moments", {}).get("cases", {}).items():
        tol = mt1 if key.startswith("d1:") else mt2
        ok = ok and bool(c.get("ok")) and c.get("n_records") == 2
        ok = ok and max(c.get("max_abs_err", {}).values()) <= tol["abs"]
        ok = ok and max(c.get("max_scale_rel", {}).values()) <= tol["scale_rel"]
    out["P2-QUAD-REF"] = bool(ok)
    # resid
    dr = gd.get("P2-RESID-MOM", {})
    p2 = proto["phase2"]
    ok = bool(dr.get("ok")) and bool(dr.get("not_total_variance_comparison"))
    for model in ("E1", "E3"):
        c = dr.get("cases", {}).get(model, {})
        ok = ok and bool(c.get("ok"))
        ok = ok and int(c.get("n_per_bin", -1)) == int(p2["resid_moment_n"])
        ok = ok and int(c.get("bins", -1)) == int(p2["resid_moment_bins"])
        for neu in c.get("neurons", []):
            ok = ok and bool(neu.get("ok"))
            ok = ok and len(neu.get("bins", [])) == int(p2["resid_moment_bins"])
            for br in neu.get("bins", []):
                ok = ok and bool(br.get("ok"))
                ok = ok and abs(float(br.get("mean_z", 1e99))) <= p2["resid_moment_z_tol"]
                ok = ok and abs(float(br.get("var_ratio", 0.0)) - 1.0) <= p2["resid_moment_var_ratio_tol"]
                ok = ok and abs(float(br.get("var_z", 1e99))) <= p2["resid_moment_z_tol"]
                ok = ok and int(br.get("n", -1)) == int(p2["resid_moment_n"])
    out["P2-RESID-MOM"] = bool(ok)
    # reliability
    dl = gd.get("P2-RELIABILITY", {})
    ok = bool(dl.get("ok"))
    for model in ("E1", "E3"):
        c = dl.get("cases", {}).get(model, {})
        ok = ok and bool(c.get("ok")) and int(c.get("n_per_neuron", -1)) == int(p2["reliability_n"])
        ok = ok and int(c.get("bins", -1)) == int(p2["reliability_bins"])
        for neu in c.get("neurons", []):
            ok = ok and bool(neu.get("ok"))
            ok = ok and float(neu.get("bin_max_abs_freq_diff", 1e9)) <= p2["reliability_abs_tol"]
            ok = ok and float(neu.get("bin_max_abs_z", 1e9)) <= p2["reliability_z_tol"]
    out["P2-RELIABILITY"] = bool(ok)
    # prob score
    dp = gd.get("P2-PROB-SCORE", {})
    ok = bool(dp.get("ok"))
    for model in ("E1", "E3"):
        c = dp.get("cases", {}).get(model, {})
        ok = ok and bool(c.get("ok")) and bool(c.get("score_finite"))
        y = np.asarray(c.get("holdout_y", []), dtype=np.float64)
        ok = ok and y.size > 0 and bool(np.all(np.isfinite(y)))
        cal = c.get("pit_calibration", {}).get("final", {})
        ok = ok and bool(cal.get("ok"))
        ok = ok and int(cal.get("n_per_neuron", -1)) == int(p2["prob_score_n"])
        for neu in cal.get("neurons", []):
            ok = ok and float(neu.get("max_abs_pit_cdf_diff", 1e9)) <= p2["prob_score_reliability_abs_tol"]
            ok = ok and float(neu.get("bin_max_abs_freq_diff", 1e9)) <= p2["prob_score_reliability_abs_tol"]
    out["P2-PROB-SCORE"] = bool(ok)
    # maxt
    dm = gd.get("P2-MAXT", {})
    ok = bool(dm.get("ok")) and bool(dm.get("recomputed_gate"))
    ok = ok and int(dm.get("B", -1)) == int(proto["p0m_bootstrap"]["B"])
    ok = ok and abs(float(dm.get("T_obs", -1)) - proto["p0m_bootstrap"]["observed_T_max"]) <= 1e-15
    p_val = (1.0 + int(dm.get("count_ge_observed", -999))) / (int(dm.get("B", 0)) + 1.0)
    ok = ok and abs(p_val - float(dm.get("p_value", -2))) <= 1e-15
    ok = ok and (bool(doc.get("gates", {}).get("P2-MAXT")) == bool(dm.get("recomputed_gate")))
    out["P2-MAXT"] = bool(ok)
    # directional
    dd = gd.get("P2-DIRECTIONAL", {})
    ok = bool(dd.get("ok"))
    for name in ("E1_d1_T6_n2", "E3_d1_T6_n2", "E1_d2_T4_n2", "E3_d2_T4_n2"):
        c = dd.get("small_cases", {}).get(name, {})
        ok = ok and bool(c.get("ok"))
        ok = ok and float(c.get("gz_inf", 1e9)) <= 1e-8
        ok = ok and float(c.get("fixedz_max_abs_diff", 1e9)) <= 1e-6
        ok = ok and float(c.get("profile_max_abs_diff", 1e9)) <= 2e-5
    for name in ("E1_d1_T6_n2", "E3_d1_T6_n2"):
        g = dd.get("gauge_tests", {}).get(name, {})
        ok = ok and bool(g.get("ok")) and int(g.get("n_directions", -1)) == 4
        ok = ok and float(g.get("mode_orig_gz_inf", 1e9)) <= 1e-8
        ok = ok and float(g.get("mode_white_gz_inf", 1e9)) <= 1e-8
        ok = ok and float(g.get("max_dF_ad_diff", 1e9)) <= 1e-6
        ok = ok and float(g.get("max_dF_fd_diff", 1e9)) <= 1e-5
    out["P2-DIRECTIONAL"] = bool(ok)
    # white locate
    dw = gd.get("P2-WHITEN-LOCATE", {})
    ok = bool(dw.get("ok")) and bool(dw.get("exact_white_F_ok"))
    ok = ok and bool(dw.get("old_p0n_sha_ok")) and bool(dw.get("old_p0n_recorded"))
    ok = ok and float(dw.get("F_exact_diff_abs", 1e9)) <= 1e-6
    ok = ok and float(dw.get("F_exact_diff_rel", 1e9)) <= 1e-9
    ok = ok and float(dw.get("mode_orig_gz_inf", 1e9)) <= 1e-8
    ok = ok and float(dw.get("mode_white_gz_inf", 1e9)) <= 1e-8
    out["P2-WHITEN-LOCATE"] = bool(ok)
    # i3
    di = gd.get("P2-I3-REFONLY", {})
    ok = bool(di.get("ok")) and di.get("reference_only") is True \
        and di.get("is_strict_optimization_truth") is False \
        and bool(di.get("sha_ok")) and di.get("strict_mode_converged") is False
    out["P2-I3-REFONLY"] = bool(ok)
    out["P2-ALL"] = bool(all(out[g] for g in proto["gates"]["phase2"]))
    return out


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
    if doc.get("schema") != N.SCHEMA + ".gates":
        problems.append("schema mismatch")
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
    # referenced artifacts/shas
    src = doc.get("source_artifacts", {})
    for key, path, val_key in (
        ("phase1_score", PHASE1_SCORE, "phase1_score_sha256"),
        ("phase1_validation", PHASE1_VALIDATION, "phase1_validation_sha256"),
        ("laplace_score", LAPLACE_SCORE, "laplace_score_sha256"),
        ("laplace_validation", LAPLACE_VALIDATION, "laplace_validation_sha256"),
        ("bootstrap_score", BOOT_SCORE, "bootstrap_score_sha256"),
        ("bootstrap_validation", BOOT_VALIDATION, "bootstrap_validation_sha256"),
    ):
        try:
            if src.get(val_key) != N.sha_file(path):
                problems.append(f"{key} sha mismatch")
        except FileNotFoundError:
            problems.append(f"{key} missing")
    for key, path in (("phase1_validation_all_checks_pass", PHASE1_VALIDATION),
                      ("laplace_validation_all_checks_pass", LAPLACE_VALIDATION),
                      ("bootstrap_validation_all_checks_pass", BOOT_VALIDATION)):
        try:
            if bool(N.load_json(path).get("all_checks_pass")) != bool(src.get(key)):
                problems.append(f"{key} mismatch")
            if not bool(src.get(key)):
                problems.append(f"{key} false")
        except Exception as exc:
            problems.append(f"{key} read error: {exc}")
    # independently recompute gates from source files
    try:
        p1 = N.load_json(PHASE1_SCORE)
        lap = N.load_json(LAPLACE_SCORE)
        boot = N.load_json(BOOT_SCORE)
        e_ok, _ = _gate_emit_ref(proto, p1)
        q_ok, _ = _gate_quad_ref(proto, p1)
        m_ok, _ = _gate_maxt(proto, boot)
        dir_ok, _ = _gate_directional(proto, lap)
        w_ok, _ = _gate_whiten_locate(proto, lap)
        i3_ok, _ = _gate_i3_refonly(proto, lap)
        source_gates = {
            "P2-EMIT-REF": bool(e_ok),
            "P2-QUAD-REF": bool(q_ok),
            "P2-MAXT": bool(m_ok),
            "P2-DIRECTIONAL": bool(dir_ok),
            "P2-WHITEN-LOCATE": bool(w_ok),
            "P2-I3-REFONLY": bool(i3_ok),
        }
    except Exception as exc:
        problems.append(f"source gate recompute error: {exc}")
        source_gates = {}
    stored_detail_gates = _recompute_stored_gates(doc, proto)
    expected_gates = {}
    for g in proto["gates"]["phase2"]:
        if g in source_gates:
            expected_gates[g] = bool(source_gates[g])
        else:
            expected_gates[g] = bool(stored_detail_gates[g])
        if g in source_gates and bool(stored_detail_gates[g]) != bool(source_gates[g]):
            problems.append(f"stored detail gate {g} mismatch source")
    expected_gates["P2-ALL"] = bool(all(expected_gates[g]
                                         for g in proto["gates"]["phase2"]))
    p1_gates = p1.get("gates", {}) if 'p1' in locals() else {}
    p1_names = proto["gates"]["phase1"]
    p1_re = bool(all(bool(p1_gates.get(g)) for g in p1_names))
    expected_gates["P1-ALL"] = bool(p1_gates.get("P1-ALL")) and p1_re
    expected_gates["phase3_entry_allowed"] = bool(
        expected_gates["P1-ALL"] and expected_gates["P2-ALL"])
    stored_gates = doc.get("gates", {})
    for g, v in expected_gates.items():
        if bool(stored_gates.get(g)) != bool(v):
            problems.append(f"gate {g} stored={stored_gates.get(g)} recomputed={v}")
    p3 = doc.get("phase3", {})
    if p3.get("executed") is not False:
        problems.append("phase3.executed is not false")
    if p3.get("entry_allowed") != expected_gates["phase3_entry_allowed"]:
        problems.append("phase3.entry_allowed mismatch")
    if p3.get("real_panel_joint_fit_authorized") is not False:
        problems.append("phase3 real_panel_joint_fit_authorized not false")
    if p3.get("real_panel_joint_fit_executed") is not False:
        problems.append("phase3 real_panel_joint_fit_executed not false")
    val = _top_common(proto_sha, design_sha, fchecks)
    val.update({
        "schema": N.SCHEMA + ".gates.validation",
        "score_path": SCORE_PATH,
        "score_sha256": N.sha_file(SCORE_PATH),
        "recomputed_gates": expected_gates,
        "stored_gates": {k: bool(v) for k, v in stored_gates.items()},
        "source_recomputed_gates": source_gates,
        "stored_detail_recomputed_gates": stored_detail_gates,
        "problems": problems,
        "all_checks_pass": bool(len(problems) == 0),
    })
    val["all_finite"] = bool(N.all_finite(
        {k: v for k, v in val.items() if k != "all_finite"}))
    N.require_top_level(val)
    N.write_json(VALIDATION_PATH, val)
    print(f"[gates] validation all_checks_pass={val['all_checks_pass']} "
          f"problems={len(problems)}", flush=True)
    return 0 if val["all_checks_pass"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "validate"])
    args = ap.parse_args(argv)
    if args.cmd == "run":
        return run()
    return validate()


if __name__ == "__main__":
    sys.exit(main())
