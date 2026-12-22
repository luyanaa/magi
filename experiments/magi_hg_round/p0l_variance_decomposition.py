"""P0-L: variance definition audit and H-VAR-ABS decomposition (new files only).

Reproduces read-only P0-H variance metrics exactly, audits stable Gauss-Hermite
convergence, computes analytic joint covariance / multi-lag autocovariance and
the total-variance decomposition identity.  No model is refit; old P0-H verdicts
and thresholds are preserved unchanged.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
from scipy.special import betainc, gammaincc, gammaln, logsumexp

from experiments.magi_hg_round import p0klmnop_common as K
from experiments.magi_hg_round import p0defg_common as C
from experiments.magi_hg_round import p0e_emission_ablation as E

SCHEMA_CELL = "magi_hg.p0l.cell.v1"
SCHEMA_SCORE = "magi_hg.p0l.score.v1"
SCHEMA_VALIDATION = "magi_hg.p0l.validation.v1"
CELL_DIR = "results/magi_hg/p0l_variance_decomposition_cells"
SCORE_PATH = "results/magi_hg/p0l_variance_decomposition_score.json"
VALIDATION_PATH = "results/magi_hg/p0l_variance_decomposition_validation.json"


def _utc_now() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _base_doc(schema: str) -> dict:
    return {
        "schema": schema,
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "scope_note": (
            "Exploratory definition audit; scored=false, promotion=none. "
            "Same 6 animals, different endpoint/dimension comparison, not independent replication. "
            "P0-L refits no model; old P0-H FAIL and thresholds are preserved unchanged; "
            "real 6-mouse joint drift fit remains on HOLD."
        ),
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
    }


def _cell_path(animal: str) -> str:
    return f"{CELL_DIR}/{animal}_p0l_variance_decomposition_cell.json"


def _params_np(arm: dict) -> dict:
    p = {}
    for k in ("A", "Q", "mu0", "V0", "C", "b"):
        p[k] = np.asarray(arm["params"][k], dtype=np.float64)
    if arm["params"].get("r") is not None:
        p["r"] = np.asarray(arm["params"]["r"], dtype=np.float64)
    return p


def _rel_max(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))


def _rel_frob(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-12))


def _old_variance_metrics(pred: dict) -> dict:
    """Exact copy of old p0h _compute_variance_metrics formulas."""
    sc_all = pred["scopes"]["all"]
    cond_abs_p_list = []
    emp_vars = []
    for p in K.PROBES:
        by_probe = pred["by_probe"][str(int(p))]
        emp_vars.append(float(by_probe["emp_var_all"]))
        cond_abs_p_list.append(float(by_probe["cond_var_abs_err_all"]))
    emp_vars = np.asarray(emp_vars, dtype=np.float64)
    cond_abs_p = np.asarray(cond_abs_p_list, dtype=np.float64)
    emp_var_mean = float(np.mean(emp_vars))
    nmae = float(sc_all["cond_var_abs_err"]) / max(emp_var_mean, 1.0)
    denom = np.maximum(emp_vars, max(0.05 * emp_var_mean, 0.05))
    rel_floor = float(np.mean(cond_abs_p / denom))
    rel_by_probe_old = [float(pred["by_probe"][str(int(p))]["cond_var_rel_err_all"])
                        for p in K.PROBES]
    return {
        "cond_var_abs_err_all_scope": float(sc_all["cond_var_abs_err"]),
        "cond_var_rel_err_all_scope_old": float(sc_all["cond_var_rel_err"]),
        "cond_var_nmae": nmae,
        "cond_var_rel_floor": rel_floor,
        "cond_var_rel_floor_by_probe": [float(x) for x in (cond_abs_p / denom)],
        "cond_var_rel_err_by_probe_old": rel_by_probe_old,
        "emp_var_by_probe": [float(x) for x in emp_vars],
        "emp_var_mean": emp_var_mean,
        "rel_floor_denom_by_probe": [float(x) for x in denom],
    }


def _numeric_max_diff(a, b) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        m = 0.0
        for k in a:
            if k in b:
                m = max(m, _numeric_max_diff(a[k], b[k]))
        return m
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return float("inf")
        return max([_numeric_max_diff(x, y) for x, y in zip(a, b)] or [0.0])
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    return 0.0


def _stable_pit_metrics(eta_pred, v_pred, obs_future, model, r_vec, pit_u,
                        order: int = 256) -> dict:
    link, family = C.model_link_family(model)
    O, H, n = eta_pred.shape
    eta_flat = np.asarray(eta_pred, dtype=np.float64).reshape(-1)
    v_flat = np.maximum(np.asarray(v_pred, dtype=np.float64).reshape(-1), 0.0)
    y_flat = np.asarray(obs_future, dtype=np.float64).reshape(-1)
    u_idx = np.tile(np.arange(n, dtype=np.int64), O * H)
    z, w = K.stable_gh_nodes(order)
    eta_nodes = eta_flat[:, None] + np.sqrt(v_flat)[:, None] * z[None, :]
    e = eta_nodes if link == "softplus" else np.clip(eta_nodes, -C.ETA_CLIP, C.ETA_CLIP)
    g, logg, _, _ = C.link_eval(e, link, K.LMAX)
    lam = np.maximum(K.DT * g, 1e-300)
    logw = np.log(np.maximum(w, 1e-300))
    if family == "poisson":
        logpmf = y_flat[:, None] * np.log(lam) - lam - gammaln(y_flat[:, None] + 1.0)
        cdf_prev_nodes = np.where(y_flat[:, None] >= 1.0,
                                  gammaincc(y_flat[:, None], lam), 0.0)
    else:
        r_nodes = np.asarray(r_vec, dtype=np.float64)[u_idx][:, None]
        logpmf = (
            gammaln(y_flat[:, None] + r_nodes) - gammaln(r_nodes)
            - gammaln(y_flat[:, None] + 1.0)
            + r_nodes * np.log(r_nodes)
            + y_flat[:, None] * (math.log(K.DT) + logg - np.log(r_nodes + lam))
            - r_nodes * np.log(r_nodes + lam)
        )
        p_nodes = lam / (r_nodes + lam)
        cdf_prev_nodes = np.where(
            y_flat[:, None] >= 1.0,
            betainc(r_nodes, y_flat[:, None], 1.0 - p_nodes), 0.0)
    logp_mix = logsumexp(logpmf + logw[None, :], axis=1)
    logp_mix = np.minimum(logp_mix, 0.0)
    log_floor = math.log(C.NLL_FLOOR)
    pmf_obs = np.exp(np.maximum(logp_mix, log_floor))
    F_prev = np.sum(w[None, :] * cdf_prev_nodes, axis=1)
    pit = np.clip(F_prev + np.asarray(pit_u, dtype=np.float64).reshape(-1) * pmf_obs,
                  0.0, 1.0)
    pit_3 = pit.reshape(O, H, n)
    ks_h = np.array([[_ks_uniform(pit_3[:, hi, ui]) for ui in range(n)]
                     for hi in range(H)])
    nll_3 = (-np.maximum(logp_mix, log_floor)).reshape(O, H, n)
    return {
        "order": int(order),
        "pit_mean": float(np.mean(pit_3)),
        "pit_var": float(np.mean(np.var(pit_3, axis=0, ddof=0))),
        "pit_ks": float(np.mean(ks_h)),
        "nll": float(np.mean(nll_3)),
    }


def _ks_uniform(u: np.ndarray) -> float:
    x = np.sort(np.asarray(u, dtype=np.float64).reshape(-1))
    m = x.size
    if m == 0:
        return 0.0
    i = np.arange(1, m + 1, dtype=np.float64)
    d_plus = float(np.max(i / m - x))
    d_minus = float(np.max(x - (i - 1.0) / m))
    return max(d_plus, d_minus)


def _pair_cov_matrix(params: dict, model: str, h: int, order: int = 32) -> dict:
    A = np.asarray(params["A"], dtype=np.float64)
    Cmat = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    link, family = C.model_link_family(model)
    Pinf = K.stationary_geometry(params)["Pinf"]
    v = np.maximum(np.einsum("ui,ij,uj->u", Cmat, Pinf, Cmat, optimize=True), 0.0)
    Ah = np.linalg.matrix_power(A, h)
    B = Cmat @ Pinf @ Ah.T @ Cmat.T
    denom = np.sqrt(np.maximum(np.outer(v, v), 1e-300))
    rho = B / denom
    rho_max = float(np.max(np.abs(rho)))
    rho_clipped = np.clip(rho, -1.0, 1.0)
    z, w = K.stable_gh_nodes(order)
    Z1, Z2 = np.meshgrid(z, z, indexing="ij")
    W = np.outer(w, w)
    Z1f = Z1.reshape(-1)
    Z2f = Z2.reshape(-1)
    Wf = W.reshape(-1)
    n = Cmat.shape[0]
    r_vec = params.get("r")
    cov = np.zeros((n, n), dtype=np.float64)
    means = np.zeros(n, dtype=np.float64)
    for u in range(n):
        sd_u = math.sqrt(max(v[u], 0.0))
        eta1 = b[u] + sd_u * Z1f
        e1 = eta1 if link == "softplus" else np.clip(eta1, -C.ETA_CLIP, C.ETA_CLIP)
        g1, _, _, _ = C.link_eval(e1, link, K.LMAX)
        lam1 = K.DT * g1
        means[u] = float(np.sum(Wf * lam1))
    for u in range(n):
        sd_u = math.sqrt(max(v[u], 0.0))
        for vv in range(n):
            rr = float(rho_clipped[u, vv])
            sd_v = math.sqrt(max(v[vv], 0.0))
            s_rem = rr * Z1f + math.sqrt(max(1.0 - rr * rr, 0.0)) * Z2f
            eta1 = b[u] + sd_u * Z1f
            eta2 = b[vv] + sd_v * s_rem
            e1 = eta1 if link == "softplus" else np.clip(eta1, -C.ETA_CLIP, C.ETA_CLIP)
            e2 = eta2 if link == "softplus" else np.clip(eta2, -C.ETA_CLIP, C.ETA_CLIP)
            g1, _, _, _ = C.link_eval(e1, link, K.LMAX)
            g2, _, _, _ = C.link_eval(e2, link, K.LMAX)
            lam1 = K.DT * g1
            lam2 = K.DT * g2
            c = float(np.sum(Wf * lam1 * lam2) - means[u] * means[vv])
            if h == 0 and u == vv:
                if family == "poisson":
                    ev = lam1
                else:
                    rv = float(r_vec[u])
                    ev = lam1 + (lam1 ** 2) / rv
                c += float(np.sum(Wf * ev))
            cov[u, vv] = c
    return {
        "cov": cov,
        "rho": rho,
        "rho_max_abs": rho_max,
        "rho_abs_ok": bool(rho_max <= 1.0 + 1e-8),
        "order": int(order),
    }


def _simulate_long(params: dict, model: str, animal: str, arm: str,
                   steps: int, seed_prefix: str) -> np.ndarray:
    A = np.asarray(params["A"], dtype=np.float64)
    Q = K.sym_floor(params["Q"], 1e-12)
    Cmat = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    link, family = C.model_link_family(model)
    Pinf = K.sym_floor(K.stationary_geometry(params)["Pinf"], 1e-12)
    Lp = np.linalg.cholesky(Pinf)
    Lq = np.linalg.cholesky(Q)
    rng = np.random.default_rng(K.seed_for(seed_prefix, animal, arm))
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
    n_units = lam.shape[1]
    if family == "poisson":
        return rng.poisson(lam).astype(np.int64)
    r_vec = np.asarray(params["r"], dtype=np.float64)
    out = np.empty_like(lam, dtype=np.int64)
    for u in range(n_units):
        rate = rng.gamma(shape=r_vec[u], scale=lam[:, u] / r_vec[u])
        out[:, u] = rng.poisson(np.clip(rate, 0.0, 1e7))
    return out


def _stable_predictive_summary(eta_pred, v_pred, obs, model, r_vec,
                               order: int = 256) -> dict:
    link, family = C.model_link_family(model)
    O, H, n = eta_pred.shape
    em = np.asarray(eta_pred, dtype=np.float64).reshape(-1)
    vl = np.maximum(np.asarray(v_pred, dtype=np.float64).reshape(-1), 0.0)
    y = np.asarray(obs, dtype=np.float64).reshape(-1)
    u_idx = np.tile(np.arange(n, dtype=np.int64), O * H)
    z, w = K.stable_gh_nodes(order)
    eta_nodes = em[:, None] + np.sqrt(vl)[:, None] * z[None, :]
    e = eta_nodes if link == "softplus" else np.clip(eta_nodes, -C.ETA_CLIP, C.ETA_CLIP)
    g, logg, _, _ = C.link_eval(e, link, K.LMAX)
    lam = np.maximum(K.DT * g, 1e-300)
    logw = np.log(np.maximum(w, 1e-300))
    if family == "poisson":
        logpmf = y[:, None] * np.log(lam) - lam - gammaln(y[:, None] + 1.0)
        var_node = lam
    else:
        r_nodes = np.asarray(r_vec, dtype=np.float64)[u_idx][:, None]
        logpmf = (
            gammaln(y[:, None] + r_nodes) - gammaln(r_nodes)
            - gammaln(y[:, None] + 1.0)
            + r_nodes * np.log(r_nodes)
            + y[:, None] * (math.log(K.DT) + logg - np.log(r_nodes + lam))
            - r_nodes * np.log(r_nodes + lam)
        )
        var_node = lam + (lam ** 2) / r_nodes
    logp_mix = np.minimum(logsumexp(logpmf + logw[None, :], axis=1), 0.0)
    nll = -np.maximum(logp_mix, math.log(C.NLL_FLOOR))
    mean_mix = np.sum(w[None, :] * lam, axis=1)
    var_mix = np.sum(w[None, :] * (var_node + (lam - mean_mix[:, None]) ** 2), axis=1)
    mean_3 = mean_mix.reshape(O, H, n)
    var_3 = var_mix.reshape(O, H, n)
    obs_3 = np.asarray(obs, dtype=np.float64)
    emp_mean = np.mean(obs_3, axis=0)
    emp_var = np.var(obs_3, axis=0, ddof=1)
    cond_mean_mean = np.mean(mean_3, axis=0)
    cond_var_mean = np.mean(var_3, axis=0)
    return {
        "order": int(order),
        "nll": float(np.mean(nll)),
        "cond_mean_abs_err": float(np.mean(np.abs(cond_mean_mean - emp_mean))),
        "cond_mean_rel_err": float(np.mean(np.abs(cond_mean_mean - emp_mean)
                                           / np.maximum(np.abs(emp_mean), 1e-12))),
        "cond_var_abs_err": float(np.mean(np.abs(cond_var_mean - emp_var))),
        "cond_var_rel_err": float(np.mean(np.abs(cond_var_mean - emp_var)
                                          / np.maximum(np.abs(emp_var), 1e-12))),
    }


def _build_cell(proto: dict, animal: str, p0h: dict | None = None) -> dict:
    p0l = proto["p0l"]
    arms = list(p0l["arms"])
    orders = [int(x) for x in p0l["gh_order_grid"]]
    ref_order = max(orders)
    repro_tol = float(p0l["repro_diff_tol"])
    stat_gh_tol = float(p0l["gh_stationary_rel_tol"])
    pred_gh_tol = float(p0l["gh_predictive_rel_tol"])
    identity_tol = float(p0l["identity_tol"])
    long_steps = int(p0l["long_steps"])
    long_prefix = str(p0l["long_seed_prefix"])
    lags = [int(x) for x in p0l["lags"]]
    pair_order = int(p0l["pair_gh_order"])

    proto_info = K.sha_check_protocol(proto)
    p0h_path = K.old_p0h_cell_path(animal)
    if not (K.ROOT / p0h_path).is_file():
        raise RuntimeError(f"missing P0-H cell {p0h_path}")
    p0h_sha = K.sha_file(p0h_path)
    if p0h is None:
        p0h = K.load_json(p0h_path)
    counts = K.load_animal_counts(animal)
    Yprobes = counts["Yprobes"]
    Yfit = counts["Yfit"]
    dc = p0h.get("data_checks", {})
    yprobes_sha = K.array_sha_float64(Yprobes)
    yfit_sha = K.array_sha_float64(Yfit)
    yprobes_match = bool(yprobes_sha == dc.get("Yprobes_sha256"))
    yfit_match = bool(yfit_sha == dc.get("Yfit_sha256"))
    data_checks = {
        "p0h_cell_path": p0h_path,
        "p0h_cell_sha256": p0h_sha,
        "p0h_scored": p0h.get("scored"),
        "p0h_promotion": p0h.get("promotion"),
        "p0h_all_finite": K.all_finite(p0h),
        "p0h_checks": p0h.get("checks", {}),
        "yprobes_sha256": yprobes_sha,
        "yprobes_sha_match_p0h": yprobes_match,
        "yfit_sha256": yfit_sha,
        "yfit_sha_match_p0h": yfit_match,
        "arms_present": bool(all(a in p0h.get("arms", {}) for a in arms)),
        "n_origins": len(K.ORIGINS),
        "horizon": K.HORIZON,
        "probe_count": len(K.PROBES),
        "old_archive_sha_check_ok": bool(proto_info["ok"]),
    }

    ms = None
    obs_future = np.stack([Yprobes[r0:r0 + K.HORIZON] for r0 in K.ORIGINS], axis=0)
    pit_u = E._pit_uniforms(animal)
    arm_records = {}
    repro_diff_max = 0.0
    cond_repro_diff_max = 0.0
    identity_total_resid_norm_max = 0.0
    identity_stat_resid_norm_max = 0.0
    identity_cond_resid_norm_max = 0.0
    diag_computable = True
    finite_ok = True

    for a in arms:
        if a not in p0h.get("arms", {}):
            continue
        arm = p0h["arms"][a]
        model = str(arm["model"])
        params = _params_np(arm)
        r_vec = params.get("r") if model == "E3" else None

        # --- exact old reproduction via read-only module ---
        ms, Ps, finfo = E._filter_laplace_general(
            Yprobes, params, model, K.DT, n_steps=max(K.ORIGINS),
            lmax=K.LMAX, max_newton=25, tol=1e-8)
        eta_pred, v_pred = E._forecast_general(ms, Ps, params, model)
        old_pred = E._mixture_predictive(
            eta_pred, v_pred, obs_future, model, K.DT, K.LMAX, r_vec, pit_u)
        old_vm = _old_variance_metrics(old_pred)
        archived_vm = arm.get("variance_metrics", {})
        vm_diff = _numeric_max_diff(old_vm, archived_vm)
        archived_pred_all = arm.get("predictive", {}).get("scopes", {}).get("all", {})
        old_pred_all = old_pred["scopes"]["all"]
        pred_all_diff = _numeric_max_diff(old_pred_all, archived_pred_all)
        archived_by_probe = arm.get("predictive", {}).get("by_probe", {})
        bp_diff = 0.0
        for p in K.PROBES:
            bp_diff = max(bp_diff, _numeric_max_diff(old_pred["by_probe"][str(int(p))],
                                                     archived_by_probe.get(str(int(p)), {})))
        repro_diff_max = max(repro_diff_max, vm_diff, pred_all_diff)
        cond_repro_diff_max = max(cond_repro_diff_max,
                                  float(np.max(np.abs(
                                      np.asarray(old_vm["cond_var_abs_err_all_scope"])
                                      - np.asarray(archived_vm.get("cond_var_abs_err_all_scope", np.nan))))))

        # --- stable GH stationary and predictive convergence ---
        stat_moments = {}
        for order in orders:
            stat_moments[order] = K.stationary_moments_stable(params, model, order=order)
        stat_mean_steps = {}
        stat_var_steps = {}
        for i in range(len(orders) - 1):
            o0, o1 = orders[i], orders[i + 1]
            stat_mean_steps[f"{o0}_{o1}"] = _rel_max(
                stat_moments[o0]["mean"], stat_moments[o1]["mean"])
            stat_var_steps[f"{o0}_{o1}"] = _rel_max(
                stat_moments[o0]["var"], stat_moments[o1]["var"])
        stat_ref = stat_moments[ref_order]
        stat_prev = stat_moments[orders[-2]] if len(orders) >= 2 else stat_ref
        stat_mean_conv = float(stat_mean_steps.get(f"{orders[-2]}_{orders[-1]}", 0.0))
        stat_var_conv = float(stat_var_steps.get(f"{orders[-2]}_{orders[-1]}", 0.0))
        stat_ok = bool(stat_mean_conv <= stat_gh_tol and stat_var_conv <= stat_gh_tol)

        pred_mean_steps = {}
        pred_var_steps = {}
        pmom = {}
        for order in orders:
            mm = K.mixture_moments_stable(eta_pred, v_pred, model, order=order,
                                           r_vec=r_vec)
            pmom[order] = mm
        for i in range(len(orders) - 1):
            o0, o1 = orders[i], orders[i + 1]
            pred_mean_steps[f"{o0}_{o1}"] = _rel_max(pmom[o0]["mean"], pmom[o1]["mean"])
            pred_var_steps[f"{o0}_{o1}"] = _rel_max(pmom[o0]["var"], pmom[o1]["var"])
        pred_ref = pmom[ref_order]
        pred_mean_conv = float(pred_mean_steps.get(f"{orders[-2]}_{orders[-1]}", 0.0))
        pred_var_conv = float(pred_var_steps.get(f"{orders[-2]}_{orders[-1]}", 0.0))
        pred_ok = bool(pred_mean_conv <= pred_gh_tol and pred_var_conv <= pred_gh_tol)

        # conditional distribution moments by horizon
        cond_mean_3 = pred_ref["mean"].reshape(len(K.ORIGINS), K.HORIZON, len(K.PROBES))
        cond_var_3 = pred_ref["var"].reshape(len(K.ORIGINS), K.HORIZON, len(K.PROBES))
        cond_var_mean = np.mean(cond_var_3, axis=0)
        cond_mean_mean = np.mean(cond_mean_3, axis=0)
        var_mean_o = np.mean(cond_var_3, axis=1)  # (O, n)
        mu_mean_o = np.mean(cond_mean_3, axis=1)
        vtot_model = np.mean(var_mean_o + (mu_mean_o - np.mean(mu_mean_o, axis=0)) ** 2, axis=0)
        decomp_cond = np.mean(var_mean_o, axis=0) + np.var(mu_mean_o, axis=0, ddof=0)
        identity_cond_resid = np.max(np.abs(vtot_model - decomp_cond)
                                     / np.maximum(1.0, vtot_model))
        identity_cond_resid_norm_max = max(identity_cond_resid_norm_max,
                                           float(identity_cond_resid))
        # stationary total variance decomposition
        stat_v_emit = stat_ref["emit_var"]
        vstat = stat_ref["var"]
        stat_identity_resid = np.max(np.abs(vstat - (stat_v_emit + stat_ref["lam_var"]))
                                     / np.maximum(1.0, vstat))
        identity_stat_resid_norm_max = max(identity_stat_resid_norm_max,
                                           float(stat_identity_resid))

        # empirical pooled and per-horizon
        emp_var_h = np.var(obs_future, axis=0, ddof=1)  # (H, n)
        emp_mean_h = np.mean(obs_future, axis=0)
        pooled_emp_var = np.var(obs_future.reshape(-1, len(K.PROBES)), axis=0, ddof=1)
        pooled_emp_mean = np.mean(obs_future.reshape(-1, len(K.PROBES)), axis=0)
        total_var_emp = np.var(obs_future.reshape(-1, len(K.PROBES)), axis=0, ddof=0)
        cond_old_abs = np.asarray(old_vm["cond_var_abs_err_all_scope"])
        # old per-horizon cond error from old_pred scopes? reconstruct from by-horizon fields
        old_cond_var_mean = np.mean(old_pred["_arrays"]["var_3"], axis=0)
        stat_var_b = stat_ref["var"][None, :]
        cond_old_h = old_cond_var_mean
        terms = {
            "cond_vs_stationary": cond_old_h - stat_var_b,
            "stationary_vs_pooled": stat_var_b - pooled_emp_var[None, :],
            "pooled_vs_horizon_emp": pooled_emp_var[None, :] - emp_var_h,
        }
        decomp_err = cond_old_h - emp_var_h
        reconstruct = sum(terms.values())
        decomp_identity_resid = float(np.max(np.abs(decomp_err - reconstruct)))
        term_mean_abs = {k: float(np.mean(np.abs(v))) for k, v in terms.items()}
        term_sum_abs = float(sum(term_mean_abs.values()))
        term_shares = ({k: (float(100.0 * v / term_sum_abs) if term_sum_abs > 0 else 0.0)
                        for k, v in term_mean_abs.items()})
        term_signed_mean = {k: float(np.mean(v)) for k, v in terms.items()}
        old_cond_vs_horizon = float(np.mean(np.abs(decomp_err)))
        cond_vs_pooled = float(np.mean(np.abs(cond_old_h - pooled_emp_var[None, :])))
        horizon_vs_pooled = float(np.mean(np.abs(emp_var_h - pooled_emp_var[None, :])))
        stat_vs_pooled = float(np.mean(np.abs(stat_var_b - pooled_emp_var[None, :])))
        stat_vs_pooled_rel = float(np.mean(
            np.abs(stat_var_b - pooled_emp_var[None, :])
            / np.maximum(np.abs(pooled_emp_var[None, :]), 1e-12)))
        cond_vs_pooled_rel = float(np.mean(
            np.abs(cond_old_h - pooled_emp_var[None, :])
            / np.maximum(np.abs(pooled_emp_var[None, :]), 1e-12)))
        vtot_emp_cond = float(np.mean(np.var(obs_future, axis=0, ddof=1)))
        total_var_decomp = (np.mean(np.var(obs_future, axis=0, ddof=0), axis=0)
                            + np.var(emp_mean_h, axis=0, ddof=0))
        total_var_identity_resid = float(np.max(
            np.abs(total_var_emp - total_var_decomp)
            / np.maximum(1.0, total_var_emp)))
        identity_total_resid_norm_max = max(identity_total_resid_norm_max,
                                            total_var_identity_resid)

        decomposition = {
            "old_cond_vs_horizon_emp": old_cond_vs_horizon,
            "cond_vs_pooled_emp": cond_vs_pooled,
            "cond_vs_pooled_emp_rel": cond_vs_pooled_rel,
            "horizon_emp_vs_pooled_emp": horizon_vs_pooled,
            "stationary_pred_vs_pooled_emp": stat_vs_pooled,
            "stationary_pred_vs_pooled_emp_rel": stat_vs_pooled_rel,
            "old_metric_decomp": {
                "terms": ["cond_vs_stationary", "stationary_vs_pooled",
                          "pooled_vs_horizon_emp"],
                "mean_abs": term_mean_abs,
                "signed_mean": term_signed_mean,
                "shares_pct_of_abs": term_shares,
                "sum_abs": term_sum_abs,
                "identity_residual_max_abs": decomp_identity_resid,
            },
            "identity": {
                "cond_decomp_max_abs_resid_norm": float(identity_cond_resid),
                "stationary_emit_plus_lam_max_abs_resid_norm": float(stat_identity_resid),
                "total_decomp_max_abs_resid_norm": total_var_identity_resid,
                "v_total_model_cond_plus_var_mean": [float(x) for x in vtot_model],
            },
            "per_horizon": {
                "emp_var": [[float(x) for x in row] for row in emp_var_h],
                "cond_var_old": [[float(x) for x in row] for row in old_cond_var_mean],
                "cond_var_stable": [[float(x) for x in row] for row in cond_var_mean],
                "cond_mean_stable": [[float(x) for x in row] for row in cond_mean_mean],
            },
            "pooled_emp_var": [float(x) for x in pooled_emp_var],
            "pooled_emp_mean": [float(x) for x in pooled_emp_mean],
            "stationary_var_ref": [float(x) for x in stat_ref["var"]],
            "stationary_mean_ref": [float(x) for x in stat_ref["mean"]],
            "stationary_emit_var_ref": [float(x) for x in stat_ref["emit_var"]],
            "stationary_lam_var_ref": [float(x) for x in stat_ref["lam_var"]],
            "emp_var_cond_abs_err_old": float(np.mean(np.abs(old_cond_var_mean - emp_var_h))),
            "cond_vs_pooled_abs_err_stable": float(np.mean(
                np.abs(cond_var_mean - pooled_emp_var[None, :]))),
        }

        # --- analytic joint covariance / autocovariance ---
        pair = {}
        pair_psd_ok = True
        pair_rho_ok = True
        for h in [0] + lags:
            pc = _pair_cov_matrix(params, model, h, order=pair_order)
            cov = pc["cov"]
            pair_rho_ok = pair_rho_ok and pc["rho_abs_ok"]
            psd = bool(np.min(np.linalg.eigvalsh(0.5 * (cov + cov.T))) >= -1e-8 * max(1.0, float(np.max(np.abs(cov)))))
            if h == 0:
                pair_psd_ok = psd
            pair[str(h)] = {
                "cov": [[float(x) for x in row] for row in cov],
                "rho": [[float(x) for x in row] for row in pc["rho"]],
                "rho_max_abs": pc["rho_max_abs"],
                "rho_abs_ok": pc["rho_abs_ok"],
                "psd_ok": psd,
            }

        # --- deterministic long trajectory comparison ---
        Ylong = _simulate_long(params, model, animal, a, long_steps, long_prefix)
        long_mean = np.mean(Ylong, axis=0)
        long_var = np.var(Ylong, axis=0, ddof=0)
        long_cov0 = np.cov(Ylong.T, bias=True)
        long_pair = {
            "mean_rel_err_max": _rel_max(long_mean, stat_ref["mean"]),
            "var_rel_err_max": _rel_max(long_var, stat_ref["var"]),
            "mean_abs_err_max": float(np.max(np.abs(long_mean - stat_ref["mean"]))),
            "var_abs_err_max": float(np.max(np.abs(long_var - stat_ref["var"]))),
            "cov0_fro_rel": _rel_frob(long_cov0, np.asarray(pair["0"]["cov"])),
            "lags": {},
        }
        yc = Ylong - long_mean
        for h in lags:
            emp_h = (yc[:-h].T @ yc[h:]) / (long_steps - h)
            ana_h = np.asarray(pair[str(h)]["cov"])
            long_pair["lags"][str(h)] = {
                "cov_fro_rel": _rel_frob(emp_h, ana_h),
                "cov_max_abs": float(np.max(np.abs(emp_h - ana_h))),
                "emp_cov_fro": float(np.linalg.norm(emp_h)),
                "analytic_cov_fro": float(np.linalg.norm(ana_h)),
            }

        # --- conditional reliability: old vs stable ---
        old_arr = old_pred["_arrays"]
        old_mean_3 = old_arr["mean_3"]
        old_var_3 = old_arr["var_3"]
        old_pit_3 = old_arr["pit_3"]
        old_nll_3 = old_arr["nll_3"]
        old_obs_3 = old_arr["obs_3"]
        old_emp_mean = np.mean(old_obs_3, axis=0)
        old_emp_var = np.var(old_obs_3, axis=0, ddof=1)
        old_cm_mean = np.mean(old_mean_3, axis=0)
        old_cv_mean = np.mean(old_var_3, axis=0)
        old_pit_ks = float(np.mean([[_ks_uniform(old_pit_3[:, hi_, ui_])
                                     for ui_ in range(len(K.PROBES))]
                                    for hi_ in range(K.HORIZON)]))
        old_reliability = {
            "cond_mean_abs_err": float(np.mean(np.abs(old_cm_mean - old_emp_mean))),
            "cond_mean_rel_err": float(np.mean(
                np.abs(old_cm_mean - old_emp_mean)
                / np.maximum(np.abs(old_emp_mean), 1e-12))),
            "nll": float(np.mean(old_nll_3)),
            "pit_mean": float(np.mean(old_pit_3)),
            "pit_var": float(np.mean(np.var(old_pit_3, axis=0, ddof=0))),
            "pit_ks": old_pit_ks,
        }
        stable_rel = _stable_predictive_summary(eta_pred, v_pred, obs_future,
                                                model, r_vec, order=256)
        stable_pit = _stable_pit_metrics(eta_pred, v_pred, obs_future, model,
                                         r_vec, pit_u, order=256)
        stable_rel.update({
            "pit_mean": stable_pit["pit_mean"],
            "pit_var": stable_pit["pit_var"],
            "pit_ks": stable_pit["pit_ks"],
        })
        old_new_diff = {
            "cond_mean_abs_err_diff": stable_rel["cond_mean_abs_err"] - old_reliability["cond_mean_abs_err"],
            "cond_mean_rel_err_diff": stable_rel["cond_mean_rel_err"] - old_reliability["cond_mean_rel_err"],
            "nll_diff": stable_rel["nll"] - old_reliability["nll"],
            "pit_mean_diff": stable_rel["pit_mean"] - old_reliability["pit_mean"],
            "pit_var_diff": stable_rel["pit_var"] - old_reliability["pit_var"],
            "pit_ks_diff": stable_rel["pit_ks"] - old_reliability["pit_ks"],
        }

        arm_records[a] = {
            "arm": a,
            "model": model,
            "filter_finite": bool(K.all_finite(finfo) if isinstance(finfo, dict) else True),
            "repro": {
                "variance_metrics_max_abs_diff": vm_diff,
                "predictive_scopes_all_max_abs_diff": pred_all_diff,
                "predictive_by_probe_max_abs_diff": bp_diff,
                "old_cond_var_abs_err_scopes_all": float(old_vm["cond_var_abs_err_all_scope"]),
                "archived_cond_var_abs_err_scopes_all": float(archived_vm.get("cond_var_abs_err_all_scope")),
                "repro_ok": bool(vm_diff <= repro_tol and pred_all_diff <= repro_tol and bp_diff <= repro_tol),
                "old_variance_metrics": K.json_safe(old_vm),
            },
            "gh": {
                "orders": orders,
                "stationary_mean_rel_by_step": stat_mean_steps,
                "stationary_var_rel_by_step": stat_var_steps,
                "stationary_mean_conv_last": stat_mean_conv,
                "stationary_var_conv_last": stat_var_conv,
                "predictive_mean_rel_by_step": pred_mean_steps,
                "predictive_var_rel_by_step": pred_var_steps,
                "predictive_mean_conv_last": pred_mean_conv,
                "predictive_var_conv_last": pred_var_conv,
                "stationary_gh_ok": stat_ok,
                "predictive_gh_ok": pred_ok,
                "stationary_ref_order": ref_order,
                "stationary_ref_mean": [float(x) for x in stat_ref["mean"]],
                "stationary_ref_var": [float(x) for x in stat_ref["var"]],
                "stationary_prev_mean": [float(x) for x in stat_prev["mean"]],
                "stationary_prev_var": [float(x) for x in stat_prev["var"]],
            },
            "decomposition": K.json_safe(decomposition),
            "pair_cov": K.json_safe(pair),
            "pair_psd_ok": pair_psd_ok,
            "pair_rho_ok": pair_rho_ok,
            "long_trajectory": K.json_safe(long_pair),
            "conditional_reliability": {
                "old": K.json_safe(old_reliability),
                "stable_order_256": K.json_safe(stable_rel),
                "old_minus_stable": K.json_safe(old_new_diff),
            },
        }
        if not K.all_finite(arm_records[a]):
            finite_ok = False
        if decomp_identity_resid > 1e-12:
            diag_computable = False

    # aggregate gates
    gh_stationary_ok = bool(arm_records and all(r["gh"]["stationary_gh_ok"] for r in arm_records.values()))
    gh_predictive_ok = bool(arm_records and all(r["gh"]["predictive_gh_ok"] for r in arm_records.values()))
    identity_ok = bool(
        identity_total_resid_norm_max <= identity_tol
        and identity_stat_resid_norm_max <= identity_tol
        and identity_cond_resid_norm_max <= identity_tol
        and cond_repro_diff_max <= repro_tol
    )
    repro_ok = bool(repro_diff_max <= repro_tol and len(arm_records) == len(arms))
    diag_ok = bool(
        len(arm_records) == len(arms)
        and diag_computable
        and all(r["long_trajectory"] is not None for r in arm_records.values())
        and all(bool(r["pair_psd_ok"]) and bool(r["pair_rho_ok"]) for r in arm_records.values())
    )
    data_ok = bool(
        proto_info["ok"]
        and yprobes_match
        and yfit_match
        and p0h.get("scored") is False
        and p0h.get("promotion") == "none"
        and p0h.get("all_finite") is True
        and all(a in p0h.get("arms", {}) for a in arms)
        and data_checks["p0h_checks"].get("protocol_ok", False) is True
    )
    gates = {
        "L-PROTO": bool(proto_info["ok"]),
        "L-DATA": data_ok,
        "L-GH": bool(gh_stationary_ok and gh_predictive_ok),
        "L-IDENTITY": identity_ok,
        "L-DIAG": diag_ok,
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"
    doc = _base_doc(SCHEMA_CELL)
    doc.update({
        "animal": animal,
        "protocol_path": str(K.PROTOCOL_PATH),
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_sha256": proto_info["design_sha256"],
        "protocol_checks": proto_info,
        "data_checks": K.json_safe(data_checks),
        "repro_diff_max": float(repro_diff_max),
        "cond_var_abs_err_repro_diff_max": float(cond_repro_diff_max),
        "identity_residual_norm_max": {
            "total": float(identity_total_resid_norm_max),
            "stationary": float(identity_stat_resid_norm_max),
            "conditional": float(identity_cond_resid_norm_max),
        },
        "arms": K.json_safe(arm_records),
        "gates": gates,
        "verdict": verdict,
        "all_finite": bool(finite_ok and K.all_finite(arm_records) and K.all_finite(gates)),
    })
    doc["verdict"] = "PASS" if all(doc["gates"].values()) else "FAIL"
    return doc


def _validate_cell_doc(doc: dict, proto: dict) -> dict:
    checks = {}
    checks["schema_ok"] = doc.get("schema") == SCHEMA_CELL
    checks["scored_false"] = doc.get("scored") is False
    checks["promotion_none"] = doc.get("promotion") == "none"
    checks["hold_fields"] = bool(
        doc.get("real_panel_joint_fit_authorized") is False
        and doc.get("real_panel_joint_fit_executed") is False)
    checks["all_finite"] = bool(K.all_finite(doc))
    p0l = proto["p0l"]
    arms = list(p0l["arms"])
    arm_recs = doc.get("arms", {})
    checks["arms_complete"] = bool(set(arms).issubset(arm_recs.keys()))
    repro_tol = float(p0l["repro_diff_tol"])
    repro_ok = bool(
        doc.get("repro_diff_max", float("inf")) <= repro_tol
        and doc.get("cond_var_abs_err_repro_diff_max", float("inf")) <= repro_tol
        and all(r.get("repro", {}).get("repro_ok") is True for r in arm_recs.values()))
    gh_ok = bool(arm_recs and all(
        r.get("gh", {}).get("stationary_gh_ok") is True
        and r.get("gh", {}).get("predictive_gh_ok") is True
        for r in arm_recs.values()))
    identity_ok = bool(
        doc.get("repro_diff_max", float("inf")) <= repro_tol
        and doc.get("cond_var_abs_err_repro_diff_max", float("inf")) <= repro_tol
        and max(doc.get("identity_residual_norm_max", {}).values(), default=float("inf")) <= float(p0l["identity_tol"]))
    diag_ok = bool(
        len(arm_recs) == len(arms)
        and all(r.get("long_trajectory") is not None
                and r.get("pair_psd_ok") is True
                and r.get("pair_rho_ok") is True
                for r in arm_recs.values()))
    dm = doc.get("data_checks", {})
    p0h_path = K.old_p0h_cell_path(doc.get("animal", ""))
    data_ok = bool(
        dm.get("yprobes_sha_match_p0h") is True
        and dm.get("yfit_sha_match_p0h") is True
        and dm.get("p0h_scored") is False
        and dm.get("p0h_promotion") == "none"
        and dm.get("p0h_all_finite") is True
        and dm.get("old_archive_sha_check_ok") is True
        and dm.get("arms_present") is True
        and (K.ROOT / p0h_path).is_file()
        and K.sha_file(p0h_path) == dm.get("p0h_cell_sha256")
    )
    gates = {
        "L-PROTO": doc.get("protocol_checks", {}).get("ok") is True,
        "L-DATA": data_ok,
        "L-GH": bool(gh_ok),
        "L-IDENTITY": identity_ok,
        "L-DIAG": diag_ok,
    }
    checks["gates_match"] = bool(gates == doc.get("gates"))
    checks["verdict_match"] = bool(doc.get("verdict") == ("PASS" if all(gates.values()) else "FAIL"))
    checks["all_checks_pass"] = bool(all(checks.values()))
    return {"checks": checks, "all_checks_pass": bool(all(checks.values())),
            "recomputed_gates": gates,
            "recomputed_verdict": "PASS" if all(gates.values()) else "FAIL"}


def cmd_check(proto: dict) -> None:
    info = K.sha_check_protocol(proto)
    print(json.dumps({"protocol_ok": info["ok"], "protocol_sha256": info["protocol_sha256"],
                      "design_sha256": info["design_sha256"],
                      "failed_checks": [k for k, v in info["checks"].items() if not v]},
                     indent=2))


def cmd_cell(proto: dict, animal: str) -> None:
    doc = _build_cell(proto, animal)
    out = K.ROOT / _cell_path(animal)
    K.write_json(out, doc)
    val = _validate_cell_doc(doc, proto)
    print(json.dumps({"animal": animal, "path": _cell_path(animal),
                      "verdict": doc["verdict"], "gates": doc["gates"],
                      "all_finite": doc["all_finite"],
                      "validation": val["all_checks_pass"]}, indent=2))


def cmd_cells(proto: dict) -> None:
    for animal in K.ANIMALS:
        cmd_cell(proto, animal)


def cmd_aggregate(proto: dict) -> None:
    proto_info = K.sha_check_protocol(proto)
    cells = {}
    for animal in K.ANIMALS:
        path = _cell_path(animal)
        if not (K.ROOT / path).is_file():
            raise RuntimeError(f"missing cell {path}")
        cell = K.load_json(path)
        cells[animal] = {"path": path, "sha256": K.sha_file(path),
                         "verdict": cell.get("verdict"), "gates": cell.get("gates"),
                         "all_finite": cell.get("all_finite"),
                         "repro_diff_max": cell.get("repro_diff_max"),
                         "identity_residual_norm_max": cell.get("identity_residual_norm_max")}
    all_cells = all(c["verdict"] == "PASS" for c in cells.values()) and len(cells) == len(K.ANIMALS)
    gate_keys = ["L-PROTO", "L-DATA", "L-GH", "L-IDENTITY", "L-DIAG"]
    score_gates = {g: bool(len(cells) == len(K.ANIMALS)
                           and all(c["gates"].get(g) is True for c in cells.values()))
                   for g in gate_keys}
    score_gates["L-PROTO"] = bool(proto_info["ok"] and score_gates["L-PROTO"])
    verdict = "PASS" if all(score_gates.values()) else "FAIL"
    doc = _base_doc(SCHEMA_SCORE)
    doc.update({
        "protocol_path": str(K.PROTOCOL_PATH),
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_sha256": proto_info["design_sha256"],
        "protocol_checks": proto_info,
        "cells": cells,
        "gates": score_gates,
        "all_cells_pass": all_cells,
        "verdict": verdict,
        "all_finite": bool(all(c["all_finite"] is True for c in cells.values()) and K.all_finite(score_gates)),
        "old_p0h_verdict_preserved": "FAIL",
        "old_p0h_thresholds_preserved": True,
        "caveat": (
            "L-PROTO/L-DATA/L-GH/L-IDENTITY/L-DIAG are diagnostic gates only. "
            "Old P0-H H-VAR-ABS FAIL and all old thresholds/verdicts remain unchanged; "
            "this audit does not overturn or reinterpret them."
        ),
    })
    K.write_json(K.ROOT / SCORE_PATH, doc)
    print(json.dumps({"path": SCORE_PATH, "verdict": verdict, "gates": score_gates,
                      "all_finite": doc["all_finite"]}, indent=2))


def cmd_validate(proto: dict) -> None:
    proto_info = K.sha_check_protocol(proto)
    fails = []
    cell_results = {}
    all_cells_ok = True
    for animal in K.ANIMALS:
        path = _cell_path(animal)
        if not (K.ROOT / path).is_file():
            fails.append(f"missing cell {path}")
            all_cells_ok = False
            continue
        cell = K.load_json(path)
        val = _validate_cell_doc(cell, proto)
        cell_results[animal] = {"all_checks_pass": val["all_checks_pass"],
                                "checks": val["checks"]}
        if not val["all_checks_pass"]:
            all_cells_ok = False
            fails.append(f"cell {animal} failed validation")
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
    for animal in K.ANIMALS:
        cell = K.load_json(_cell_path(animal))
        v = _validate_cell_doc(cell, proto)
        recomputed[animal] = v["recomputed_gates"]
    gate_keys = ["L-PROTO", "L-DATA", "L-GH", "L-IDENTITY", "L-DIAG"]
    score_gates = {g: bool(len(recomputed) == len(K.ANIMALS)
                           and all(recomputed[a].get(g) is True for a in recomputed))
                   for g in gate_keys}
    score_gates["L-PROTO"] = bool(proto_info["ok"] and score_gates["L-PROTO"])
    score_verdict = "PASS" if all(score_gates.values()) else "FAIL"
    score_checks["gates_match"] = bool(score.get("gates") == score_gates)
    score_checks["verdict_match"] = bool(score.get("verdict") == score_verdict)
    score_checks["cell_sha_match"] = bool(
        len(cell_results) == len(K.ANIMALS)
        and all((K.ROOT / _cell_path(a)).is_file() for a in K.ANIMALS)
        and all(score.get("cells", {}).get(a, {}).get("sha256") == K.sha_file(_cell_path(a))
                for a in K.ANIMALS))
    score_checks["all_cells_pass_consistent"] = bool(
        score.get("all_cells_pass") == all(
            cell_results.get(a, {}).get("all_checks_pass", False) and
            K.load_json(_cell_path(a)).get("verdict") == "PASS"
            for a in K.ANIMALS if (K.ROOT / _cell_path(a)).is_file()))
    all_checks = bool(proto_info["ok"] and all_cells_ok and all(score_checks.values()))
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
        "all_checks_pass": all_checks,
        "all_finite": True,
    })
    K.write_json(K.ROOT / VALIDATION_PATH, doc)
    print(json.dumps({"path": VALIDATION_PATH, "all_checks_pass": all_checks,
                      "fails": fails, "score_checks": score_checks}, indent=2))
    if not all_checks:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "cell", "cells", "aggregate", "validate"])
    ap.add_argument("--animal", default=None)
    args = ap.parse_args()
    proto = K.require_protocol()
    if args.cmd == "check":
        cmd_check(proto)
    elif args.cmd == "cell":
        if not args.animal:
            raise SystemExit("--animal required")
        cmd_cell(proto, args.animal)
    elif args.cmd == "cells":
        cmd_cells(proto)
    elif args.cmd == "aggregate":
        cmd_aggregate(proto)
    else:
        cmd_validate(proto)


if __name__ == "__main__":
    main()
