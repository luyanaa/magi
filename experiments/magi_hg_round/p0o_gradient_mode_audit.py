"""P0-O: independent gradient and mode audit for P0-I positions.

Read-only audit of old P0-I cells/archives.  No old archive is modified.
This module independently recomputes exact-Hessian modes, block/dense Hessian
consistency, fixed-z / warm-profile / cold-profile finite differences, random
direction checks, boundary/floor diagnostics, and P0-I I-DATA attribution.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import time

import numpy as np
from scipy.linalg import cho_solve

from experiments.magi_hg_round import p0klmnop_common as K
from experiments.magi_hg_round import p0defg_common as C
from experiments.magi_hg_round import p0i_laplace_direct as I
from experiments.magi_hg_round import m6_plds as m6

SCHEMA_CELL = "magi_hg.p0o.gradient_mode_audit_cell.v1"
SCHEMA_SCORE = "magi_hg.p0o.score.v1"
SCHEMA_VALIDATION = "magi_hg.p0o.validation.v1"
CELL_DIR = "results/magi_hg/p0o_gradient_mode_audit_cells"
SCORE_PATH = "results/magi_hg/p0o_gradient_mode_audit_score.json"
VALIDATION_PATH = "results/magi_hg/p0o_gradient_mode_audit_validation.json"
PARAM_KEYS = ("A", "Q", "V0", "mu0", "C", "b")
COLD_EPS = 1e-5
OLD_P0I_PROTOCOL_PATH = "results/magi_hg/p0hij_protocol.json"
OLD_P0I_ARCHIVE_TOL = 1e-4


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _base_doc(schema: str) -> dict:
    return {
        "schema": schema,
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "scope_note": (
            "Exploratory P0-O gradient/mode audit; scored=false, promotion=none. "
            "Read-only audit of P0-I archives; no old archive modified. "
            "Same 6 animals, different endpoints/dimensions comparison, not independent replication. "
            "Real 6-mouse joint drift fit remains HOLD "
            "(real_panel_joint_fit_authorized=false, real_panel_joint_fit_executed=false)."
        ),
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
    }


def _fnum(x):
    v = float(x)
    return v if math.isfinite(v) else None


def _safe_json(obj):
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _safe_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def _write_json_safe(rel: str, obj) -> None:
    K.write_json(K.ROOT / rel, _safe_json(obj))


def _p0i_proto(proto: dict) -> tuple[dict, str]:
    if isinstance(proto.get("p0i"), dict) and "sim_model" in proto["p0i"]:
        return proto["p0i"], str(proto.get("p0i_protocol_sha256", "embedded"))
    old_path = K.ROOT / OLD_P0I_PROTOCOL_PATH
    old = K.load_json(OLD_P0I_PROTOCOL_PATH)
    return old["p0i"], K.sha_file(OLD_P0I_PROTOCOL_PATH)


def _archive_summary(archive: dict) -> dict:
    checks = archive.get("checks", {})
    ref = archive.get("reference_inference", {})
    summary = {
        "checks": {
            "all_finite": checks.get("all_finite"),
            "data_checks_ok": checks.get("data_checks_ok"),
            "fd_ok": checks.get("fd_ok"),
            "ok": checks.get("ok"),
            "protocol_ok": checks.get("protocol_ok"),
            "reference_ok": checks.get("reference_ok"),
            "train_only": checks.get("train_only"),
        },
        "reference_ok": checks.get("reference_ok"),
        "reference_inference": ref,
        "fd_checks_init": archive.get("fd_checks", {}).get("init", {}),
        "i3_not_run_reason": archive.get("i3_not_run_reason"),
    }
    if isinstance(ref, dict):
        summary["reference_inference_brief"] = {
            k: ref.get(k) for k in (
                "applicable", "ok", "reason", "kind", "ess_min_fraction",
                "min_ess_fraction", "logZ_mean", "logZ_std",
                "laplace_loglik_at_theta_ref", "laplace_error", "n_particles",
            ) if k in ref
        } if "replicates" in ref or len(ref) > 3 else dict(ref)
    return summary


def _load_setup(proto: dict, key: str) -> dict:
    p0i, p0i_proto_sha = _p0i_proto(proto)
    if key.startswith("sim_d"):
        d = int(key[len("sim_d"):])
        truth, Y, meta, init = I._sim_setup({"p0i": p0i}, d)
        model = str(p0i["sim_model"])
        return {
            "key": key, "kind": "synthetic", "animal": None, "d": d,
            "Y": np.asarray(Y, dtype=np.float64),
            "init": I._canonical_params(init),
            "model": model, "p0i": p0i, "p0i_proto_sha": p0i_proto_sha,
            "meta": meta, "truth": truth,
        }
    counts = K.load_animal_counts(key)
    Y = np.asarray(counts["Yfit"], dtype=np.float64)
    model = str(p0i["real_model"])
    k = int(p0i["latent_dim_real"])
    rng = np.random.default_rng(C.seed_for(p0i["real_init_seed_prefix"], key, model))
    init = C.init_general(Y, k, model, K.DT, K.LMAX, rng)
    return {
        "key": key, "kind": "real", "animal": key, "d": k,
        "Y": Y, "init": I._canonical_params(init), "model": model,
        "p0i": p0i, "p0i_proto_sha": p0i_proto_sha, "meta": None, "truth": None,
    }


def _data_check_setup(proto: dict, key: str, setup: dict, archive: dict) -> dict:
    p0i = setup["p0i"]
    Y = setup["Y"]
    init = setup["init"]
    model = setup["model"]
    dc = archive.get("data_checks", {})
    out = {
        "kind": setup["kind"], "key": key, "model": model,
        "Y_shape": list(Y.shape),
        "Y_finite": bool(np.isfinite(Y).all()),
        "Y_nonnegative": bool((Y >= 0).all()),
        "archive_data_checks_ok": dc.get("ok") is True,
    }
    if setup["kind"] == "synthetic":
        meta = dc.get("meta", {})
        out.update({
            "archive_Y_shape": dc.get("Y_shape"),
            "shape_match_archive": bool(list(Y.shape) == list(dc.get("Y_shape", []))),
            "archive_meta_T_d_n": [meta.get("T"), meta.get("d"), meta.get("n")],
            "computed_T_d_n": [int(Y.shape[0]), int(setup["d"]), int(Y.shape[1])],
            "mean_abs_diff_archive": _fnum(abs(float(Y.mean()) - float(meta.get("Y_mean", float("nan"))))),
            "var_abs_diff_archive": _fnum(abs(float(Y.var()) - float(meta.get("Y_var", float("nan"))))),
            "min_max_match_archive": bool(
                int(Y.min()) == int(meta.get("Y_min", -10**9))
                and int(Y.max()) == int(meta.get("Y_max", -10**9))
            ),
        })
    else:
        p0h_path = K.old_p0h_cell_path(setup["animal"])
        p0h = K.load_json(p0h_path)
        p0h_sha = p0h.get("data_checks", {}).get("Yfit_sha256")
        Y_sha = K.array_sha_float64(Y)
        mean_arch = np.asarray(dc.get("Yfit_mean", []), dtype=np.float64)
        var_arch = np.asarray(dc.get("Yfit_var", []), dtype=np.float64)
        out.update({
            "Yfit_sha256": Y_sha,
            "p0h_Yfit_sha256": p0h_sha,
            "Yfit_sha_match_p0h": bool(Y_sha == p0h_sha),
            "archive_Yfit_shape": dc.get("Yfit_shape"),
            "shape_match_archive": bool(list(Y.shape) == list(dc.get("Yfit_shape", []))),
            "mean_abs_diff_archive": _fnum(
                float(np.max(np.abs(Y.mean(axis=0) - mean_arch)))
                if mean_arch.shape == (Y.shape[1],) else float("nan")
            ),
            "var_abs_diff_archive": _fnum(
                float(np.max(np.abs(Y.var(axis=0) - var_arch)))
                if var_arch.shape == (Y.shape[1],) else float("nan")
            ),
            "probes_match_archive": bool(
                list(K.PROBES) == list(dc.get("probes", []))
            ),
        })
    base = I.direct_obj_grad(Y, init, model, K.DT, z_init=None, need_grad=False)
    F_init = float(base["F"])
    archived_F = archive.get("fd_checks", {}).get("init", {}).get("F")
    out.update({
        "init_F_recomputed": _fnum(F_init),
        "init_F_archive": archived_F,
        "init_F_abs_diff_archive": _fnum(
            abs(F_init - float(archived_F)) if archived_F is not None else float("nan")
        ),
    })
    shas_ok = True if setup["kind"] == "synthetic" else bool(out.get("Yfit_sha_match_p0h"))
    out["ok"] = bool(
        out["Y_finite"] and out["Y_nonnegative"] and out["archive_data_checks_ok"]
        and out["shape_match_archive"] and shas_ok
        and out.get("init_F_abs_diff_archive") is not None
        and out["init_F_abs_diff_archive"] <= 1e-6
    )
    return out


def _extra_init_data_check(animal: str, Y: np.ndarray, init: dict, model: str) -> dict:
    p0h_path = K.old_p0h_cell_path(animal)
    p0h = K.load_json(p0h_path)
    p0h_sha = p0h.get("data_checks", {}).get("Yfit_sha256")
    Y_sha = K.array_sha_float64(Y)
    base = I.direct_obj_grad(Y, init, model, K.DT, z_init=None, need_grad=False)
    out = {
        "animal": animal,
        "Yfit_sha256": Y_sha,
        "p0h_Yfit_sha256": p0h_sha,
        "Yfit_sha_match_p0h": bool(Y_sha == p0h_sha),
        "Y_shape": list(Y.shape),
        "Y_finite": bool(np.isfinite(Y).all()),
        "init_F_recomputed": _fnum(base["F"]),
    }
    out["ok"] = bool(out["Yfit_sha_match_p0h"] and out["Y_shape"] == [K.FIT_BINS, 12]
                     and out["Y_finite"] and out["init_F_recomputed"] is not None)
    return out


def _sym(M):
    return 0.5 * (M + M.T)


def _chol_ok(M) -> bool:
    try:
        np.linalg.cholesky(_sym(M))
        return True
    except np.linalg.LinAlgError:
        return False


def _perturb_stats(p: dict) -> dict:
    Q = np.asarray(p["Q"], dtype=np.float64)
    V0 = np.asarray(p["V0"], dtype=np.float64)
    eq = np.linalg.eigvalsh(_sym(Q))
    ev = np.linalg.eigvalsh(_sym(V0))
    return {
        "q_min_eig": float(eq[0]),
        "q_max_eig": float(eq[-1]),
        "v0_min_eig": float(ev[0]),
        "v0_max_eig": float(ev[-1]),
        "floor_triggered": bool(float(eq[0]) < 1e-12 or float(ev[0]) < 1e-12 or not _chol_ok(Q) or not _chol_ok(V0)),
    }


def _emission_exact(Y, z, params, model, dt, lmax=K.LMAX):
    link, family = C.model_link_family(model)
    Cmat = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    eta = z @ Cmat.T + b[None, :]
    et = C.emission_terms(Y, eta, family, link, dt, None, lmax)
    e_clip = eta if link == "softplus" else np.clip(eta, -C.ETA_CLIP, C.ETA_CLIP)
    _, _, l1, l2 = C.link_eval(e_clip, link, lmax)
    lam = et["lam"]
    w_fisher = np.maximum(et["weight"], 0.0)
    w_ex = w_fisher - (Y - lam) * l2
    return et, w_fisher, w_ex, l1, l2, family, link


def _z_grad_full(Y, z, params, model, dt):
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6._sym_floor(params["Q"], 1e-12)
    V0 = m6._sym_floor(params["V0"], 1e-12)
    Cmat = np.asarray(params["C"], dtype=np.float64)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    k = A.shape[0]
    T = z.shape[0]
    Qinv = np.linalg.solve(Q, np.eye(k))
    V0inv = np.linalg.solve(V0, np.eye(k))
    et, w_fisher, w_ex, l1, l2, family, link = _emission_exact(Y, z, params, model, dt)
    ge = et["grad_eta"]
    diff0 = z[0] - mu0
    gz = ge @ Cmat
    gz[0] += -V0inv @ diff0
    if T > 1:
        R = z[1:] - z[:-1] @ A.T
        RQ = R @ Qinv
        gz[:-1] += RQ @ A
        gz[1:] -= RQ
    return gz, et, w_fisher, w_ex, l1, l2, family, link


def _strict_mode(Y, params, model, po: dict):
    dt = K.DT
    lmax = K.LMAX
    A = np.asarray(params["A"], dtype=np.float64)
    k = A.shape[0]
    T = Y.shape[0]
    z = np.zeros((T, k), dtype=np.float64)
    f_cur = float(C.gyro_logjoint_general(Y, z, params, model, dt))
    gz_tol = float(po["strict_mode_gz_tol"])
    maxiter = int(po["strict_mode_maxiter"])
    delta_tol = float(po["strict_mode_tol"])
    line_c = float(po["line_search_c"])
    line_f_tol = float(po["line_search_f_tol"])
    converged = False
    iters = 0
    delta_max = 0.0
    alpha_last = None
    line_failures = 0
    f_monotone = True
    trace = []
    for it in range(maxiter + 1):
        gz, et, w_f, w_ex, l1, l2, family, link = _z_grad_full(Y, z, params, model, dt)
        gz_inf = float(np.max(np.abs(gz)))
        if gz_inf <= gz_tol:
            converged = True
            break
        if it >= maxiter:
            break
        D, E = I.make_D_E(params, model, dt, w_ex)
        Ls, Ys, _, _ = m6._block_factor(D, E, need_inv=False)
        delta = m6._block_solve(Ls, Ys, E, gz)
        delta_max = float(np.max(np.abs(delta)))
        if not np.isfinite(delta).all() or delta_max <= delta_tol:
            if not np.isfinite(delta).all():
                line_failures += 1
                break
            z = z + delta
            iters += 1
            trace.append({"iter": iters, "gz_inf": gz_inf, "delta_max": delta_max,
                          "alpha": 1.0, "F": float(C.gyro_logjoint_general(Y, z, params, model, dt))})
            continue
        gd = float(np.sum(gz * delta))
        if not (gd > 0.0):
            line_failures += 1
            break
        accepted = False
        alpha = 1.0
        f_try = f_cur
        for _ls in range(60):
            z_try = z + alpha * delta
            f_try = float(C.gyro_logjoint_general(Y, z_try, params, model, dt))
            if f_try >= f_cur + line_c * alpha * gd - line_f_tol * max(1.0, abs(f_cur)):
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            line_failures += 1
            break
        if f_try < f_cur - line_f_tol * max(1.0, abs(f_cur)) * 2.0:
            f_monotone = False
        z = z + alpha * delta
        f_cur = f_try
        iters += 1
        alpha_last = alpha
        trace.append({"iter": iters, "gz_inf": gz_inf, "delta_max": delta_max,
                      "alpha": float(alpha), "F": float(f_cur)})
    gz, et, w_f, w_ex, l1, l2, family, link = _z_grad_full(Y, z, params, model, dt)
    gz_inf = float(np.max(np.abs(gz)))
    if gz_inf <= gz_tol:
        converged = True
    logdet_f, _ = I.logdet_only(Y, params, model, z, dt, lmax=lmax)
    lj = float(C.gyro_logjoint_general(Y, z, params, model, dt))
    F_ref = float(lj - 0.5 * logdet_f + 0.5 * T * k * C.TWO_PI_LOG)
    return {
        "z": z,
        "F_ref": F_ref,
        "logjoint_ref": lj,
        "logdet_fisher_ref": float(logdet_f),
        "gz_inf": _fnum(gz_inf),
        "gz_ex_max": _fnum(gz_inf),
        "gz_ex_max_definition": (
            "max|g_z| of exact log joint at strict mode; exact Hessian affects the Newton matrix only"
        ),
        "delta_max": _fnum(delta_max),
        "alpha_last": None if alpha_last is None else float(alpha_last),
        "iters": int(iters),
        "converged": bool(converged),
        "line_search_failures": int(line_failures),
        "f_monotone": bool(f_monotone),
        "w_ex_min": _fnum(np.min(w_ex)),
        "w_ex_negative_count": int(np.sum(w_ex < 0.0)),
        "trace": trace,
    }


def _dense_block_once(params, model, dt, weights, tol: float) -> dict:
    D, E = I.make_D_E(params, model, dt, weights)
    k = D.shape[1]
    T = D.shape[0]
    Ls, Ys, invS, logdet_b = m6._block_factor(D, E, need_inv=True)
    H = np.zeros((T * k, T * k), dtype=np.float64)
    for t in range(T):
        sl = slice(t * k, (t + 1) * k)
        H[sl, sl] = D[t]
    for t in range(T - 1):
        s0 = slice(t * k, (t + 1) * k)
        s1 = slice((t + 1) * k, (t + 2) * k)
        H[s0, s1] = E[t]
        H[s1, s0] = E[t].T
    H = _sym(H)
    Ld = np.linalg.cholesky(H)
    logdet_d = float(2.0 * np.sum(np.log(np.diag(Ld))))
    idx = np.arange(T * k, dtype=np.float64)
    rhs = np.sin(0.01 * idx + 0.3) + 0.2 * np.cos(0.017 * idx + 0.7)
    sol_b = m6._block_solve(Ls, Ys, E, rhs.reshape(T, k)).reshape(T * k)
    sol_d = cho_solve((Ld, True), rhs)
    Hinv = cho_solve((Ld, True), np.eye(T * k))
    Sigma_b, _ = m6._block_cov(invS, Ys)
    Sigma_d = np.zeros_like(Sigma_b)
    for t in range(T):
        sl = slice(t * k, (t + 1) * k)
        Sigma_d[t] = Hinv[sl, sl]
    solve_diff = sol_b - sol_d
    cov_diff = Sigma_b - Sigma_d
    logdet_diff = abs(float(logdet_b) - logdet_d)
    logdet_scaled = float(logdet_diff / max(1.0, abs(logdet_d)))
    solve_rel = float(np.linalg.norm(solve_diff) / max(np.linalg.norm(sol_d), 1e-12))
    solve_max_abs = float(np.max(np.abs(solve_diff)))
    solve_max_scaled = float(solve_max_abs / max(1.0, float(np.max(np.abs(sol_d)))))
    cov_rel = float(np.linalg.norm(cov_diff) / max(np.linalg.norm(Sigma_d), 1e-12))
    cov_max_abs = float(np.max(np.abs(cov_diff)))
    cov_max_scaled = float(cov_max_abs / max(1.0, float(np.max(np.abs(Sigma_d)))))
    ok = bool(
        np.isfinite([logdet_scaled, solve_rel, solve_max_scaled, cov_rel, cov_max_scaled]).all()
        and logdet_scaled <= tol and solve_rel <= tol and solve_max_scaled <= tol
        and cov_rel <= tol and cov_max_scaled <= tol
    )
    return {
        "ok": bool(ok),
        "tol": float(tol),
        "logdet_block": _fnum(logdet_b),
        "logdet_dense": _fnum(logdet_d),
        "logdet_abs_diff": _fnum(logdet_diff),
        "logdet_scaled_diff": _fnum(logdet_scaled),
        "solve_rel_frob": _fnum(solve_rel),
        "solve_max_abs": _fnum(solve_max_abs),
        "solve_max_scaled": _fnum(solve_max_scaled),
        "cov_rel_frob": _fnum(cov_rel),
        "cov_max_abs": _fnum(cov_max_abs),
        "cov_max_scaled": _fnum(cov_max_scaled),
    }


def _fixedz_analytic(Y, z, params, model, dt=K.DT, lmax=K.LMAX) -> dict:
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6._sym_floor(params["Q"], 1e-12)
    V0 = m6._sym_floor(params["V0"], 1e-12)
    Cmat = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    k = A.shape[0]
    T = z.shape[0]
    Qinv = np.linalg.solve(Q, np.eye(k))
    V0inv = np.linalg.solve(V0, np.eye(k))
    eta = z @ Cmat.T + b[None, :]
    link, family = C.model_link_family(model)
    et = C.emission_terms(Y, eta, family, link, dt, None, lmax)
    e_clip = eta if link == "softplus" else np.clip(eta, -C.ETA_CLIP, C.ETA_CLIP)
    _, _, l1, l2 = C.link_eval(e_clip, link, lmax)
    lam = et["lam"]
    w = np.maximum(et["weight"], 0.0)
    ge = et["grad_eta"]
    diff0 = z[0] - mu0
    if T > 1:
        R = z[1:] - z[:-1] @ A.T
    else:
        R = np.zeros((0, k))
    D, E = I.make_D_E(params, model, dt, w)
    Ls, Ys, invS, logdet = m6._block_factor(D, E, need_inv=True)
    Sigma, cross = m6._block_cov(invS, Ys)
    if link == "exp":
        w1 = lam.copy()
    elif link == "softplus":
        w1 = lam * l1 * (l1 * l1 + 2.0 * l2)
    else:
        raise ValueError(f"unsupported link {link}")
    s = np.einsum("ui,tij,uj->tu", Cmat, Sigma, Cmat, optimize=True)
    coef_w = w1 * s
    SigC = np.einsum("tij,uj->tui", Sigma, Cmat, optimize=True)
    G_C_logdet = coef_w.T @ z + 2.0 * np.einsum("tu,tui->ui", w, SigC, optimize=True)
    G_b_logdet = coef_w.sum(axis=0)
    G_A_logdet = 2.0 * (Qinv @ (A @ Sigma[:-1].sum(axis=0))) - 2.0 * (Qinv @ cross.sum(axis=0).T)
    G_mu0_logdet = np.zeros(k, dtype=np.float64)
    G_V0_logdet = -V0inv @ Sigma[0] @ V0inv
    M = _sym(Sigma[1:].sum(axis=0) + A @ Sigma[:-1].sum(axis=0) @ A.T
             - 2.0 * (A @ cross.sum(axis=0)))
    G_Q_logdet = -Qinv @ M @ Qinv

    G_C_L = ge.T @ z
    G_b_L = ge.sum(axis=0)
    G_mu0_L = V0inv @ diff0
    G_V0_L = 0.5 * (V0inv @ np.outer(diff0, diff0) @ V0inv - V0inv)
    if T > 1:
        S = np.einsum("ti,tj->ij", R, R)
        G_Q_L = 0.5 * (Qinv @ S @ Qinv - (T - 1) * Qinv)
        G_A_L = Qinv @ (R.T @ z[:-1])
    else:
        G_Q_L = np.zeros((k, k), dtype=np.float64)
        G_A_L = np.zeros((k, k), dtype=np.float64)
    G_L = {
        "A": G_A_L, "Q": _sym(G_Q_L), "V0": _sym(G_V0_L),
        "mu0": G_mu0_L, "C": G_C_L, "b": G_b_L,
    }
    G_logdet = {
        "A": G_A_logdet, "Q": _sym(G_Q_logdet), "V0": _sym(G_V0_logdet),
        "mu0": G_mu0_logdet, "C": G_C_logdet, "b": G_b_logdet,
    }
    G_fixed = {
        key: G_L[key] - 0.5 * G_logdet[key] for key in PARAM_KEYS
    }
    return {
        "G_L": G_L, "G_logdet": G_logdet, "G_fixed": G_fixed,
        "Sigma": Sigma, "logdet": float(logdet), "G_Q_logdet_raw_sym": True,
    }


def _fixedz_scalar(Y, z, p, model):
    lj = float(C.gyro_logjoint_general(Y, z, p, model, K.DT))
    ld, _ = I.logdet_only(Y, p, model, z, K.DT)
    return lj - 0.5 * float(ld), float(ld)


def _flatten_params(p: dict) -> tuple[np.ndarray, dict]:
    shapes = {k: np.asarray(p[k], dtype=np.float64).shape for k in PARAM_KEYS}
    sizes = {k: int(np.prod(shapes[k])) for k in PARAM_KEYS}
    parts = [np.asarray(p[k], dtype=np.float64).reshape(-1) for k in PARAM_KEYS]
    flat = np.concatenate(parts) if parts else np.zeros(0)
    return flat, {"shapes": shapes, "sizes": sizes}


def _unflatten_like(v: np.ndarray, shapes: dict, sizes: dict) -> dict:
    out = {}
    off = 0
    for k in PARAM_KEYS:
        sz = sizes[k]
        out[k] = np.asarray(v[off:off + sz], dtype=np.float64).reshape(shapes[k])
        off += sz
    return out


def _param_copy(p: dict) -> dict:
    return {k: np.array(v, dtype=np.float64, copy=True) for k, v in p.items()}


def _fixedz_fd_audit(Y, z, p, G_fixed, G_logdet, model, po, key, position) -> dict:
    eps_grid = [float(x) for x in po["eps_grid"]]
    tol = float(po["fixedz_tol"])
    min_eig_safe = float(po["floor_safe_min_eig"])
    n_dirs = int(po["n_random_directions"])
    seed_prefix = str(po["seed_prefix"])
    flat0, meta = _flatten_params(p)
    D = int(flat0.size)
    eps_docs = {}
    any_pass = False
    best = None
    passing_eps = []
    for eps in eps_grid:
        fd = {k: np.zeros_like(p[k], dtype=np.float64) for k in PARAM_KEYS}
        fdl = {k: np.zeros_like(p[k], dtype=np.float64) for k in PARAM_KEYS}
        min_q = float("inf")
        min_v0 = float("inf")
        max_q = -float("inf")
        max_v0 = -float("inf")
        floor_any = False
        for key_p in PARAM_KEYS:
            P = np.asarray(p[key_p], dtype=np.float64)
            it = np.nditer(P, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                pp = _param_copy(p)
                pm = _param_copy(p)
                pp[key_p][idx] += eps
                pm[key_p][idx] -= eps
                for pt in (pp, pm):
                    st = _perturb_stats(pt)
                    min_q = min(min_q, st["q_min_eig"])
                    min_v0 = min(min_v0, st["v0_min_eig"])
                    max_q = max(max_q, st["q_max_eig"])
                    max_v0 = max(max_v0, st["v0_max_eig"])
                    floor_any = floor_any or st["floor_triggered"]
                fp, lp = _fixedz_scalar(Y, z, pp, model)
                fm, lm = _fixedz_scalar(Y, z, pm, model)
                fd[key_p][idx] = (fp - fm) / (2.0 * eps)
                fdl[key_p][idx] = (lp - lm) / (2.0 * eps)
                it.iternext()
        per = {}
        max_rel_g = 0.0
        max_scaled_g = 0.0
        max_rel_l = 0.0
        max_scaled_l = 0.0
        for key_p in PARAM_KEYS:
            g = np.asarray(G_fixed[key_p], dtype=np.float64)
            gl = np.asarray(G_logdet[key_p], dtype=np.float64)
            err = g - fd[key_p]
            errl = gl - fdl[key_p]
            rel = float(np.linalg.norm(err) / max(np.linalg.norm(fd[key_p]), 1e-12))
            scaled = float(np.max(np.abs(err)) / max(1.0, float(np.max(np.abs(fd[key_p])))))
            rell = float(np.linalg.norm(errl) / max(np.linalg.norm(fdl[key_p]), 1e-12))
            scaledl = float(np.max(np.abs(errl)) / max(1.0, float(np.max(np.abs(fdl[key_p])))))
            max_rel_g = max(max_rel_g, rel)
            max_scaled_g = max(max_scaled_g, scaled)
            max_rel_l = max(max_rel_l, rell)
            max_scaled_l = max(max_scaled_l, scaledl)
            per[key_p] = {
                "shape": list(np.asarray(p[key_p]).shape),
                "rel_frob": _fnum(rel),
                "scaled_max": _fnum(scaled),
                "max_abs": _fnum(float(np.max(np.abs(err)))) if err.size else 0.0,
                "logdet_rel_frob": _fnum(rell),
                "logdet_scaled_max": _fnum(scaledl),
                "logdet_max_abs": _fnum(float(np.max(np.abs(errl)))) if errl.size else 0.0,
                "grad_max_abs": _fnum(float(np.max(np.abs(g)))) if g.size else 0.0,
                "fd_max_abs": _fnum(float(np.max(np.abs(fd[key_p])))) if fd[key_p].size else 0.0,
            }
        rng = np.random.default_rng(K.seed_for(seed_prefix, key, position, eps))
        dir_rows = []
        dir_max_rel = 0.0
        dir_max_scaled = 0.0
        dir_max_abs = 0.0
        for j in range(n_dirs):
            vflat = rng.standard_normal(D)
            vn = float(np.linalg.norm(vflat))
            vflat = vflat / max(vn, 1e-15)
            v = _unflatten_like(vflat, meta["shapes"], meta["sizes"])
            pp = _param_copy(p)
            pm = _param_copy(p)
            for key_p in PARAM_KEYS:
                pp[key_p] = pp[key_p] + eps * v[key_p]
                pm[key_p] = pm[key_p] - eps * v[key_p]
            for pt in (pp, pm):
                st = _perturb_stats(pt)
                min_q = min(min_q, st["q_min_eig"])
                min_v0 = min(min_v0, st["v0_min_eig"])
                max_q = max(max_q, st["q_max_eig"])
                max_v0 = max(max_v0, st["v0_max_eig"])
                floor_any = floor_any or st["floor_triggered"]
            fp, lp = _fixedz_scalar(Y, z, pp, model)
            fm, lm = _fixedz_scalar(Y, z, pm, model)
            fdv = (fp - fm) / (2.0 * eps)
            fdlv = (lp - lm) / (2.0 * eps)
            an = float(sum(np.sum(v[k] * np.asarray(G_fixed[k], dtype=np.float64)) for k in PARAM_KEYS))
            anl = float(sum(np.sum(v[k] * np.asarray(G_logdet[k], dtype=np.float64)) for k in PARAM_KEYS))
            diff = abs(fdv - an)
            diff_l = abs(fdlv - anl)
            rel = float(diff / max(abs(fdv), abs(an), 1e-12))
            scaled = float(diff / max(1.0, abs(fdv), abs(an)))
            rel_l = float(diff_l / max(abs(fdlv), abs(anl), 1e-12))
            scaled_l = float(diff_l / max(1.0, abs(fdlv), abs(anl)))
            dir_max_rel = max(dir_max_rel, rel)
            dir_max_scaled = max(dir_max_scaled, scaled)
            dir_max_abs = max(dir_max_abs, diff)
            dir_rows.append({
                "dir": j, "fd": _fnum(fdv), "analytic": _fnum(an),
                "rel": _fnum(rel), "scaled": _fnum(scaled),
                "logdet_rel": _fnum(rel_l), "logdet_scaled": _fnum(scaled_l),
                "abs": _fnum(diff), "logdet_abs": _fnum(diff_l),
            })
        floor_safe = bool(
            min_q > min_eig_safe and min_v0 > min_eig_safe and not floor_any
            and math.isfinite(min_q) and math.isfinite(min_v0)
        )
        pass_eps = bool(
            floor_safe
            and max_rel_g <= tol and max_rel_l <= tol and dir_max_rel <= tol
        )
        if pass_eps:
            any_pass = True
            passing_eps.append(eps)
        worst = max(max_rel_g, max_rel_l, dir_max_rel)
        if floor_safe and (best is None or worst < best[0]):
            best = (worst, eps)
        eps_docs[str(eps)] = {
            "eps": float(eps),
            "floor_safe": bool(floor_safe),
            "min_q_eig": _fnum(min_q),
            "min_v0_eig": _fnum(min_v0),
            "max_q_eig": _fnum(max_q),
            "max_v0_eig": _fnum(max_v0),
            "floor_triggered_any": bool(floor_any),
            "per_param": per,
            "max_grad_rel_frob": _fnum(max_rel_g),
            "max_grad_scaled_max": _fnum(max_scaled_g),
            "max_logdet_rel_frob": _fnum(max_rel_l),
            "max_logdet_scaled_max": _fnum(max_scaled_l),
            "random_dirs": {
                "n": len(dir_rows),
                "max_rel_err": _fnum(dir_max_rel),
                "max_scaled_err": _fnum(dir_max_scaled),
                "max_abs_err": _fnum(dir_max_abs),
                "rows": dir_rows,
            },
            "pass_eps": bool(pass_eps),
        }
    selected = best[1] if best is not None else None
    return {
        "eps_grid": eps_docs,
        "tol": float(tol),
        "floor_safe_min_eig": float(min_eig_safe),
        "passing_eps": passing_eps,
        "selected_eps": selected,
        "fixedz_ok": bool(any_pass),
    }


def _profile_fd_audit(Y, z_ref, p, base_grads, base_F, model, po, key, position, do_cold=True) -> dict:
    eps_grid = [float(x) for x in po["profile_eps_grid"]]
    tol = float(po["profile_tol"])
    min_eig_safe = float(po["floor_safe_min_eig"])
    eps_docs = {}
    any_pass = False
    best = None
    passing_eps = []
    for eps in eps_grid:
        fd = {k: np.zeros_like(p[k], dtype=np.float64) for k in PARAM_KEYS}
        min_q = float("inf")
        min_v0 = float("inf")
        max_q = -float("inf")
        max_v0 = -float("inf")
        floor_any = False
        max_iters = 0
        all_conv = True
        for key_p in PARAM_KEYS:
            P = np.asarray(p[key_p], dtype=np.float64)
            it = np.nditer(P, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                pp = _param_copy(p)
                pm = _param_copy(p)
                pp[key_p][idx] += eps
                pm[key_p][idx] -= eps
                for pt in (pp, pm):
                    st = _perturb_stats(pt)
                    min_q = min(min_q, st["q_min_eig"])
                    min_v0 = min(min_v0, st["v0_min_eig"])
                    max_q = max(max_q, st["q_max_eig"])
                    max_v0 = max(max_v0, st["v0_max_eig"])
                    floor_any = floor_any or st["floor_triggered"]
                op = I.direct_obj_grad(Y, pp, model, K.DT, z_init=z_ref, need_grad=False)
                om = I.direct_obj_grad(Y, pm, model, K.DT, z_init=z_ref, need_grad=False)
                max_iters = max(max_iters, int(op["est"]["newton_iters"]), int(om["est"]["newton_iters"]))
                all_conv = all_conv and bool(op["est"]["newton_converged"]) and bool(om["est"]["newton_converged"])
                fd[key_p][idx] = (float(op["F"]) - float(om["F"])) / (2.0 * eps)
                it.iternext()
        per = {}
        max_rel_g = 0.0
        max_scaled_g = 0.0
        for key_p in PARAM_KEYS:
            g = np.asarray(base_grads[key_p], dtype=np.float64)
            err = g - fd[key_p]
            rel = float(np.linalg.norm(err) / max(np.linalg.norm(fd[key_p]), 1e-12))
            scaled = float(np.max(np.abs(err)) / max(1.0, float(np.max(np.abs(fd[key_p])))))
            max_rel_g = max(max_rel_g, rel)
            max_scaled_g = max(max_scaled_g, scaled)
            per[key_p] = {
                "shape": list(np.asarray(p[key_p]).shape),
                "rel_frob": _fnum(rel),
                "scaled_max": _fnum(scaled),
                "max_abs": _fnum(float(np.max(np.abs(err)))) if err.size else 0.0,
                "grad_max_abs": _fnum(float(np.max(np.abs(g)))) if g.size else 0.0,
                "fd_max_abs": _fnum(float(np.max(np.abs(fd[key_p])))) if fd[key_p].size else 0.0,
            }
        floor_safe = bool(
            min_q > min_eig_safe and min_v0 > min_eig_safe and not floor_any
            and math.isfinite(min_q) and math.isfinite(min_v0)
        )
        pass_eps = bool(floor_safe and max_rel_g <= tol)
        if pass_eps:
            any_pass = True
            passing_eps.append(eps)
        if floor_safe and (best is None or max_rel_g < best[0]):
            best = (max_rel_g, eps)
        eps_docs[str(eps)] = {
            "eps": float(eps),
            "floor_safe": bool(floor_safe),
            "min_q_eig": _fnum(min_q),
            "min_v0_eig": _fnum(min_v0),
            "max_q_eig": _fnum(max_q),
            "max_v0_eig": _fnum(max_v0),
            "floor_triggered_any": bool(floor_any),
            "per_param": per,
            "max_grad_rel_frob": _fnum(max_rel_g),
            "max_grad_scaled_max": _fnum(max_scaled_g),
            "max_newton_iters": int(max_iters),
            "all_newton_converged": bool(all_conv),
            "pass_eps": bool(pass_eps),
        }
    selected = best[1] if best is not None else None
    out = {
        "eps_grid": eps_docs,
        "tol": float(tol),
        "floor_safe_min_eig": float(min_eig_safe),
        "passing_eps": passing_eps,
        "selected_eps": selected,
        "profile_ok": bool(any_pass),
        "base_F": _fnum(base_F),
        "cold_profile": None,
    }
    if do_cold:
        eps = COLD_EPS
        fd = {k: np.zeros_like(p[k], dtype=np.float64) for k in PARAM_KEYS}
        min_q = float("inf")
        min_v0 = float("inf")
        floor_any = False
        max_iters = 0
        conv_count = 0
        n_calls = 0
        for key_p in PARAM_KEYS:
            P = np.asarray(p[key_p], dtype=np.float64)
            it = np.nditer(P, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                pp = _param_copy(p)
                pm = _param_copy(p)
                pp[key_p][idx] += eps
                pm[key_p][idx] -= eps
                for pt in (pp, pm):
                    st = _perturb_stats(pt)
                    min_q = min(min_q, st["q_min_eig"])
                    min_v0 = min(min_v0, st["v0_min_eig"])
                    floor_any = floor_any or st["floor_triggered"]
                op = I.direct_obj_grad(Y, pp, model, K.DT, z_init=None, need_grad=False)
                om = I.direct_obj_grad(Y, pm, model, K.DT, z_init=None, need_grad=False)
                max_iters = max(max_iters, int(op["est"]["newton_iters"]), int(om["est"]["newton_iters"]))
                conv_count += int(bool(op["est"]["newton_converged"])) + int(bool(om["est"]["newton_converged"]))
                n_calls += 2
                fd[key_p][idx] = (float(op["F"]) - float(om["F"])) / (2.0 * eps)
                it.iternext()
        per = {}
        max_rel_g = 0.0
        max_scaled_g = 0.0
        for key_p in PARAM_KEYS:
            g = np.asarray(base_grads[key_p], dtype=np.float64)
            err = g - fd[key_p]
            rel = float(np.linalg.norm(err) / max(np.linalg.norm(fd[key_p]), 1e-12))
            scaled = float(np.max(np.abs(err)) / max(1.0, float(np.max(np.abs(fd[key_p])))))
            max_rel_g = max(max_rel_g, rel)
            max_scaled_g = max(max_scaled_g, scaled)
            per[key_p] = {
                "shape": list(np.asarray(p[key_p]).shape),
                "rel_frob": _fnum(rel),
                "scaled_max": _fnum(scaled),
                "max_abs": _fnum(float(np.max(np.abs(err)))) if err.size else 0.0,
            }
        out["cold_profile"] = {
            "used_for_gate": False,
            "eps": float(eps),
            "floor_safe": bool(
                min_q > min_eig_safe and min_v0 > min_eig_safe and not floor_any
            ),
            "min_q_eig": _fnum(min_q),
            "min_v0_eig": _fnum(min_v0),
            "floor_triggered_any": bool(floor_any),
            "per_param": per,
            "max_grad_rel_frob": _fnum(max_rel_g),
            "max_grad_scaled_max": _fnum(max_scaled_g),
            "max_newton_iters": int(max_iters),
            "converged_fraction": _fnum(conv_count / max(n_calls, 1)),
        }
    return out


def _boundary_info(p, fixedz_doc, profile_doc, po) -> dict:
    Q = _sym(np.asarray(p["Q"], dtype=np.float64))
    V0 = _sym(np.asarray(p["V0"], dtype=np.float64))
    A = np.asarray(p["A"], dtype=np.float64)
    Cmat = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    mu0 = np.asarray(p["mu0"], dtype=np.float64)
    eq = np.linalg.eigvalsh(Q)
    ev = np.linalg.eigvalsh(V0)
    sv = np.linalg.svd(A, compute_uv=False) if A.size else np.array([0.0])
    b_clip = 40.0
    b_bound_count = int(np.sum(np.abs(b) >= b_clip - 1e-6))
    eps_min_q = []
    eps_min_v0 = []
    eps_floor_events = 0
    for eps_doc in fixedz_doc["eps_grid"].values():
        eps_min_q.append(eps_doc["min_q_eig"])
        eps_min_v0.append(eps_doc["min_v0_eig"])
        eps_floor_events += int(bool(eps_doc["floor_triggered_any"]))
    prof_min_q = []
    prof_min_v0 = []
    prof_floor_events = 0
    for eps_doc in profile_doc["eps_grid"].values():
        prof_min_q.append(eps_doc["min_q_eig"])
        prof_min_v0.append(eps_doc["min_v0_eig"])
        prof_floor_events += int(bool(eps_doc["floor_triggered_any"]))
    out = {
        "b_min": _fnum(np.min(b)),
        "b_max": _fnum(np.max(b)),
        "b_clip_bound": b_clip,
        "b_bound_count": int(b_bound_count),
        "mu0_abs_max": _fnum(np.max(np.abs(mu0))),
        "q_min_eig": _fnum(eq[0]),
        "q_max_eig": _fnum(eq[-1]),
        "v0_min_eig": _fnum(ev[0]),
        "v0_max_eig": _fnum(ev[-1]),
        "floor_triggered_base": bool(not _chol_ok(Q) or not _chol_ok(V0)),
        "A_sigma_max": _fnum(sv[0]),
        "A_frob": _fnum(np.linalg.norm(A)),
        "C_frob": _fnum(np.linalg.norm(Cmat)),
        "fixedz_perturbed_min_q_eig": _fnum(min(eps_min_q)) if eps_min_q else None,
        "fixedz_perturbed_min_v0_eig": _fnum(min(eps_min_v0)) if eps_min_v0 else None,
        "fixedz_floor_triggered_eps_count": int(eps_floor_events),
        "profile_perturbed_min_q_eig": _fnum(min(prof_min_q)) if prof_min_q else None,
        "profile_perturbed_min_v0_eig": _fnum(min(prof_min_v0)) if prof_min_v0 else None,
        "profile_floor_triggered_eps_count": int(prof_floor_events),
    }
    out["boundary_ok"] = bool(_boundary_complete(out))
    return out


_BOUNDARY_REQUIRED = (
    "b_min", "b_max", "b_bound_count", "mu0_abs_max",
    "q_min_eig", "q_max_eig", "v0_min_eig", "v0_max_eig",
    "floor_triggered_base", "A_sigma_max", "A_frob", "C_frob",
    "fixedz_perturbed_min_q_eig", "fixedz_perturbed_min_v0_eig",
    "fixedz_floor_triggered_eps_count",
    "profile_perturbed_min_q_eig", "profile_perturbed_min_v0_eig",
    "profile_floor_triggered_eps_count",
)


def _boundary_complete(b: dict) -> bool:
    if not isinstance(b, dict):
        return False
    for k in _BOUNDARY_REQUIRED:
        if k not in b:
            return False
        v = b[k]
        if isinstance(v, bool):
            continue
        if v is None:
            return False
        if isinstance(v, (int, float)):
            if not math.isfinite(float(v)):
                return False
        else:
            return False
    return True


def _raw_chain_compat(proto, p0i, key, params, Y, model, archive, animal=None):
    p0i_direct = p0i["direct"]
    if archive is None or (animal is not None and key != animal):
        c0 = float(np.linalg.norm(np.asarray(params["C"], dtype=np.float64)))
        rp = {"c0": c0, "cap": float(p0i_direct.get("spectral_cap", 0.995)),
              "floor": float(p0i_direct.get("chol_floor", 1e-6))}
    else:
        rp = archive.get("raw_param", {})
        if "c0" not in rp:
            c0 = float(np.linalg.norm(np.asarray(params["C"], dtype=np.float64)))
        else:
            c0 = float(rp["c0"])
        rp = {
            "c0": c0,
            "cap": float(rp.get("cap", p0i_direct.get("spectral_cap", 0.995))),
            "floor": float(rp.get("floor", p0i_direct.get("chol_floor", 1e-6))),
        }
    A = np.asarray(params["A"], dtype=np.float64)
    Cmat = np.asarray(params["C"], dtype=np.float64)
    k = int(A.shape[0])
    n = int(Cmat.shape[0])
    dec = I.RawParam(
        k, n, float(rp["c0"]), cap=float(rp["cap"]), floor=float(rp["floor"]),
        raw_bounds=tuple(float(x) for x in p0i_direct.get("raw_bounds", (-40.0, 40.0))),
        diag_bounds=tuple(float(x) for x in p0i_direct.get("raw_diag_bounds", (-20.0, 10.0))),
    )
    x0, info = dec.encode(params)
    eps = float(p0i_direct.get("grad_fd_eps", 1e-5))
    res = I.raw_chain_fd_check(
        dec, Y, x0, model, K.DT, eps=eps, tol=1e-3, n_dirs=8, seed=0
    )
    res["used_for_gate"] = False
    res["reference_only"] = True
    res["encode_info"] = {
        k: info.get(k) for k in (
            "gauge_t", "A_representable", "A_sigma", "A_sigma_adjustment",
            "bounds_clipped", "all_in_bounds", "encoded_norm_C", "raw_norm",
        ) if k in info
    }
    res["c0"] = float(rp["c0"])
    res["cap"] = float(rp["cap"])
    res["floor"] = float(rp["floor"])
    return res


def _position_audit(proto, key, position, params, Y, model, animal=None,
                    do_cold=True, do_raw=True, archive=None) -> dict:
    t0 = time.time()
    po = proto["p0o"]
    p0i, _ = _p0i_proto(proto)
    p = I._canonical_params(params)
    T, k = p["A"].shape[0], p["A"].shape[0]
    A = np.asarray(p["A"], dtype=np.float64)
    k = int(A.shape[0])
    T = int(Y.shape[0])
    dt = K.DT
    lmax = K.LMAX
    old_est = C.laplace_estep_general(
        Y, p, model, dt, z_init=None, max_newton=500, tol=1e-9, lmax=lmax
    )
    old_mode = old_est["mode"]
    old_gz, _, _, _, _, _, _, _ = _z_grad_full(Y, old_mode, p, model, dt)
    old_gz_inf = float(np.max(np.abs(old_gz)))
    old = {
        "F_base": _fnum(old_est["loglik"]),
        "logdet_fisher": _fnum(old_est["logdet"]),
        "newton_iters": int(old_est["newton_iters"]),
        "newton_converged": bool(old_est["newton_converged"]),
        "min_sigma_eig": _fnum(old_est["min_sigma_eig"]),
        "old_mode_gz_inf": _fnum(old_gz_inf),
        "z_mode_sha256": K.array_sha_float64(old_mode),
    }
    strict = _strict_mode(Y, p, model, po)
    z_ref = strict["z"]
    strict_F_minus_old = float(strict["F_ref"] - float(old_est["loglik"]))
    strict["F_ref_minus_F_base"] = _fnum(strict_F_minus_old)
    strict["z_sha256"] = K.array_sha_float64(z_ref)
    # Exact and Fisher Hessian block structures at strict mode.
    gz_ref, et_ref, w_fisher, w_ex, l1_ref, l2_ref, family, link = _z_grad_full(
        Y, z_ref, p, model, dt
    )
    strict["gz_ref_independent_inf"] = _fnum(float(np.max(np.abs(gz_ref))))
    block_fisher = _dense_block_once(p, model, dt, w_fisher, float(po["block_tol"]))
    block_exact = _dense_block_once(p, model, dt, w_ex, float(po["block_tol"]))
    Df, Ef = I.make_D_E(p, model, dt, w_fisher)
    Ls_f, Ys_f, invS_f, logdet_f_blk = m6._block_factor(Df, Ef, need_inv=True)
    Sigma_f, _ = m6._block_cov(invS_f, Ys_f)
    De, Ee = I.make_D_E(p, model, dt, w_ex)
    Ls_e, Ys_e, invS_e, logdet_e_blk = m6._block_factor(De, Ee, need_inv=True)
    Sigma_e, _ = m6._block_cov(invS_e, Ys_e)
    diff_sigma = Sigma_f - Sigma_e
    sigma_cmp = {
        "cov_rel_frob": _fnum(float(np.linalg.norm(diff_sigma) / max(np.linalg.norm(Sigma_e), 1e-12))),
        "cov_max_abs": _fnum(float(np.max(np.abs(diff_sigma)))),
        "max_abs_sigma_fisher": _fnum(float(np.max(np.abs(Sigma_f)))),
        "max_abs_sigma_exact": _fnum(float(np.max(np.abs(Sigma_e)))),
        "logdet_fisher": _fnum(float(logdet_f_blk)),
        "logdet_exact": _fnum(float(logdet_e_blk)),
        "logdet_diff_exact_minus_fisher": _fnum(float(logdet_e_blk - logdet_f_blk)),
    }
    old_at_ref = C.laplace_estep_general(
        Y, p, model, dt, z_init=z_ref, max_newton=500, tol=1e-9, lmax=lmax
    )
    sigma_cmp["old_est_sigma_vs_fisher_block_max_abs"] = _fnum(
        float(np.max(np.abs(np.asarray(old_at_ref["Sigma"]) - Sigma_f)))
    )
    sigma_cmp["old_est_at_ref_loglik_minus_strict_F"] = _fnum(
        float(old_at_ref["loglik"] - strict["F_ref"])
    )
    fz = _fixedz_analytic(Y, z_ref, p, model, dt, lmax)
    base_direct = I.direct_obj_grad(Y, p, model, dt, z_init=z_ref, need_grad=True)
    props_grad = base_direct["grads"]
    direct_logdet = base_direct["G_logdet"]
    logdet_diff_direct = max(
        float(np.max(np.abs(np.asarray(fz["G_logdet"][kk]) - np.asarray(direct_logdet[kk]))))
        for kk in PARAM_KEYS
    )
    fixed_grad_diff_direct = max(
        float(np.max(np.abs(np.asarray(fz["G_fixed"][kk]) - (np.asarray(props_grad[kk]) + 0.0))))
        for kk in PARAM_KEYS
    ) if False else None
    fz_meta = {
        "G_fixed_norms": {
            kk: _fnum(float(np.linalg.norm(fz["G_fixed"][kk]))) for kk in PARAM_KEYS
        },
        "G_logdet_norms": {
            kk: _fnum(float(np.linalg.norm(fz["G_logdet"][kk]))) for kk in PARAM_KEYS
        },
        "G_logdet_vs_direct_max_abs": _fnum(logdet_diff_direct),
        "logdet_fisher_analytic_vs_block_diff": _fnum(
            abs(float(fz["logdet"]) - float(logdet_f_blk))
        ),
        "base_direct_F_minus_strict_F_ref": _fnum(float(base_direct["F"] - strict["F_ref"])),
        "base_direct_est_newton_iters": int(base_direct["est"]["newton_iters"]),
        "base_direct_est_newton_converged": bool(base_direct["est"]["newton_converged"]),
    }
    fixedz_fd = _fixedz_fd_audit(
        Y, z_ref, p, fz["G_fixed"], fz["G_logdet"], model, po, key, position
    )
    profile_fd = _profile_fd_audit(
        Y, z_ref, p, props_grad, float(base_direct["F"]), model, po, key, position,
        do_cold=do_cold,
    )
    boundary = _boundary_info(p, fixedz_fd, profile_fd, po)
    raw_chain = None
    if do_raw and archive is not None:
        raw_chain = _raw_chain_compat(proto, p0i, key, p, Y, model, archive, animal=animal)
    mode_ok = bool(
        strict["converged"] is True
        and strict["gz_inf"] is not None
        and strict["gz_inf"] <= float(po["strict_mode_gz_tol"])
        and strict["iters"] <= int(po["strict_mode_maxiter"])
        and strict["F_ref_minus_F_base"] is not None
        and strict["F_ref_minus_F_base"] >= -1e-6
    )
    block_ok = bool(block_fisher["ok"] is True and block_exact["ok"] is True)
    checks = {
        "mode_ok": mode_ok,
        "block_ok": block_ok,
        "fixedz_ok": bool(fixedz_fd["fixedz_ok"]),
        "profile_ok": bool(profile_fd["profile_ok"]),
        "boundary_ok": bool(boundary["boundary_ok"]),
        "finite_ok": True,
    }
    doc = {
        "key": key,
        "animal": animal if animal is not None else key if not key.startswith("sim_d") else None,
        "position": position,
        "model": model,
        "shape": {"T": int(T), "k": int(k), "n": int(np.asarray(p["C"]).shape[0])},
        "old_mode": old,
        "strict_mode": strict,
        "hessian_checks": {
            "fisher": block_fisher,
            "exact": block_exact,
            "w_fisher_min": _fnum(float(np.min(w_fisher))),
            "w_fisher_max": _fnum(float(np.max(w_fisher))),
            "w_ex_min": _fnum(float(np.min(w_ex))),
            "w_ex_max": _fnum(float(np.max(w_ex))),
            "w_ex_negative_count": int(np.sum(w_ex < 0.0)),
            "sigma_fisher_vs_exact_inverse": sigma_cmp,
        },
        "fixedz_fd": fixedz_fd,
        "profile_fd": profile_fd,
        "boundary": boundary,
        "raw_chain_fd_compat": raw_chain,
        "raw_param_audit": fz_meta,
        "checks": checks,
        "seconds": _fnum(time.time() - t0),
    }
    doc["finite_ok"] = bool(K.all_finite(doc))
    doc["checks"]["finite_ok"] = doc["finite_ok"]
    doc["all_finite"] = bool(doc["finite_ok"])
    return doc


def _data_ok_extra(d: dict) -> bool:
    return bool(isinstance(d, dict) and d.get("ok") is True)


def _cell_checks(proto_info: dict, data_ok: bool, positions: dict, extra: dict,
                 archive: dict, key: str, reference_positions: dict | None = None) -> dict:
    po_audits = []
    for pos, aud in positions.items():
        po_audits.append((pos, aud))
    for animal, aud in extra.items():
        po_audits.append((f"extra_init:{animal}", aud))
    ref_audits = list((reference_positions or {}).values())
    mode_ok = all(a["checks"]["mode_ok"] is True for _, a in po_audits)
    block_ok = all(a["checks"]["block_ok"] is True for _, a in po_audits)
    fixedz_ok = all(a["checks"]["fixedz_ok"] is True for _, a in po_audits)
    profile_ok = all(a["checks"]["profile_ok"] is True for _, a in po_audits)
    boundary_ok = all(a["checks"]["boundary_ok"] is True for _, a in po_audits)
    finite_ok = bool(
        all(a["checks"]["finite_ok"] is True and a["all_finite"] is True for _, a in po_audits)
        and all(a["checks"]["finite_ok"] is True and a["all_finite"] is True for a in ref_audits)
        and K.all_finite(positions) and K.all_finite(extra) and K.all_finite(reference_positions or {})
    )
    arch_checks = archive.get("checks", {})
    old_checks = {
        "ok": arch_checks.get("ok"),
        "fd_ok": arch_checks.get("fd_ok"),
        "reference_ok": arch_checks.get("reference_ok"),
        "data_checks_ok": arch_checks.get("data_checks_ok"),
        "protocol_ok": arch_checks.get("protocol_ok"),
        "all_finite": arch_checks.get("all_finite"),
        "train_only": arch_checks.get("train_only"),
    }
    gates = {
        "O-PROTO": bool(proto_info.get("ok") is True),
        "O-DATA": bool(proto_info.get("ok") is True and data_ok is True),
        "O-MODE": bool(mode_ok),
        "O-BLOCK": bool(block_ok),
        "O-FIXEDZ": bool(fixedz_ok),
        "O-PROFILE": bool(profile_ok),
        "O-BOUNDARY": bool(boundary_ok),
        "O-FINITE": bool(finite_ok),
    }
    return {
        "protocol_ok": bool(proto_info.get("ok") is True),
        "data_ok": bool(data_ok),
        "mode_ok": bool(mode_ok),
        "block_ok": bool(block_ok),
        "fixedz_ok": bool(fixedz_ok),
        "profile_ok": bool(profile_ok),
        "boundary_ok": bool(boundary_ok),
        "finite_ok": bool(finite_ok),
        "reference_ok_recorded": True,
        "reference_ok_old": arch_checks.get("reference_ok"),
        "old_p0i_checks": old_checks,
        "gates": gates,
        "all_gates_pass": bool(all(gates.values())),
        "verdict": "PASS" if all(gates.values()) else "FAIL",
    }


def _i_data_attribution(proto: dict, key: str, setup: dict, archive: dict, data_check: dict) -> dict:
    checks = archive.get("checks", {})
    ref = archive.get("reference_inference", {})
    out = {
        "old_I_DATA_ok": checks.get("reference_ok"),
        "old_checks_reference_ok": checks.get("reference_ok"),
        "old_checks_fd_ok": checks.get("fd_ok"),
        "old_checks_ok": checks.get("ok"),
        "data_checks_ok": checks.get("data_checks_ok"),
        "archive_data_checks_ok": archive.get("data_checks", {}).get("ok"),
        "recomputed_data_checks_ok": data_check.get("ok"),
        "reference_inference": ref,
        "preserved_old_verdict": True,
        "not_a_new_gate_failure": True,
    }
    if key == "sim_d2":
        out.update({
            "sim_reference_inference_ok": ref.get("ok"),
            "sim_ess_min_fraction": ref.get("min_ess_fraction"),
            "sim_ess_min_fraction_threshold": ref.get("ess_min_fraction"),
            "sim_reference_logZ_mean": _fnum(ref.get("logZ_mean")),
            "sim_reference_laplace_error": _fnum(ref.get("laplace_error")),
            "data_loading_ok": bool(data_check.get("Y_finite") and data_check.get("shape_match_archive")),
            "attribution": (
                "I-DATA=false is the simulation reference-inference ESS/particle failure "
                "(reference_ok=false), not a data-loading failure; old P0-I FAIL is preserved."
            ),
        })
    else:
        out.update({
            "applicable": bool(ref.get("applicable")) if isinstance(ref, dict) else None,
            "reference_ok": ref.get("ok") if isinstance(ref, dict) else None,
            "reason": ref.get("reason") if isinstance(ref, dict) else None,
            "attribution": (
                "Real reference inference is not applicable (simulation-only d=1,2); "
                "P0-I real I-GRAD-FD=false is preserved and independently audited here."
            ),
        })
    return out


def _cell_doc(proto: dict, key: str) -> dict:
    po = proto["p0o"]
    p0i, p0i_proto_sha = _p0i_proto(proto)
    proto_info = K.sha_check_protocol(proto)
    setup = _load_setup(proto, key)
    Y = setup["Y"]
    init = setup["init"]
    model = setup["model"]
    archive_path = K.old_p0i_cell_path(key)
    archive = K.load_json(archive_path)
    archive_sha = K.sha_file(archive_path)
    data_check = _data_check_setup(proto, key, setup, archive)
    doc = _base_doc(SCHEMA_CELL)
    doc.update({
        "kind": setup["kind"],
        "key": key,
        "animal": setup["animal"],
        "model": model,
        "protocol_path": str(K.PROTOCOL_PATH),
        "protocol_sha256": proto_info.get("protocol_sha256"),
        "design_sha256": proto_info.get("design_sha256"),
        "protocol_checks": proto_info,
        "p0i_protocol_path": OLD_P0I_PROTOCOL_PATH,
        "p0i_protocol_sha256": p0i_proto_sha,
        "old_p0i_archive": {
            "path": archive_path,
            "sha256": archive_sha,
            "schema": archive.get("schema"),
            "checks": archive.get("checks"),
            "reference_inference": archive.get("reference_inference"),
            "reference_ok": archive.get("checks", {}).get("reference_ok"),
            "fd_checks_init": archive.get("fd_checks", {}).get("init"),
            "i3_not_run_reason": archive.get("i3_not_run_reason"),
            "read_only": True,
        },
        "data_checks": data_check,
        "i_data_attribution": _i_data_attribution(proto, key, setup, archive, data_check),
        "data_ok": bool(data_check.get("ok") is True),
        "positions": {},
        "reference_positions": {},
        "extra_init_animals": {},
        "init_animals_report": {},
        "all_finite": True,
    })
    positions = doc["positions"]
    positions["init"] = _position_audit(
        proto, key, "init", init, Y, model,
        animal=setup["animal"], archive=archive,
    )
    ref_positions = doc["reference_positions"]
    arm_positions = ["I0", "I1", "I2"]
    for arm in arm_positions:
        if arm not in archive.get("arms", {}):
            continue
        p_arm = I._canonical_params(archive["arms"][arm]["params"])
        positions[arm] = _position_audit(
            proto, key, arm, p_arm, Y, model,
            animal=setup["animal"], archive=archive,
        )
    if key.startswith("sim_d") and "I3" in archive.get("arms", {}):
        p_arm3 = I._canonical_params(archive["arms"]["I3"]["params"])
        ref_positions["I3"] = _position_audit(
            proto, key, "I3", p_arm3, Y, model,
            animal=setup["animal"], archive=archive,
        )
    extra = doc["extra_init_animals"]
    init_report = doc["init_animals_report"]
    if key == "ZM_2241":
        for animal in [str(a) for a in po["init_animals"]]:
            if animal == key:
                aud = positions["init"]
                dc = {
                    "animal": animal,
                    "Yfit_sha256": data_check.get("Yfit_sha256"),
                    "Yfit_sha_match_p0h": data_check.get("Yfit_sha_match_p0h"),
                    "Y_shape": data_check.get("Y_shape"),
                    "init_F_recomputed": data_check.get("init_F_recomputed"),
                    "ok": bool(data_check.get("ok")),
                }
                init_report[animal] = {"data_checks": dc, "in_positions": "init"}
                continue
            counts = K.load_animal_counts(animal)
            Y_a = np.asarray(counts["Yfit"], dtype=np.float64)
            rng_a = np.random.default_rng(C.seed_for(p0i["real_init_seed_prefix"], animal, model))
            init_a = C.init_general(Y_a, int(p0i["latent_dim_real"]), model, K.DT, K.LMAX, rng_a)
            init_a = I._canonical_params(init_a)
            dc_a = _extra_init_data_check(animal, Y_a, init_a, model)
            aud_a = _position_audit(
                proto, animal, "init", init_a, Y_a, model,
                animal=animal, do_cold=True, do_raw=True, archive=None,
            )
            # raw-chain compatibility for extra animals uses c0=||C|| without archive.
            aud_a["raw_chain_fd_compat"] = _raw_chain_compat(
                proto, p0i, animal, init_a, Y_a, model, archive=None, animal=animal
            )
            aud_a["animal"] = animal
            aud_a["checks"]["mode_ok"] = aud_a["checks"]["mode_ok"]
            aud_a["finite_ok"] = bool(K.all_finite(aud_a))
            aud_a["checks"]["finite_ok"] = aud_a["finite_ok"]
            aud_a["all_finite"] = aud_a["finite_ok"]
            extra[animal] = aud_a
            init_report[animal] = {"data_checks": dc_a, "in_extra_init_animals": True}
    # recompute all_finite including added raw compat.
    finite_ok = bool(
        K.all_finite(positions) and K.all_finite(extra) and K.all_finite(ref_positions)
        and all(a.get("all_finite") is True for a in positions.values())
        and all(a.get("all_finite") is True for a in extra.values())
        and all(a.get("all_finite") is True for a in ref_positions.values())
    )
    doc["all_finite"] = finite_ok
    checks = _cell_checks(
        proto_info, doc["data_ok"], positions, extra, archive, key,
        reference_positions=ref_positions,
    )
    checks["all_gates_pass"] = bool(all(checks["gates"].values()))
    checks["verdict"] = "PASS" if checks["all_gates_pass"] else "FAIL"
    doc["checks"] = checks
    return doc


# ---------------------------------------------------------------------------
# Validation and aggregation
# ---------------------------------------------------------------------------

def _recompute_audit_checks(aud: dict, po: dict) -> dict:
    strict = aud.get("strict_mode", {})
    old = aud.get("old_mode", {})
    gz = strict.get("gz_inf")
    iters = strict.get("iters")
    fminus = strict.get("F_ref_minus_F_base")
    mode_ok = bool(
        strict.get("converged") is True
        and gz is not None and math.isfinite(float(gz))
        and float(gz) <= float(po["strict_mode_gz_tol"])
        and iters is not None and int(iters) <= int(po["strict_mode_maxiter"])
        and fminus is not None and math.isfinite(float(fminus))
        and float(fminus) >= -1e-6
    )
    hc = aud.get("hessian_checks", {})
    bf = _recompute_block_once(hc.get("fisher", {}), float(po["block_tol"]))
    be = _recompute_block_once(hc.get("exact", {}), float(po["block_tol"]))
    block_ok = bool(bf["ok"] and be["ok"])
    fz = aud.get("fixedz_fd", {})
    tol = float(po["fixedz_tol"])
    floor_min = float(po["floor_safe_min_eig"])
    any_fz = False
    fz_mismatch = False
    for eps_doc in fz.get("eps_grid", {}).values():
        ok_eps = bool(
            eps_doc.get("floor_safe") is True
            and eps_doc.get("min_q_eig") is not None and float(eps_doc["min_q_eig"]) > floor_min
            and eps_doc.get("min_v0_eig") is not None and float(eps_doc["min_v0_eig"]) > floor_min
            and eps_doc.get("floor_triggered_any") is False
            and eps_doc.get("max_grad_rel_frob") is not None
            and float(eps_doc["max_grad_rel_frob"]) <= tol
            and eps_doc.get("max_logdet_rel_frob") is not None
            and float(eps_doc["max_logdet_rel_frob"]) <= tol
            and eps_doc.get("random_dirs", {}).get("max_rel_err") is not None
            and float(eps_doc["random_dirs"]["max_rel_err"]) <= tol
        )
        if eps_doc.get("pass_eps") is not None and bool(eps_doc.get("pass_eps")) != ok_eps:
            fz_mismatch = True
        if ok_eps:
            any_fz = True
    fixedz_ok = bool(any_fz and not fz_mismatch and fz.get("fixedz_ok") == any_fz)
    prof = aud.get("profile_fd", {})
    ptol = float(po["profile_tol"])
    any_prof = False
    any_prof_mismatch = False
    for eps_doc in prof.get("eps_grid", {}).values():
        ok_eps = bool(
            eps_doc.get("floor_safe") is True
            and eps_doc.get("min_q_eig") is not None and float(eps_doc["min_q_eig"]) > floor_min
            and eps_doc.get("min_v0_eig") is not None and float(eps_doc["min_v0_eig"]) > floor_min
            and eps_doc.get("floor_triggered_any") is False
            and eps_doc.get("max_grad_rel_frob") is not None
            and float(eps_doc["max_grad_rel_frob"]) <= ptol
        )
        if eps_doc.get("pass_eps") is not None and bool(eps_doc.get("pass_eps")) != ok_eps:
            any_prof_mismatch = True
        if ok_eps:
            any_prof = True
    profile_ok = bool(any_prof and not any_prof_mismatch)
    bnd = aud.get("boundary", {})
    boundary_ok = bool(_boundary_complete(bnd) and bnd.get("boundary_ok") is True)
    finite_ok = bool(
        aud.get("finite_ok") is True and aud.get("all_finite") is True
        and _all_finite_strict(aud)
    )
    return {
        "mode_ok": mode_ok,
        "block_ok": block_ok,
        "fixedz_ok": fixedz_ok,
        "profile_ok": profile_ok,
        "boundary_ok": boundary_ok,
        "finite_ok": finite_ok,
        "block_fisher_ok": bf["ok"],
        "block_exact_ok": be["ok"],
    }


def _all_finite_strict(obj) -> bool:
    if isinstance(obj, dict):
        return all(_all_finite_strict(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite_strict(v) for v in obj)
    if isinstance(obj, (float, np.floating)):
        return bool(math.isfinite(float(obj)))
    return True


def _recompute_block_once(blk: dict, tol: float) -> dict:
    try:
        logdet_scaled = float(blk["logdet_scaled_diff"])
        solve_rel = float(blk["solve_rel_frob"])
        solve_scaled = float(blk["solve_max_scaled"])
        cov_rel = float(blk["cov_rel_frob"])
        cov_scaled = float(blk["cov_max_scaled"])
        ok = bool(
            np.isfinite([logdet_scaled, solve_rel, solve_scaled, cov_rel, cov_scaled]).all()
            and logdet_scaled <= tol and solve_rel <= tol and solve_scaled <= tol
            and cov_rel <= tol and cov_scaled <= tol
        )
    except Exception:
        ok = False
    return {"ok": ok}


def _validate_audit(aud: dict, po: dict, tag: str) -> dict:
    errors = []
    req = ("old_mode", "strict_mode", "hessian_checks", "fixedz_fd",
           "profile_fd", "boundary", "checks", "finite_ok", "all_finite")
    for k in req:
        if k not in aud:
            errors.append(f"{tag}: missing {k}")
    if errors:
        return {"ok": False, "errors": errors, "checks": None}
    rec = _recompute_audit_checks(aud, po)
    dec = aud.get("checks", {})
    for k in ("mode_ok", "block_ok", "fixedz_ok", "profile_ok", "boundary_ok", "finite_ok"):
        if dec.get(k) is not rec[k]:
            errors.append(f"{tag}: declared {k}={dec.get(k)} != recomputed {rec[k]}")
    if aud.get("finite_ok") is not bool(rec["finite_ok"]):
        errors.append(f"{tag}: finite_ok top mismatch")
    if aud.get("all_finite") is not bool(rec["finite_ok"]):
        errors.append(f"{tag}: all_finite mismatch")
    if not _all_finite_strict(aud):
        errors.append(f"{tag}: non-finite/None value present")
    return {"ok": len(errors) == 0, "errors": errors, "checks": rec}


def _validate_cell(doc: dict, proto: dict) -> dict:
    po = proto["p0o"]
    proto_info = K.sha_check_protocol(proto)
    errors = []
    checks = {}
    checks["schema"] = doc.get("schema") == SCHEMA_CELL
    checks["scored_false"] = doc.get("scored") is False
    checks["promotion_none"] = doc.get("promotion") == "none"
    checks["hold"] = bool(
        doc.get("real_panel_joint_fit_authorized") is False
        and doc.get("real_panel_joint_fit_executed") is False
    )
    checks["protocol_ok"] = bool(
        proto_info.get("ok") is True
        and doc.get("protocol_checks", {}).get("ok") is True
    )
    checks["finite"] = bool(doc.get("all_finite") is True and _all_finite_strict(doc))
    if doc.get("key") not in [str(k) for k in po["keys"]]:
        errors.append("invalid key")
    if doc.get("key") == "ZM_2241":
        expected_animals = set(str(a) for a in po["init_animals"])
        init_report = doc.get("init_animals_report", {})
        if set(init_report.keys()) != expected_animals:
            errors.append("init_animals_report coverage mismatch")
        extra = doc.get("extra_init_animals", {})
        if set(extra.keys()) != expected_animals - {"ZM_2241"}:
            errors.append("extra_init_animals coverage mismatch")
        for a, item in init_report.items():
            if not _data_ok_extra(item.get("data_checks", {})):
                errors.append(f"init animal {a} data check failed")
        if not bool(doc.get("data_ok") is True):
            errors.append("cell data_ok false")
        if not bool(doc.get("data_checks", {}).get("ok") is True):
            errors.append("data_checks.ok false")
    archive = K.load_json(K.old_p0i_cell_path(doc.get("key", "")))
    old_checks = doc.get("checks", {}).get("old_p0i_checks", {})
    for k in ("ok", "fd_ok", "reference_ok", "data_checks_ok", "protocol_ok", "all_finite", "train_only"):
        if old_checks.get(k) != archive.get("checks", {}).get(k):
            errors.append(f"old_p0i_checks {k} mismatch with archive")
    if doc.get("checks", {}).get("reference_ok_old") != archive.get("checks", {}).get("reference_ok"):
        errors.append("reference_ok_old mismatch")
    if doc.get("checks", {}).get("reference_ok_recorded") is not True:
        errors.append("reference_ok_recorded not true")
    attr = doc.get("i_data_attribution", {})
    if attr.get("preserved_old_verdict") is not True or attr.get("not_a_new_gate_failure") is not True:
        errors.append("i_data_attribution preservation flags missing")
    if doc.get("key") == "sim_d2":
        if attr.get("old_I_DATA_ok") is not archive.get("checks", {}).get("reference_ok"):
            errors.append("sim I-DATA attribution mismatch")
        if attr.get("old_I_DATA_ok") is not False:
            errors.append("sim I-DATA old reference_ok should remain false")
    audit_results = {}
    for pos, aud in doc.get("positions", {}).items():
        res = _validate_audit(aud, po, f"{doc.get('key')}:{pos}")
        audit_results[f"positions:{pos}"] = res
        if not res["ok"]:
            errors.extend(res["errors"])
    for pos, aud in doc.get("reference_positions", {}).items():
        res = _validate_audit(aud, po, f"{doc.get('key')}:reference:{pos}")
        audit_results[f"reference_positions:{pos}"] = res
        if not res["ok"]:
            errors.extend(res["errors"])
    for animal, aud in doc.get("extra_init_animals", {}).items():
        res = _validate_audit(aud, po, f"{doc.get('key')}:extra_init:{animal}")
        audit_results[f"extra_init:{animal}"] = res
        if not res["ok"]:
            errors.extend(res["errors"])
    if doc.get("key") == "sim_d2" and "I3" in archive.get("arms", {}):
        if "I3" not in doc.get("reference_positions", {}):
            errors.append("sim_d2 reference_positions missing I3")
        if "I3" in doc.get("positions", {}):
            errors.append("sim_d2 I3 must be reference-only, not gated in positions")
    gate_aud = list(doc.get("positions", {}).values()) + list(doc.get("extra_init_animals", {}).values())
    all_aud = gate_aud + list(doc.get("reference_positions", {}).values())
    recomputed_cell = {
        "mode_ok": bool(gate_aud and all(a["checks"]["mode_ok"] is True for a in gate_aud)),
        "block_ok": bool(gate_aud and all(a["checks"]["block_ok"] is True for a in gate_aud)),
        "fixedz_ok": bool(gate_aud and all(a["checks"]["fixedz_ok"] is True for a in gate_aud)),
        "profile_ok": bool(gate_aud and all(a["checks"]["profile_ok"] is True for a in gate_aud)),
        "boundary_ok": bool(gate_aud and all(a["checks"]["boundary_ok"] is True for a in gate_aud)),
        "finite_ok": bool(all_aud and all(a["checks"]["finite_ok"] is True for a in all_aud)),
    }
    cchecks = doc.get("checks", {})
    for k in ("mode_ok", "block_ok", "fixedz_ok", "profile_ok", "boundary_ok", "finite_ok"):
        if cchecks.get(k) is not recomputed_cell[k]:
            errors.append(f"cell {k} mismatch recomputed")
    gates_rec = {
        "O-PROTO": bool(proto_info.get("ok") is True),
        "O-DATA": bool(proto_info.get("ok") is True and doc.get("data_ok") is True),
        "O-MODE": recomputed_cell["mode_ok"],
        "O-BLOCK": recomputed_cell["block_ok"],
        "O-FIXEDZ": recomputed_cell["fixedz_ok"],
        "O-PROFILE": recomputed_cell["profile_ok"],
        "O-BOUNDARY": recomputed_cell["boundary_ok"],
        "O-FINITE": recomputed_cell["finite_ok"],
    }
    checks["gates_match"] = doc.get("checks", {}).get("gates") == gates_rec
    checks["verdict_match"] = doc.get("checks", {}).get("verdict") == (
        "PASS" if all(gates_rec.values()) else "FAIL"
    )
    checks["declared_consistent"] = len(errors) == 0
    all_pass = bool(
        checks["schema"] and checks["scored_false"] and checks["promotion_none"]
        and checks["hold"] and checks["protocol_ok"] and checks["finite"]
        and checks["gates_match"] and checks["verdict_match"]
        and checks["declared_consistent"]
        and all(r["ok"] for r in audit_results.values())
    )
    return {
        "schema": "magi_hg.p0o.cell_validation.v1",
        "key": doc.get("key"),
        "checks": checks,
        "audit_results": audit_results,
        "errors": errors,
        "all_checks_pass": bool(all_pass),
    }


def _all_keys(proto: dict) -> list[str]:
    return [str(k) for k in proto["p0o"]["keys"]]


def _collect_audits(cells: dict) -> list[tuple[str, dict, bool]]:
    out = []
    for key, cell in cells.items():
        for pos, aud in cell.get("positions", {}).items():
            out.append((f"{key}:{pos}", aud, False))
        for pos, aud in cell.get("reference_positions", {}).items():
            out.append((f"{key}:ref:{pos}", aud, True))
        for animal, aud in cell.get("extra_init_animals", {}).items():
            out.append((f"{animal}:init", aud, False))
    return out


def _aggregate_vals(proto: dict) -> dict:
    proto_info = K.sha_check_protocol(proto)
    po = proto["p0o"]
    keys = _all_keys(proto)
    cells = {}
    missing = []
    for key in keys:
        p = f"{CELL_DIR}/{key}_p0o_gradient_mode_audit_cell.json"
        if not (K.ROOT / p).is_file():
            missing.append(p)
            continue
        doc = K.load_json(p)
        cells[key] = {
            "path": p, "sha256": K.sha_file(p),
            "kind": doc.get("kind"), "checks": doc.get("checks"),
            "all_finite": doc.get("all_finite"),
            "data_ok": doc.get("data_ok"),
            "data_checks": doc.get("data_checks"),
            "old_p0i_checks": doc.get("checks", {}).get("old_p0i_checks"),
            "i_data_attribution": doc.get("i_data_attribution"),
            "positions": doc.get("positions", {}),
            "reference_positions": doc.get("reference_positions", {}),
            "extra_init_animals": doc.get("extra_init_animals", {}),
            "init_animals_report": doc.get("init_animals_report", {}),
        }
    audits = _collect_audits({k: v for k, v in cells.items()})
    gate_audits = [(t, a) for t, a, is_ref in audits if not is_ref]
    mode_ok = bool(gate_audits and all(a["checks"].get("mode_ok") is True for _, a in gate_audits))
    block_ok = bool(gate_audits and all(a["checks"].get("block_ok") is True for _, a in gate_audits))
    fixedz_ok = bool(gate_audits and all(a["checks"].get("fixedz_ok") is True for _, a in gate_audits))
    profile_ok = bool(gate_audits and all(a["checks"].get("profile_ok") is True for _, a in gate_audits))
    boundary_ok = bool(gate_audits and all(a["checks"].get("boundary_ok") is True for _, a in gate_audits))
    finite_ok = bool(
        audits and all(a.get("all_finite") is True for _, a, _ in audits)
        and all(c.get("all_finite") is True for c in cells.values())
        and all(c.get("checks", {}).get("finite_ok") is True for c in cells.values())
    )
    data_ok = bool(
        not missing
        and len(cells) == len(keys)
        and all(c.get("data_ok") is True for c in cells.values())
        and all(c.get("data_checks", {}).get("ok") is True for c in cells.values())
    )
    if "ZM_2241" in cells:
        init_report = cells["ZM_2241"].get("init_animals_report", {})
        data_ok = data_ok and bool(
            set(init_report.keys()) == set(str(a) for a in po["init_animals"])
            and all(_data_ok_extra(v.get("data_checks", {})) for v in init_report.values())
        )
    if "sim_d2" in cells:
        old_checks = cells["sim_d2"].get("old_p0i_checks", {})
        attr = cells["sim_d2"].get("i_data_attribution", {})
        data_ok = data_ok and bool(
            old_checks.get("ok") is False
            and old_checks.get("reference_ok") is False
            and attr.get("preserved_old_verdict") is True
        )
    gates = {
        "O-PROTO": bool(proto_info.get("ok") is True),
        "O-DATA": bool(data_ok),
        "O-MODE": mode_ok,
        "O-BLOCK": block_ok,
        "O-FIXEDZ": fixedz_ok,
        "O-PROFILE": profile_ok,
        "O-BOUNDARY": boundary_ok,
        "O-FINITE": finite_ok,
    }
    gate_details = {}
    reference_details = {}
    for tag, aud, is_ref in audits:
        d = {"mode_ok": aud["checks"].get("mode_ok"),
             "block_ok": aud["checks"].get("block_ok"),
             "fixedz_ok": aud["checks"].get("fixedz_ok"),
             "profile_ok": aud["checks"].get("profile_ok"),
             "boundary_ok": aud["checks"].get("boundary_ok")}
        if not d["mode_ok"]:
            st = aud.get("strict_mode", {})
            d["mode"] = {"gz_inf": st.get("gz_inf"), "iters": st.get("iters"),
                         "F_ref_minus_F_base": st.get("F_ref_minus_F_base")}
        if not d["fixedz_ok"]:
            d["fixedz_selected_eps"] = aud.get("fixedz_fd", {}).get("selected_eps")
            d["fixedz_passing_eps"] = aud.get("fixedz_fd", {}).get("passing_eps")
        if not d["profile_ok"]:
            d["profile_selected_eps"] = aud.get("profile_fd", {}).get("selected_eps")
            d["profile_passing_eps"] = aud.get("profile_fd", {}).get("passing_eps")
        if not d["block_ok"]:
            hc = aud.get("hessian_checks", {})
            d["block_fisher"] = hc.get("fisher")
            d["block_exact"] = hc.get("exact")
        if is_ref:
            reference_details[tag] = d
        else:
            gate_details[tag] = d
    doc = _base_doc(SCHEMA_SCORE)
    doc.update({
        "protocol_path": str(K.PROTOCOL_PATH),
        "protocol_sha256": proto_info.get("protocol_sha256"),
        "design_sha256": proto_info.get("design_sha256"),
        "protocol_checks": proto_info,
        "cells": {k: {kk: vv for kk, vv in v.items() if kk not in (
            "positions", "reference_positions", "extra_init_animals")} for k, v in cells.items()},
        "missing_cells": missing,
        "n_audit_positions": len(gate_audits),
        "audit_position_tags": [t for t, _ in gate_audits],
        "n_reference_positions": len(audits) - len(gate_audits),
        "reference_position_tags": [t for t, _, is_ref in audits if is_ref],
        "gates": gates,
        "gate_details": gate_details,
        "reference_details": reference_details,
        "all_gates_pass": bool(all(gates.values())),
        "verdict": "PASS" if all(gates.values()) else "FAIL",
        "old_p0i_fail_preserved": bool(
            "sim_d2" in cells
            and cells["sim_d2"].get("old_p0i_checks", {}).get("ok") is False
            and cells["sim_d2"].get("old_p0i_checks", {}).get("reference_ok") is False
        ),
        "i_data_attribution_recorded": bool(
            all("i_data_attribution" in c for c in cells.values())
        ),
        "all_finite": bool(K.all_finite(cells) and K.all_finite(gates)),
    })
    return doc


def cmd_check(proto: dict) -> None:
    info = K.sha_check_protocol(proto)
    missing = []
    for key in _all_keys(proto):
        p = K.old_p0i_cell_path(key)
        if not (K.ROOT / p).is_file():
            missing.append(p)
    print(json.dumps({
        "protocol_ok": info.get("ok"),
        "protocol_sha256": info.get("protocol_sha256"),
        "design_sha256": info.get("design_sha256"),
        "missing_p0i_cells": missing,
        "failed_checks": [k for k, v in info.get("checks", {}).items() if not v],
    }, indent=2, default=str))


def _cell_path(key: str) -> str:
    return f"{CELL_DIR}/{key}_p0o_gradient_mode_audit_cell.json"


def cmd_cell(proto: dict, key: str) -> None:
    if key not in _all_keys(proto):
        raise SystemExit(f"invalid key {key}")
    doc = _cell_doc(proto, key)
    val = _validate_cell(doc, proto)
    _write_json_safe(_cell_path(key), doc)
    print(json.dumps({
        "key": key, "path": _cell_path(key),
        "checks": doc.get("checks"), "all_finite": doc.get("all_finite"),
        "validation": val["all_checks_pass"], "validation_errors": val["errors"],
    }, indent=2, default=str))


def cmd_cells(proto: dict) -> None:
    for key in _all_keys(proto):
        cmd_cell(proto, key)


def cmd_aggregate(proto: dict) -> None:
    doc = _aggregate_vals(proto)
    _write_json_safe(SCORE_PATH, doc)
    print(json.dumps({
        "path": SCORE_PATH, "verdict": doc["verdict"], "gates": doc["gates"],
        "gate_details": doc["gate_details"],
    }, indent=2, default=str))


def cmd_validate(proto: dict) -> None:
    proto_info = K.sha_check_protocol(proto)
    keys = _all_keys(proto)
    fails = []
    cell_results = {}
    for key in keys:
        p = _cell_path(key)
        if not (K.ROOT / p).is_file():
            fails.append(f"missing cell {p}")
            continue
        doc = K.load_json(p)
        val = _validate_cell(doc, proto)
        cell_results[key] = val
        if not val["all_checks_pass"]:
            fails.append(f"cell {key} validation failed: {val['errors']}")
    score_path = K.ROOT / SCORE_PATH
    if not score_path.is_file():
        fails.append(f"missing score {SCORE_PATH}")
        score = {}
        recomputed = {}
    else:
        score = K.load_json(SCORE_PATH)
        recomputed = _aggregate_vals(proto)
    score_checks = {
        "schema": score.get("schema") == SCHEMA_SCORE,
        "scored_false": score.get("scored") is False,
        "promotion_none": score.get("promotion") == "none",
        "hold": bool(
            score.get("real_panel_joint_fit_authorized") is False
            and score.get("real_panel_joint_fit_executed") is False
        ),
        "all_finite": bool(score.get("all_finite") is True and _all_finite_strict(score))
        if score else False,
        "protocol_ok": bool(
            proto_info.get("ok") is True
            and score.get("protocol_checks", {}).get("ok") is True
        ) if score else False,
        "gates_match": bool(score and score.get("gates") == recomputed.get("gates")),
        "verdict_match": bool(score and score.get("verdict") == recomputed.get("verdict")),
        "cell_sha_match": bool(
            score and recomputed
            and set(score.get("cells", {}).keys()) == set(recomputed.get("cells", {}).keys())
            and all(
                score["cells"][k].get("path") == recomputed["cells"][k].get("path")
                and score["cells"][k].get("sha256") == recomputed["cells"][k].get("sha256")
                for k in recomputed.get("cells", {})
            )
        ),
        "i_data_attribution_recorded": bool(
            score and score.get("i_data_attribution_recorded") is True
        ),
    }
    all_pass = bool(all(score_checks.values()) and not fails)
    doc = _base_doc(SCHEMA_VALIDATION)
    doc.update({
        "protocol_path": str(K.PROTOCOL_PATH),
        "protocol_sha256": proto_info.get("protocol_sha256"),
        "design_sha256": proto_info.get("design_sha256"),
        "protocol_checks": proto_info,
        "cell_results": cell_results,
        "score_checks": score_checks,
        "fails": fails,
        "all_checks_pass": all_pass,
    })
    doc["all_finite"] = bool(_all_finite_strict(doc))
    _write_json_safe(VALIDATION_PATH, doc)
    print(json.dumps({
        "path": VALIDATION_PATH, "all_checks_pass": all_pass,
        "score_checks": score_checks, "fails": fails,
    }, indent=2, default=str))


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
