"""Bridge v1 B1: gradient, Fisher/Exact objective, and AD vs block audit.

New Bridge file only.  Uses frozen Bridge protocol and read-only legacy cells.
No legacy thresholds, results, or archives are modified.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.magi_hg_round import nrc_bridge_common as B
from experiments.magi_hg_round import nrc_v1_common as N
from experiments.magi_hg_round import nrc_v1_laplace_ref as L
from experiments.magi_hg_round import p0i_laplace_direct as P

SCORE_PATH = "results/magi_hg/nrc_bridge_b1_score.json"
VALIDATION_PATH = "results/magi_hg/nrc_bridge_b1_validation.json"
OLD_P0O_SCORE = "results/magi_hg/p0o_gradient_mode_audit_score.json"
SCHEMA = "magi_hg.nrc_bridge.b1.score.v1"
VAL_SCHEMA = "magi_hg.nrc_bridge.b1.validation.v1"
COMPLIANCE = {
    "scored": False,
    "promotion": "none",
    "real_panel_joint_fit_authorized": False,
    "real_panel_joint_fit_executed": False,
}
BLOCK_SLICES = {
    "A": (0, 16),
    "Q": (16, 26),
    "V0": (26, 36),
    "mu0": (36, 40),
    "C": (40, 88),
    "b": (88, 100),
}
DIRECTION_LABELS = ["A", "Q", "V0", "mu0", "C", "b", "full"]
ATTRIBUTE_ORDER = ["A", "Q", "V0", "C", "b", "mu0"]
OLD_MODE_NOISE_DISCLOSURE = (
    "Old p0i_laplace_direct.direct_obj_grad E-step Newton stops on step "
    "max|delta|<tol (not gradient norm), and its last half-step is not rejected "
    "after the inner loop; old-mode z/F/logdet therefore carry old-mode numerical "
    "noise. Old P0-O reported values and FAIL statuses are preserved read-only."
)


def _num(x):
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _arr(x):
    return np.asarray(x, dtype=np.float64)


def _mode_meta(ms: dict, ok: bool = True, error: str | None = None) -> dict:
    return {
        "ok": bool(ok),
        "error": error,
        "logjoint": _num(ms.get("logjoint")),
        "gz_inf": _num(ms.get("gz_inf")),
        "gz_l2": _num(ms.get("gz_l2")),
        "iters": int(ms.get("iters", 0)),
        "accepted_steps": int(ms.get("accepted_steps", 0)),
        "converged": bool(ms.get("converged", False)),
        "indefinite": bool(ms.get("indefinite", False)),
        "indefinite_detail": str(ms.get("indefinite_detail", "")),
        "exact_hessian_spd": (bool(ms["exact_hessian_spd"])
                              if "exact_hessian_spd" in ms else (not bool(ms.get("indefinite", False)))),
        "fisher_hessian_spd": (bool(ms["fisher_hessian_spd"])
                               if "fisher_hessian_spd" in ms else None),
        "solver": str(ms.get("solver", "")),
    }


def _objective_at_mode(theta: np.ndarray, z: torch.Tensor, Y_t: torch.Tensor,
                       corr: str, k: int = 4, n: int = 12, dt: float = 0.25,
                       T: int = 440) -> dict:
    try:
        th_t = torch.as_tensor(np.asarray(theta, dtype=np.float64), dtype=torch.float64)
        par = N.unpack_params(th_t, k, n, "E1")
        zz = z.reshape(T, k)
        bc = L.block_components(Y_t, zz, par, "E1", dt, corr)
        ld = L.block_logdet(bc["D"], bc["U"], bc["L"])
        lj = float(bc["logjoint"])
        gz = float(bc["grad"].abs().max())
        F = lj - 0.5 * ld + 0.5 * T * k * B.TWO_PI_LOG
        out = {
            "ok": True, "error": None,
            "logjoint": _num(lj), "logdet": _num(ld), "F": _num(F),
            "gz_inf": _num(gz), "corr": corr,
        }
        if not (math.isfinite(F) and math.isfinite(ld) and math.isfinite(lj)):
            out["ok"] = False
            out["error"] = "nonfinite objective/logdet/logjoint"
        return out
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}:{str(exc)[:200]}",
                "logjoint": None, "logdet": None, "F": None, "gz_inf": None,
                "corr": corr}


def _solve_eval(theta: np.ndarray, mode: str, Y_t: torch.Tensor, z_init: np.ndarray,
                T: int = 440) -> dict:
    try:
        if mode == "exact":
            ms = B.solve_mode_exact(theta, Y_t, z_init=z_init)
            corr = "exact"
        elif mode == "fisher":
            ms = B.solve_mode_fisher(theta, Y_t, z_init=z_init)
            corr = "fisher"
        else:
            raise ValueError(f"unsupported mode {mode}")
        obj = _objective_at_mode(theta, ms["z"], Y_t, corr, T=T)
        out = _mode_meta(ms)
        out.update(obj)
        out["mode"] = mode
        out["F"] = obj.get("F")
        out["logdet"] = obj.get("logdet")
        if mode == "exact":
            out["exact_hessian_spd"] = bool(out.get("exact_hessian_spd", False))
        out["ok"] = bool(out.get("ok", False) and math.isfinite(out.get("F") or math.nan))
        return out
    except Exception as exc:
        return {
            "ok": False, "error": f"{type(exc).__name__}:{str(exc)[:200]}",
            "mode": mode, "F": None, "logdet": None, "logjoint": None,
            "gz_inf": None, "iters": 0, "converged": False, "indefinite": True,
            "exact_hessian_spd": False, "fisher_hessian_spd": None,
        }


def _fixed_eval(theta: np.ndarray, z: np.ndarray, Y_t: torch.Tensor, corr: str,
                T: int = 440) -> dict:
    z_t = torch.as_tensor(np.asarray(z, dtype=np.float64), dtype=torch.float64)
    return _objective_at_mode(theta, z_t, Y_t, corr, T=T)


def _packed_old_grads(old: dict) -> np.ndarray:
    return B.pack_grads_full_to_packed(old["grads"], 4, 12, "E1")


def _dir_slices(label: str):
    if label == "full":
        return (0, 100)
    return BLOCK_SLICES[label]


def _make_direction(prefix: str, arm: str, label: str) -> tuple[np.ndarray, int]:
    seed = int(N.seed_for(prefix, arm, label))
    rng = np.random.default_rng(seed)
    i0, i1 = _dir_slices(label)
    dim = i1 - i0
    v = rng.standard_normal(dim)
    nv = float(np.linalg.norm(v))
    if not math.isfinite(nv) or nv <= 0.0:
        raise RuntimeError(f"degenerate direction draw {arm}/{label}")
    v = v / nv
    d = np.zeros(100, dtype=np.float64)
    d[i0:i1] = v
    return d, seed


def _theta_feasibility(theta: np.ndarray, Y_t: torch.Tensor) -> dict:
    p = N.unpack_params(torch.as_tensor(theta, dtype=torch.float64), 4, 12, "E1")
    out = {"feasible": False, "error": None}
    try:
        A = p["A"].detach().numpy().astype(np.float64)
        Q = p["Q"].detach().numpy().astype(np.float64)
        V0 = p["V0"].detach().numpy().astype(np.float64)
        mu0 = p["mu0"].detach().numpy().astype(np.float64)
        C = p["C"].detach().numpy().astype(np.float64)
        b = p["b"].detach().numpy().astype(np.float64)
        sym_q = float(np.max(np.abs(Q - Q.T)))
        sym_v = float(np.max(np.abs(V0 - V0.T)))
        all_fin = bool(np.all(np.isfinite(theta)) and np.all(np.isfinite(Q))
                       and np.all(np.isfinite(V0)) and np.all(np.isfinite(A))
                       and np.all(np.isfinite(C)) and np.all(np.isfinite(b))
                       and np.all(np.isfinite(mu0)))
        qe = np.linalg.eigvalsh(0.5 * (Q + Q.T))
        ve = np.linalg.eigvalsh(0.5 * (V0 + V0.T))
        qmin = float(np.min(qe))
        vmin = float(np.min(ve))
        out.update({
            "Q_sym_max_abs": _num(sym_q), "V0_sym_max_abs": _num(sym_v),
            "Q_min_eig": _num(qmin), "V0_min_eig": _num(vmin),
            "Q_max_eig": _num(np.max(qe)), "V0_max_eig": _num(np.max(ve)),
            "all_params_finite": all_fin,
            "feasible": bool(all_fin and sym_q == 0.0 and sym_v == 0.0
                             and qmin > 0.0 and vmin > 0.0),
        })
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}:{str(exc)[:200]}"
    return out


def _boundary_audit(p0o_pos: dict, arm: str) -> dict:
    bd = p0o_pos.get("boundary", {})
    fields = [
        "boundary_ok", "b_bound_count", "b_clip_bound", "b_max", "b_min",
        "mu0_abs_max", "fixedz_floor_triggered_eps_count",
        "profile_floor_triggered_eps_count", "floor_triggered_base",
        "fixedz_perturbed_min_q_eig", "fixedz_perturbed_min_v0_eig",
        "profile_perturbed_min_q_eig", "profile_perturbed_min_v0_eig",
        "q_min_eig", "v0_min_eig", "q_max_eig", "v0_max_eig",
        "A_frob", "A_sigma_max", "C_frob",
    ]
    out = {k: (bool(bd[k]) if isinstance(bd.get(k), (bool, np.bool_)) else _num(bd.get(k))
               if k in bd else None) for k in fields}
    out["raw_boundary"] = B.json_native(bd)
    out["boundary_source"] = "read_only p0o positions[arm]['boundary']"
    out["fixedz_fd"] = B.json_native(p0o_pos.get("fixedz_fd", {}))
    out["profile_fd"] = B.json_native(p0o_pos.get("profile_fd", {}))
    out["interpretation"] = (
        "Read-only boundary/floor audit. I0 has low V0 floor-perturbed eigenvalue "
        "and boundary floor triggers; this is flagged separately and is not "
        "interpreted as unconstrained interior truth."
        if arm == "I0" else
        "Read-only boundary/floor audit for I2; all eigenvalues are interior "
        "and no floor trigger was recorded in the legacy cell."
    )
    return out


def _arm_run(arm: str, protocol: dict, p0i: dict, p0o: dict, Yfit: np.ndarray,
             Y_t: torch.Tensor, old_p0o_score: dict, old_p0o_score_sha: str,
             T: int = 440) -> dict:
    b1 = protocol["b1"]
    params = p0i["arms"][arm]["params"]
    theta = np.asarray(N.pack_params(params, "E1"), dtype=np.float64).reshape(-1)
    z_strict = np.asarray(p0o["positions"][arm]["strict_mode"]["z"], dtype=np.float64)
    z_strict_sha = B.raw_float64_sha(z_strict)
    z_strict_sha_expected = b1["strict_z_sha"][arm]
    p0o_z_sha = p0o["positions"][arm]["strict_mode"].get("z_sha256")
    strict_z_ok = bool(
        z_strict.shape == (T, 4) and z_strict_sha == z_strict_sha_expected
        and (p0o_z_sha is None or p0o_z_sha == z_strict_sha)
        and bool(np.all(np.isfinite(z_strict)))
    )
    theta_sha = B.raw_float64_sha(theta)

    # Baseline fixed strict z objective, separating Fisher and Exact.
    fixed_fisher = _fixed_eval(theta, z_strict, Y_t, "fisher", T=T)
    fixed_exact = _fixed_eval(theta, z_strict, Y_t, "exact", T=T)
    # Re-solved objective of each mode from strict z.
    mode_exact = _solve_eval(theta, "exact", Y_t, z_strict, T=T)
    mode_fisher = _solve_eval(theta, "fisher", Y_t, z_strict, T=T)
    p0o_ref = b1["old_p0o_reference"][arm]
    p0o_strict = p0o["positions"][arm]["strict_mode"]
    p0o_old_mode = p0o["positions"][arm]["old_mode"]

    # Legacy direct_obj_grad call (old Fisher-Laplace reference).
    old = P.direct_obj_grad(Yfit.astype(np.float64), params, "E1", 0.25,
                            z_init=z_strict, need_grad=True)
    old_est = old.get("est", {})
    old_z = np.asarray(old["z"], dtype=np.float64)
    old_gpack = _packed_old_grads(old)
    old_gz_inf = float(np.max(np.abs(np.asarray(old["gz"], dtype=np.float64))))
    old_z_sha = B.raw_float64_sha(old_z)
    old_direct = {
        "F": _num(old.get("F")),
        "logjoint": _num(old_est.get("logjoint")),
        "logdet": _num(old_est.get("logdet")),
        "min_sigma_eig": _num(old_est.get("min_sigma_eig")),
        "newton_iters": int(old_est.get("newton_iters", 0)),
        "newton_converged": bool(old_est.get("newton_converged", False)),
        "est_mode": old_est.get("mode"),
        "z_shape": list(old_z.shape),
        "z_sha256": old_z_sha,
        "z_sha256_vs_strict_z_sha256": old_z_sha,
        "z_max_abs_diff_vs_strict": _num(np.max(np.abs(old_z.reshape(-1) - z_strict.reshape(-1)))),
        "gz_inf": _num(old_gz_inf),
        "gz_max_abs": _num(old_gz_inf),
        "grad_packed_shape": list(old_gpack.shape),
        "grad_packed_norm": _num(np.linalg.norm(old_gpack)),
        "grad_packed_max_abs": _num(np.max(np.abs(old_gpack))),
        "grads_full_max_abs": _num(max(float(np.max(np.abs(np.asarray(old["grads"][k]))))
                                       for k in ("A", "Q", "V0", "mu0", "C", "b"))),
        "all_finite": bool(
            np.all(np.isfinite(old_gpack))
            and np.all(np.isfinite(old_z))
            and math.isfinite(float(old["F"]))
        ),
        "old_vs_p0o_reference": {
            "F_minus_F_ref": _num(float(old["F"]) - float(p0o_ref["F_ref"])),
            "F_minus_old_F_base": _num(float(old["F"]) - float(p0o_ref["old_F_base"])),
            "logjoint_minus_ref": _num(float(old_est["logjoint"]) - float(p0o_ref["logjoint_ref"])),
            "logdet_minus_ref": _num(float(old_est["logdet"]) - float(p0o_ref["logdet_fisher_ref"])),
            "logdet_minus_old_logdet_fisher": _num(
                float(old_est["logdet"]) - float(p0o_ref["old_logdet_fisher"])),
            "z_sha256_equals_p0o_old_mode_sha256": bool(old_z_sha == p0o_ref["old_mode_sha256"]),
            "z_sha256_equals_strict_z_sha256": bool(old_z_sha == z_strict_sha_expected),
            "old_mode_gz_inf_ref": _num(p0o_ref["old_mode_gz_inf"]),
            "old_mode_sha256_ref": p0o_ref["old_mode_sha256"],
            "strict_mode_gz_inf_ref": _num(p0o_ref["gz_inf"]),
            "strict_mode_iters_ref": int(p0o_strict.get("iters", 0)),
            "old_mode_newton_iters_ref": int(p0o_old_mode.get("newton_iters", 0)),
            "old_mode_F_base_ref": _num(p0o_ref["old_F_base"]),
            "old_mode_logdet_fisher_ref": _num(p0o_ref["old_logdet_fisher"]),
            "old_p0o_score_verdict": old_p0o_score.get("verdict"),
            "old_p0o_score_gates": B.json_native(old_p0o_score.get("gates", {})),
            "old_p0o_score_sha256": old_p0o_score_sha,
        },
        "old_mode_noise_disclosure": OLD_MODE_NOISE_DISCLOSURE,
    }
    old_direct["comparison_complete"] = bool(
        old_direct["all_finite"]
        and all(v is not None for v in old_direct["old_vs_p0o_reference"].values()
                if isinstance(v, (int, float, type(None))) and not isinstance(v, bool))
    )

    baseline = {
        "fixed_strict_z": {"fisher": fixed_fisher, "exact": fixed_exact},
        "mode_exact_recomputed": mode_exact,
        "mode_fisher_recomputed": mode_fisher,
        "F_exact_minus_F_fisher_fixed": _num(
            (fixed_exact["F"] - fixed_fisher["F"])
            if fixed_exact.get("F") is not None and fixed_fisher.get("F") is not None else None),
        "logdet_exact_minus_fisher_fixed": _num(
            (fixed_exact["logdet"] - fixed_fisher["logdet"])
            if fixed_exact.get("logdet") is not None and fixed_fisher.get("logdet") is not None else None),
        "p0o_strict_mode_ref": {
            "F_ref": _num(p0o_strict.get("F_ref")),
            "logdet_fisher_ref": _num(p0o_strict.get("logdet_fisher_ref")),
            "logjoint_ref": _num(p0o_strict.get("logjoint_ref")),
            "gz_inf": _num(p0o_strict.get("gz_inf")),
            "iters": int(p0o_strict.get("iters", 0)),
            "z_sha256": p0o_strict.get("z_sha256"),
        },
        "fixed_fisher_vs_p0o_F_ref": _num(
            fixed_fisher["F"] - p0o_ref["F_ref"] if fixed_fisher.get("F") is not None else None),
        "fixed_fisher_logdet_vs_p0o_ref": _num(
            fixed_fisher["logdet"] - p0o_ref["logdet_fisher_ref"]
            if fixed_fisher.get("logdet") is not None else None),
        "fixed_fisher_logjoint_vs_p0o_ref": _num(
            fixed_fisher["logjoint"] - p0o_ref["logjoint_ref"]
            if fixed_fisher.get("logjoint") is not None else None),
        "mode_fisher_F_vs_p0o_F_ref": _num(
            mode_fisher["F"] - p0o_ref["F_ref"] if mode_fisher.get("F") is not None else None),
        "mode_fisher_logdet_vs_p0o_ref": _num(
            mode_fisher["logdet"] - p0o_ref["logdet_fisher_ref"]
            if mode_fisher.get("logdet") is not None else None),
        "F_is_separate_corrections": True,
        "exact_laplace_definition": "F_exact=logjoint(zhat_exact,theta)-0.5*logdet(H_exact(zhat))+0.5*T*k*log(2pi)",
        "fisher_laplace_definition": "F_fisher=logjoint(zhat_fisher,theta)-0.5*logdet(H_fisher(zhat))+0.5*T*k*log(2pi)",
    }

    # New AD fixed + implicit gradient.
    ad_raw = L.ad_fixed_and_implicit(theta, z_strict, Y_t, "E1", 4, 12, 0.25)
    g_fixed = _arr(ad_raw["g_fixed"]).reshape(-1)
    g_impl = _arr(ad_raw["g_impl"]).reshape(-1)
    g_total = _arr(ad_raw["g_total"]).reshape(-1)
    ad = {
        "g_fixed_shape": list(g_fixed.shape),
        "g_fixed_max_abs": _num(np.max(np.abs(g_fixed))),
        "g_fixed_norm": _num(np.linalg.norm(g_fixed)),
        "g_impl_max_abs": _num(np.max(np.abs(g_impl))),
        "g_impl_norm": _num(np.linalg.norm(g_impl)),
        "g_total_max_abs": _num(np.max(np.abs(g_total))),
        "g_total_norm": _num(np.linalg.norm(g_total)),
        "g_fixed_over_g_impl_norm_ratio": _num(
            np.linalg.norm(g_fixed) / max(float(np.linalg.norm(g_impl)), 1e-300)),
        "ld_grad_z_norm": _num(ad_raw.get("ld_grad_z_norm")),
        "dz_fro": _num(ad_raw.get("dz_fro")),
        "cross_fro": _num(ad_raw.get("cross_fro")),
        "all_finite": bool(np.all(np.isfinite(g_fixed)) and np.all(np.isfinite(g_impl))
                           and np.all(np.isfinite(g_total))),
        "gradient_output_keys": sorted(list(ad_raw.keys())),
    }

    # Independent block-tridiagonal exact-Hessian implicit term.
    ib = B.implicit_block_gradient(theta, z_strict, Y_t, "E1", 4, 12, 0.25)
    g_block = _arr(ib["g_impl_block"]).reshape(-1)
    g_block_diag = _arr(ib["g_impl_blockfactor_logdet_diag"]).reshape(-1)
    diff = g_block - g_impl
    diff_diag = g_block_diag - g_impl
    ad_abs_diff_max = float(np.max(np.abs(diff)))
    diag_abs_diff_max = float(np.max(np.abs(diff_diag)))
    block_implicit = {
        "method": ib["method"],
        "g_impl_block_shape": list(g_block.shape),
        "g_impl_block_max_abs": _num(np.max(np.abs(g_block))),
        "g_impl_block_norm": _num(np.linalg.norm(g_block)),
        "abs_diff_max": _num(ad_abs_diff_max),
        "abs_diff_l2": _num(np.linalg.norm(diff)),
        "rel_l2": _num(np.linalg.norm(diff) / max(float(np.linalg.norm(g_impl)), 1e-300)),
        "scaled_abs_diff_max": _num(ad_abs_diff_max / max(1.0, float(np.max(np.abs(g_impl))))),
        "ld_grad_z_dense_norm": _num(ib.get("ld_grad_z_dense_norm")),
        "ld_grad_z_block_norm": _num(ib.get("ld_grad_z_block_norm")),
        "ld_grad_z_dense_vs_block_max_abs": _num(ib.get("ld_grad_z_dense_vs_block_max_abs")),
        "u_norm": _num(ib.get("u_norm")),
        "cross_fro": _num(ib.get("cross_fro")),
        "dense_logdet_sign": _num(ib.get("dense_logdet_sign")),
        "dense_logdet_value": _num(ib.get("dense_logdet_value")),
        "block_logdet_value": _num(ib.get("block_logdet_value")),
        "blockfactor_logdet_diag_abs_diff_max": _num(diag_abs_diff_max),
        "blockfactor_logdet_diag_rel_l2": _num(
            np.linalg.norm(diff_diag) / max(float(np.linalg.norm(g_impl)), 1e-300)),
        "blockfactor_logdet_diag_note": (
            "Diagnostic only: d logdet(H)/dz via autograd through L.block_factor "
            "differs from the dense exact-Hessian logdet derivative at I0 near the "
            "V0 boundary; protocol gate uses the main block-H solve formula with "
            "dense exact-Hessian logdet derivative."
        ),
        "within_1e-8": bool(ad_abs_diff_max <= float(b1["ad_implicit_abs_tol"])),
        "tol": float(b1["ad_implicit_abs_tol"]),
        "all_finite": bool(np.all(np.isfinite(g_block)) and np.all(np.isfinite(g_impl))
                           and np.all(np.isfinite(diff)) and all(
                               v is not None for v in (
                                   ib.get("ld_grad_z_dense_norm"), ib.get("ld_grad_z_block_norm"),
                                   ib.get("u_norm"), ib.get("cross_fro")))) ,
    }

    # Deterministic directions.
    eps = float(b1["eps"])
    prefix = b1["seed_prefix"]
    directions = {}
    for label in DIRECTION_LABELS:
        d, seed = _make_direction(prefix, arm, label)
        th_plus = theta + eps * d
        th_minus = theta - eps * d
        feas_p = _theta_feasibility(th_plus, Y_t)
        feas_m = _theta_feasibility(th_minus, Y_t)
        rec = {
            "label": label,
            "seed": int(seed),
            "active_dim": int(_dir_slices(label)[1] - _dir_slices(label)[0]),
            "d_packed_norm": _num(np.linalg.norm(d)),
            "d_packed_max_abs": _num(np.max(np.abs(d))),
            "eps": eps,
            "theta_plus_feasibility": feas_p,
            "theta_minus_feasibility": feas_m,
            "feasible": bool(feas_p["feasible"] and feas_m["feasible"]),
            "evaluation_ok": False,
            "feasibility_rule": "perturbed Q and V0 symmetric positive definite; no floor/jitter/clip",
            "F_fisher_plus": None, "F_fisher_minus": None, "Fisher_FD": None,
            "F_exact_plus": None, "F_exact_minus": None, "Exact_FD": None,
            "mode_plus_exact": None, "mode_minus_exact": None,
            "mode_plus_fisher": None, "mode_minus_fisher": None,
            "old_dot_d": None, "ad_total_dot_d": None,
            "old_fisher_abs_err": None, "old_fisher_rel_err": None,
            "ad_exact_abs_err": None, "ad_exact_rel_err": None,
            "block_component_dots": None,
            "error": None,
        }
        if not rec["feasible"]:
            rec["error"] = "infeasible perturbed Q/V0; direction excluded without altering eps/rule"
            directions[label] = rec
            continue
        e_p = _solve_eval(th_plus, "exact", Y_t, z_strict, T=T)
        e_m = _solve_eval(th_minus, "exact", Y_t, z_strict, T=T)
        f_p = _solve_eval(th_plus, "fisher", Y_t, z_strict, T=T)
        f_m = _solve_eval(th_minus, "fisher", Y_t, z_strict, T=T)
        rec["mode_plus_exact"] = e_p
        rec["mode_minus_exact"] = e_m
        rec["mode_plus_fisher"] = f_p
        rec["mode_minus_fisher"] = f_m
        rec["F_exact_plus"] = e_p.get("F")
        rec["F_exact_minus"] = e_m.get("F")
        rec["F_fisher_plus"] = f_p.get("F")
        rec["F_fisher_minus"] = f_m.get("F")
        eval_ok = bool(
            e_p.get("ok") and e_m.get("ok") and f_p.get("ok") and f_m.get("ok")
            and e_p.get("F") is not None and e_m.get("F") is not None
            and f_p.get("F") is not None and f_m.get("F") is not None
        )
        rec["evaluation_ok"] = bool(eval_ok)
        if not eval_ok:
            rec["error"] = "mode solve or logdet failed for at least one perturbation"
            directions[label] = rec
            continue
        exact_fd = (float(e_p["F"]) - float(e_m["F"])) / (2.0 * eps)
        fisher_fd = (float(f_p["F"]) - float(f_m["F"])) / (2.0 * eps)
        old_dot = float(old_gpack @ d)
        ad_dot = float(g_total @ d)
        rec["Exact_FD"] = _num(exact_fd)
        rec["Fisher_FD"] = _num(fisher_fd)
        rec["old_dot_d"] = _num(old_dot)
        rec["ad_total_dot_d"] = _num(ad_dot)
        old_abs = abs(old_dot - fisher_fd)
        ad_abs = abs(ad_dot - exact_fd)
        rec["old_fisher_abs_err"] = _num(old_abs)
        rec["old_fisher_rel_err"] = _num(old_abs / max(abs(fisher_fd), 1e-12))
        rec["ad_exact_abs_err"] = _num(ad_abs)
        rec["ad_exact_rel_err"] = _num(ad_abs / max(abs(exact_fd), 1e-12))
        comp = {}
        for key in ATTRIBUTE_ORDER:
            i0, i1 = BLOCK_SLICES[key]
            old_b = float(old_gpack[i0:i1] @ d[i0:i1])
            ad_b = float(g_total[i0:i1] @ d[i0:i1])
            comp[key] = {"old_block_dot_d": _num(old_b), "ad_block_dot_d": _num(ad_b)}
        rec["block_component_dots"] = comp
        rec["block_component_dot_sum_match_old"] = _num(
            sum(float(comp[k]["old_block_dot_d"] or 0.0) for k in ATTRIBUTE_ORDER) - old_dot)
        rec["block_component_dot_sum_match_ad"] = _num(
            sum(float(comp[k]["ad_block_dot_d"] or 0.0) for k in ATTRIBUTE_ORDER) - ad_dot)
        directions[label] = rec

    # Attribution summary by parameter block + full direction.
    attribution = {}
    for key in ATTRIBUTE_ORDER:
        i0, i1 = BLOCK_SLICES[key]
        dd = directions[key]
        attribution[key] = {
            "feasible": bool(dd["feasible"]),
            "evaluation_ok": bool(dd["evaluation_ok"]),
            "old_grad_block_norm": _num(np.linalg.norm(old_gpack[i0:i1])),
            "ad_total_grad_block_norm": _num(np.linalg.norm(g_total[i0:i1])),
            "ad_fixed_grad_block_norm": _num(np.linalg.norm(g_fixed[i0:i1])),
            "ad_impl_grad_block_norm": _num(np.linalg.norm(g_impl[i0:i1])),
            "ad_fixed_over_impl_block_ratio": _num(
                np.linalg.norm(g_fixed[i0:i1]) / max(float(np.linalg.norm(g_impl[i0:i1])), 1e-300)),
            "block_implicit_vs_ad_impl_block_max_abs": _num(
                np.max(np.abs(g_block[i0:i1] - g_impl[i0:i1]))),
            "old_dot_d": dd.get("old_dot_d"),
            "ad_total_dot_d": dd.get("ad_total_dot_d"),
            "Fisher_FD": dd.get("Fisher_FD"),
            "Exact_FD": dd.get("Exact_FD"),
            "old_fisher_abs_err": dd.get("old_fisher_abs_err"),
            "old_fisher_rel_err": dd.get("old_fisher_rel_err"),
            "ad_exact_abs_err": dd.get("ad_exact_abs_err"),
            "ad_exact_rel_err": dd.get("ad_exact_rel_err"),
        }
    full = directions["full"]
    full_summary = {
        "feasible": bool(full["feasible"]),
        "evaluation_ok": bool(full["evaluation_ok"]),
        "old_dot_d": full.get("old_dot_d"),
        "ad_total_dot_d": full.get("ad_total_dot_d"),
        "Fisher_FD": full.get("Fisher_FD"),
        "Exact_FD": full.get("Exact_FD"),
        "old_fisher_abs_err": full.get("old_fisher_abs_err"),
        "old_fisher_rel_err": full.get("old_fisher_rel_err"),
        "ad_exact_abs_err": full.get("ad_exact_abs_err"),
        "ad_exact_rel_err": full.get("ad_exact_rel_err"),
        "block_component_dots": full.get("block_component_dots"),
        "old_grad_packed_norm": _num(np.linalg.norm(old_gpack)),
        "ad_total_grad_norm": _num(np.linalg.norm(g_total)),
        "ad_fixed_grad_norm": _num(np.linalg.norm(g_fixed)),
        "ad_impl_grad_norm": _num(np.linalg.norm(g_impl)),
        "ad_fixed_over_impl_norm_ratio": _num(
            np.linalg.norm(g_fixed) / max(float(np.linalg.norm(g_impl)), 1e-300)),
        "block_implicit_vs_ad_impl_max_abs": _num(ad_abs_diff_max),
    }

    boundary = _boundary_audit(p0o["positions"][arm], arm)

    return {
        "arm": arm,
        "params_packed_shape": list(theta.shape),
        "params_packed_sha256": theta_sha,
        "params_all_finite": bool(np.all(np.isfinite(theta))),
        "strict_z_shape": list(z_strict.shape),
        "strict_z_sha256": z_strict_sha,
        "strict_z_sha256_expected": z_strict_sha_expected,
        "strict_z_sha_ok": strict_z_ok,
        "old_p0o_strict_z_sha256": p0o_z_sha,
        "baseline": baseline,
        "old_direct_obj_grad": old_direct,
        "ad": ad,
        "block_implicit": block_implicit,
        "directions": directions,
        "block_attribution_summary": attribution,
        "full_direction_summary": full_summary,
        "boundary_floor_audit": boundary,
    }


def _load_sources(protocol: dict) -> dict:
    b1 = protocol["b1"]
    animal = b1["animal"]
    p0i_path = b1["p0i_cell"]
    p0o_path = b1["p0o_cell"]
    p0i = B.load_json(p0i_path)
    p0o = B.load_json(p0o_path)
    counts = B.load_counts(animal)
    Yfit = np.asarray(counts["Yfit"], dtype=np.int64)
    Yfit_f64 = Yfit.astype(np.float64)
    yfit_raw_sha = B.raw_float64_sha(Yfit_f64)
    old_score = B.load_json(OLD_P0O_SCORE) if (Path(B.ROOT) / OLD_P0O_SCORE).exists() else {}
    old_score_sha = B.sha_file(OLD_P0O_SCORE) if (Path(B.ROOT) / OLD_P0O_SCORE).exists() else None
    return {
        "animal": animal,
        "p0i_path": p0i_path,
        "p0o_path": p0o_path,
        "p0i": p0i,
        "p0o": p0o,
        "p0i_sha256": B.sha_file(p0i_path),
        "p0o_sha256": B.sha_file(p0o_path),
        "counts_cache_sha256": B.cache_sha(),
        "Yfit": Yfit,
        "Yfit_shape": list(Yfit.shape),
        "Yfit_raw_sha256": yfit_raw_sha,
        "Yfit_raw_sha_expected": b1["yfit_raw_sha256"],
        "Yfit_raw_sha_ok": bool(yfit_raw_sha == b1["yfit_raw_sha256"]),
        "old_p0o_score": old_score,
        "old_p0o_score_sha256": old_score_sha,
    }


def _gate_details(score: dict, protocol: dict, ctx: dict, src: dict) -> dict:
    b1 = protocol["b1"]
    arms = score["arms"]
    arm_names = list(b1["arms"])
    proto_ok = bool(
        score.get("scored") is False
        and score.get("promotion") == "none"
        and score.get("real_panel_joint_fit_authorized") is False
        and score.get("real_panel_joint_fit_executed") is False
        and score.get("schema") == SCHEMA
        and ctx["all_ok"]
        and src["Yfit_shape"] == [440, 12]
        and src["Yfit_raw_sha_ok"]
        and src["p0i_sha256"] == protocol["readonly_sources"][b1["p0i_cell"]]
        and src["p0o_sha256"] == protocol["readonly_sources"][b1["p0o_cell"]]
        and all(arms[a]["strict_z_sha_ok"] for a in arm_names)
        and all(arms[a]["params_all_finite"] for a in arm_names)
    )
    ad_ok = bool(all(
        arms[a]["ad"]["all_finite"]
        and arms[a]["block_implicit"]["all_finite"]
        and arms[a]["block_implicit"]["abs_diff_max"] is not None
        and arms[a]["block_implicit"]["abs_diff_max"] <= b1["ad_implicit_abs_tol"]
        and arms[a]["block_implicit"]["within_1e-8"]
        for a in arm_names
    ))
    dir_ok = True
    for a in arm_names:
        ds = arms[a]["directions"]
        if set(ds.keys()) != set(DIRECTION_LABELS):
            dir_ok = False
            break
        for lab in DIRECTION_LABELS:
            dd = ds[lab]
            if not (dd["feasible"] and dd["evaluation_ok"]):
                dir_ok = False
                break
            if any(dd.get(k) is None for k in (
                    "Fisher_FD", "Exact_FD", "old_dot_d", "ad_total_dot_d",
                    "old_fisher_abs_err", "old_fisher_rel_err",
                    "ad_exact_abs_err", "ad_exact_rel_err")):
                dir_ok = False
                break
            if not dd["block_component_dots"] or set(dd["block_component_dots"].keys()) != set(ATTRIBUTE_ORDER):
                dir_ok = False
                break
        if not dir_ok:
            break
    for a in arm_names:
        attr = arms[a]["block_attribution_summary"]
        if set(attr.keys()) != set(ATTRIBUTE_ORDER):
            dir_ok = False
        full = arms[a]["full_direction_summary"]
        if full.get("old_fisher_abs_err") is None or full.get("ad_exact_abs_err") is None:
            dir_ok = False
    old_ok = bool(
        src["old_p0o_score"].get("verdict") == "FAIL"
        and src["old_p0o_score"].get("gates", {}).get("O-PROFILE") is False
        and all(
            arms[a]["old_direct_obj_grad"]["all_finite"]
            and arms[a]["old_direct_obj_grad"]["comparison_complete"]
            and bool(arms[a]["old_direct_obj_grad"]["old_mode_noise_disclosure"])
            and arms[a]["old_direct_obj_grad"]["old_vs_p0o_reference"]["old_p0o_score_verdict"] == "FAIL"
            and arms[a]["old_direct_obj_grad"]["old_vs_p0o_reference"]["old_p0o_score_gates"].get("O-PROFILE") is False
            and arms[a]["boundary_floor_audit"].get("boundary_source") is not None
            and arms[a]["boundary_floor_audit"].get("fixedz_fd") is not None
            and arms[a]["boundary_floor_audit"].get("profile_fd") is not None
            for a in arm_names
        )
    )
    return {
        "B1-PROTO": {
            "passed": proto_ok,
            "criteria": "protocol/design/frozen/readonly SHA ok; Yfit raw SHA; strict z SHA; P0-I/P0-O readonly SHA; compliance",
        },
        "B1-AD": {
            "passed": ad_ok,
            "criteria": "AD implicit vs independent block exact-Hessian implicit abs diff <= 1e-8, all finite, both arms",
        },
        "B1-DIR": {
            "passed": dir_ok,
            "criteria": "all 7 block/full directions per arm feasible with SPD perturbed Q/V0, evaluation ok, errors complete, attribution complete",
        },
        "B1-OLD": {
            "passed": old_ok,
            "criteria": "old P0-O/direct_obj_grad read-only comparison complete, old mode noise disclosed, old P0-O FAIL and O-PROFILE=false preserved",
        },
    }


def run(protocol=None, ctx=None) -> dict:
    if protocol is None or ctx is None:
        protocol, info, ctx = B.bridge_protocol_context()
    src = _load_sources(protocol)
    b1 = protocol["b1"]
    T = int(b1["T"])
    Y_t = torch.as_tensor(src["Yfit"].astype(np.float64), dtype=torch.float64)
    arms_out = {}
    for arm in b1["arms"]:
        arms_out[arm] = _arm_run(
            arm, protocol, src["p0i"], src["p0o"], src["Yfit"], Y_t,
            src["old_p0o_score"], src["old_p0o_score_sha256"], T=T)
    score = dict(COMPLIANCE)
    score.update({
        "schema": SCHEMA,
        "protocol_sha256": ctx["protocol_sha256"],
        "design_sha256": ctx["design_sha256"],
        "frozen_checks": ctx["frozen_checks"],
        "module": "B1",
        "protocol": {
            "protocol_path": ctx["protocol_path"],
            "protocol_sha256": ctx["protocol_sha256"],
            "protocol_sha_expected": ctx["protocol_sha_expected"],
            "protocol_sha_ok": ctx["protocol_sha_ok"],
            "design_doc": ctx["design_doc"],
            "design_sha256": ctx["design_sha256"],
            "design_sha_ok": ctx["design_sha_ok"],
            "frozen_checks": ctx["frozen_checks"],
            "readonly_all_ok": ctx["readonly_all_ok"],
            "readonly_count": ctx["readonly_count"],
            "all_ok": ctx["all_ok"],
        },
        "config": {
            "animal": b1["animal"],
            "model": b1["model"],
            "k": b1["k"], "n_obs": b1["n_obs"], "T": b1["T"], "dt": b1["dt"],
            "arms": b1["arms"],
            "direction_labels": b1["direction_labels"],
            "attribute_order": b1["attribute_order"],
            "eps": b1["eps"],
            "seed_prefix": b1["seed_prefix"],
            "ad_implicit_abs_tol": b1["ad_implicit_abs_tol"],
            "packing_order_note": "N.pack_params: A row-major, Q lower-tri row-major, V0 lower-tri row-major, mu0, C row-major, b; Q/V0 offdiag x2 forward, x1/2 reverse",
        },
        "data": {
            "animal": src["animal"],
            "Yfit_shape": src["Yfit_shape"],
            "Yfit_raw_sha256": src["Yfit_raw_sha256"],
            "Yfit_raw_sha_expected": src["Yfit_raw_sha_expected"],
            "Yfit_raw_sha_ok": src["Yfit_raw_sha_ok"],
            "counts_cache_sha256": src["counts_cache_sha256"],
            "p0i_cell": src["p0i_path"],
            "p0i_sha256": src["p0i_sha256"],
            "p0i_readonly_ok": bool(src["p0i_sha256"] == protocol["readonly_sources"][b1["p0i_cell"]]),
            "p0o_cell": src["p0o_path"],
            "p0o_sha256": src["p0o_sha256"],
            "p0o_readonly_ok": bool(src["p0o_sha256"] == protocol["readonly_sources"][b1["p0o_cell"]]),
            "old_p0o_score_path": OLD_P0O_SCORE,
            "old_p0o_score_sha256": src["old_p0o_score_sha256"],
            "strict_z_sha": b1["strict_z_sha"],
            "yfit_raw_sha256_note": "raw float64 bytes of Yfit (440,12)",
            "old_p0o_reference": B.json_native(b1["old_p0o_reference"]),
        },
        "arms": arms_out,
        "old_p0o_fail_preservation": {
            "path": OLD_P0O_SCORE,
            "sha256": src["old_p0o_score_sha256"],
            "verdict": src["old_p0o_score"].get("verdict"),
            "gates": B.json_native(src["old_p0o_score"].get("gates", {})),
            "unchanged_read_only": True,
            "cell_path": src["p0o_path"],
            "cell_sha256": src["p0o_sha256"],
        },
        "notes": [
            "Old direct_obj_grad targets Fisher-Laplace; NRC AD / block implicit audit targets Exact-Laplace; corrections kept separate.",
            "Old-mode E-step Newton stops on step max|delta|<tol and does not reject the last half-step; old-mode noise is disclosed, not hidden.",
            "I0 strict fixed F_fisher matches P0-O F_ref; Exact F_exact is separated and differs because Hessian correction differs.",
            "B1 uses one fixed animal ZM_2241 and two arms I0/I2; no real-panel joint fit and no promotion.",
        ],
    })
    details = _gate_details(score, protocol, ctx, src)
    score["gates"] = {k: bool(v["passed"]) for k, v in details.items()}
    score["gate_details"] = details
    score["all_gates_true"] = bool(all(score["gates"].values()))
    score["all_finite"] = bool(B.all_finite(score))
    B.require_top_level(score)
    B.write_json(SCORE_PATH, score)
    return score


def validate() -> dict:
    score = B.load_json(SCORE_PATH)
    protocol, info, ctx = B.bridge_protocol_context()
    src = _load_sources(protocol)
    failures = []
    checks = {}
    try:
        B.require_top_level(score)
        checks["compliance"] = True
    except Exception as exc:
        checks["compliance"] = False
        failures.append(f"compliance:{exc}")
    checks["schema"] = bool(score.get("schema") == SCHEMA)
    checks["all_finite"] = bool(B.all_finite(score))
    checks["protocol_sha_ok"] = bool(
        ctx["protocol_sha_ok"]
        and info["protocol_sha256"] == ctx["protocol_sha_expected"]
        and score.get("protocol_sha256") == ctx["protocol_sha256"])
    checks["design_sha_ok"] = bool(
        ctx["design_sha_ok"] and score.get("design_sha256") == ctx["design_sha256"])
    checks["frozen_checks_ok"] = bool(
        ctx["frozen_checks"].get("all_ok", False)
        and score.get("frozen_checks", {}).get("all_ok") is True)
    checks["readonly_sha_ok"] = bool(ctx["readonly_all_ok"])
    checks["Yfit_raw_sha_ok"] = bool(src["Yfit_raw_sha_ok"] and src["Yfit_shape"] == [440, 12])
    checks["p0i_sha_ok"] = bool(src["p0i_sha256"] == protocol["readonly_sources"][protocol["b1"]["p0i_cell"]])
    checks["p0o_sha_ok"] = bool(src["p0o_sha256"] == protocol["readonly_sources"][protocol["b1"]["p0o_cell"]])
    # Independent strict-z SHA recomputation.
    z_ok = True
    for arm in protocol["b1"]["arms"]:
        z = np.asarray(src["p0o"]["positions"][arm]["strict_mode"]["z"], dtype=np.float64)
        z_ok = z_ok and z.shape == (440, 4) and B.raw_float64_sha(z) == protocol["b1"]["strict_z_sha"][arm]
    checks["strict_z_sha_ok"] = bool(z_ok)

    details = _gate_details(score, protocol, ctx, src)
    rec = {k: bool(v["passed"]) for k, v in details.items()}
    checks["gates_match_stored"] = bool(score.get("gates") == rec)
    checks["all_gates_true_match"] = bool(score.get("all_gates_true") == all(rec.values()))
    checks["required_arms"] = bool(set(score.get("arms", {}).keys()) == set(protocol["b1"]["arms"]))
    checks["directions_complete"] = True
    for arm in protocol["b1"]["arms"]:
        if arm not in score.get("arms", {}):
            checks["directions_complete"] = False
            continue
        if set(score["arms"][arm].get("directions", {}).keys()) != set(DIRECTION_LABELS):
            checks["directions_complete"] = False
        if set(score["arms"][arm].get("block_attribution_summary", {}).keys()) != set(ATTRIBUTE_ORDER):
            checks["directions_complete"] = False
    checks["old_p0o_fail_preserved"] = bool(
        src["old_p0o_score"].get("verdict") == "FAIL"
        and src["old_p0o_score"].get("gates", {}).get("O-PROFILE") is False
        and score.get("old_p0o_fail_preservation", {}).get("verdict") == "FAIL"
        and score.get("old_p0o_fail_preservation", {}).get("gates", {}).get("O-PROFILE") is False
    )
    for k, v in checks.items():
        if not v:
            failures.append(f"check_failed:{k}")
    validated = bool(all(checks.values()))
    out = dict(COMPLIANCE)
    out.update({
        "schema": VAL_SCHEMA,
        "module": "B1",
        "protocol_sha256": ctx["protocol_sha256"],
        "design_sha256": ctx["design_sha256"],
        "frozen_checks": ctx["frozen_checks"],
        "validated": validated,
        "all_checks_pass": validated,
        "all_checks_ok": validated,
        "checks": checks,
        "failures": failures,
        "score_path": SCORE_PATH,
        "score_sha256": B.sha_file(SCORE_PATH),
        "gates_recomputed": rec,
        "gates_match_stored": checks["gates_match_stored"],
        "protocol": {
            "protocol_sha256": ctx["protocol_sha256"],
            "protocol_sha_expected": ctx["protocol_sha_expected"],
            "protocol_sha_ok": ctx["protocol_sha_ok"],
            "design_sha256": ctx["design_sha256"],
            "design_sha_ok": ctx["design_sha_ok"],
            "frozen_checks": ctx["frozen_checks"],
            "readonly_all_ok": ctx["readonly_all_ok"],
        },
        "source_rechecks": {
            "Yfit_raw_sha256": src["Yfit_raw_sha256"],
            "Yfit_raw_sha_ok": src["Yfit_raw_sha_ok"],
            "p0i_sha256": src["p0i_sha256"],
            "p0o_sha256": src["p0o_sha256"],
            "counts_cache_sha256": src["counts_cache_sha256"],
            "old_p0o_score_sha256": src["old_p0o_score_sha256"],
        },
    })
    out["all_finite"] = bool(B.all_finite(out))
    B.require_top_level(out)
    B.write_json(VALIDATION_PATH, out)
    return out


def main(argv=None) -> None:
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in ("run", "validate"):
        raise SystemExit("usage: nrc_bridge_b1.py {run|validate}")
    torch.set_num_threads(1)
    if args[0] == "run":
        out = run()
        print(json.dumps({
            "module": "B1", "score": SCORE_PATH,
            "gates": out["gates"], "all_gates_true": out["all_gates_true"],
            "all_finite": out["all_finite"],
        }, indent=1))
    else:
        out = validate()
        print(json.dumps({
            "module": "B1", "validation": VALIDATION_PATH,
            "validated": out["validated"], "failures": out["failures"],
            "gates_recomputed": out["gates_recomputed"],
        }, indent=1))
        if not out["validated"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
