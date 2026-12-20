"""P0-3: independent NB CDF/PIT audit and preserved-history P1-NB recomputation."""
from __future__ import annotations

import argparse
import math
import time
from datetime import datetime, timezone

from scipy.special import logsumexp
import mpmath as mp
import numpy as np
from scipy.stats import nbinom

from experiments.magi_hg_round import amei_v1_common as A
from experiments.magi_hg_round import stca_v1_common as R
from experiments.magi_hg_round import stca_v1_nb as NB

MODULE = "experiments.magi_hg_round.amei_v1_nb_audit"
SCHEMA = "magi_hg.amei_v1.nb_audit.v1"


def _mp_nb_cdf_pmf(y: int, r: float, lam: float, dps: int):
    mp.mp.dps = int(dps)
    r_m = mp.mpf(str(r))
    l_m = mp.mpf(str(lam))
    y_i = int(y)
    p = r_m / (r_m + l_m)
    q = l_m / (r_m + l_m)
    term = p ** r_m
    cdf_prev = mp.mpf(0)
    for k in range(y_i):
        cdf_prev += term
        term = term * (k + r_m) / (k + 1) * q
    pmf_y = term
    return cdf_prev, pmf_y


def run_unit_audit(proto: dict) -> dict:
    cfg = proto["nb_audit"]
    r_grid = [float(x) for x in cfg["r_grid"]]
    lam_grid = [float(x) for x in cfg["lam_grid"]]
    y_grid = [int(x) for x in cfg["y_grid"]]
    mp_dps = int(cfg["mp_dps"])

    records = []
    max_err = {
        "correct_vs_scipy_cdf": 0.0,
        "correct_vs_mp_cdf": 0.0,
        "wrong_vs_mp_cdf": 0.0,
        "wrong_vs_scipy_cdf": 0.0,
        "logpmf_vs_scipy_pmf": 0.0,
        "pmf_vs_mp_pmf": 0.0,
        "identity_cdf_diff_pmf": 0.0,
        "identity_tail": 0.0,
    }
    worst_wrong = {"error": -1.0}
    worst_correct = {"error": -1.0}
    for r in r_grid:
        for lam in lam_grid:
            p = r / (r + lam)
            for y in y_grid:
                scipy_cdf = float(nbinom.cdf(y - 1, r, p)) if y > 0 else 0.0
                scipy_pmf = float(nbinom.pmf(y, r, p))
                correct = float(A.nb_cdf_prev_correct(np.array(y), np.array(lam), np.array(r)))
                wrong = float(A.nb_cdf_prev_wrong_stca(np.array(y), np.array(lam), np.array(r)))
                pmf = float(np.exp(A.nb_logpmf(y, lam, r)))
                mp_cdf, mp_pmf = _mp_nb_cdf_pmf(y, r, lam, mp_dps)
                mp_cdf_f = float(mp_cdf)
                mp_pmf_f = float(mp_pmf)
                e_ok_s = abs(correct - scipy_cdf)
                e_ok_m = abs(correct - mp_cdf_f)
                e_bad_m = abs(wrong - mp_cdf_f)
                e_bad_s = abs(wrong - scipy_cdf)
                for key, val in (
                    ("correct_vs_scipy_cdf", e_ok_s),
                    ("correct_vs_mp_cdf", e_ok_m),
                    ("wrong_vs_mp_cdf", e_bad_m),
                    ("wrong_vs_scipy_cdf", e_bad_s),
                    ("logpmf_vs_scipy_pmf", abs(pmf - scipy_pmf)),
                    ("pmf_vs_mp_pmf", abs(pmf - mp_pmf_f)),
                ):
                    max_err[key] = max(max_err[key], float(val))
                if e_bad_m > worst_wrong["error"]:
                    worst_wrong = {"r": r, "lam": lam, "y": y,
                                   "wrong": wrong, "correct": correct,
                                   "mpmath": mp_cdf_f, "error": float(e_bad_m)}
                if e_ok_m > worst_correct["error"]:
                    worst_correct = {"r": r, "lam": lam, "y": y,
                                     "correct": correct, "mpmath": mp_cdf_f,
                                     "error": float(e_ok_m)}
                # identities use correct formula
                f_ym1 = float(A.nb_cdf_prev_correct(np.array(y), np.array(lam), np.array(r)))
                f_y = float(A.nb_cdf_prev_correct(np.array(y + 1), np.array(lam), np.array(r)))
                max_err["identity_cdf_diff_pmf"] = max(
                    max_err["identity_cdf_diff_pmf"], abs((f_y - f_ym1) - pmf))
                tail = float(A.nb_tail_correct(np.array(y), np.array(lam), np.array(r)))
                max_err["identity_tail"] = max(max_err["identity_tail"], abs(tail - (1.0 - f_ym1)))
                if y in (0, 1, 5, 25) and r in (0.05, 1.0, 100.0) and lam in (0.7, 4.7, 40.0):
                    records.append({
                        "r": r, "lam": lam, "y": y,
                        "scipy_cdf_prev": scipy_cdf, "mpmath_cdf_prev": mp_cdf_f,
                        "correct_cdf_prev": correct, "wrong_cdf_prev": wrong,
                        "scipy_pmf": scipy_pmf, "nb_logpmf_pmf": pmf,
                        "wrong_minus_correct": float(wrong - correct),
                    })
    # Randomized PIT legality grid before clipping
    u_grid = [0.0, 0.125, 0.5, 0.875, 1.0 - 1e-12, 1.0]
    corr_vals, wrong_vals = [], []
    for r in r_grid:
        for lam in lam_grid:
            for y in y_grid:
                cdf_c = float(A.nb_cdf_prev_correct(np.array(y), np.array(lam), np.array(r)))
                cdf_w = float(A.nb_cdf_prev_wrong_stca(np.array(y), np.array(lam), np.array(r)))
                pmf = float(np.exp(A.nb_logpmf(y, lam, r)))
                for u in u_grid:
                    corr_vals.append(cdf_c + u * pmf)
                    wrong_vals.append(cdf_w + u * pmf)
    tol = float(cfg["raw_pit_legality_tol"])
    corr_arr = np.asarray(corr_vals)
    wrong_arr = np.asarray(wrong_vals)
    pit_legal = {
        "correct_min": float(np.min(corr_arr)),
        "correct_max": float(np.max(corr_arr)),
        "correct_illegal_count": int(np.sum((corr_arr < -tol) | (corr_arr > 1.0 + tol))),
        "wrong_min": float(np.min(wrong_arr)),
        "wrong_max": float(np.max(wrong_arr)),
        "wrong_illegal_count": int(np.sum((wrong_arr < -tol) | (wrong_arr > 1.0 + tol))),
        "u_grid": u_grid,
        "legality_tol": tol,
    }
    unit_gate = bool(
        max_err["correct_vs_scipy_cdf"] <= float(cfg["unit_tol"])
        and max_err["correct_vs_mp_cdf"] <= float(cfg["unit_tol"])
        and max_err["logpmf_vs_scipy_pmf"] <= float(cfg["unit_tol"])
        and max_err["pmf_vs_mp_pmf"] <= float(cfg["unit_tol"])
        and max_err["identity_cdf_diff_pmf"] <= float(cfg["identity_tol"])
        and max_err["identity_tail"] <= float(cfg["identity_tol"])
        and pit_legal["correct_illegal_count"] == 0
    )
    return {
        "section": "P0-3-UNIT",
        "r_grid": r_grid, "lam_grid": lam_grid, "y_grid": y_grid,
        "mp_dps": mp_dps,
        "max_errors": max_err,
        "worst_wrong_formula": worst_wrong,
        "worst_correct_formula": worst_correct,
        "pit_legality": pit_legal,
        "sample_records": records,
        "pass": unit_gate,
        "all_finite": bool(A.strict_finite(max_err)),
    }


def _u_stca(panel: str, shape, seed_prefix: str):
    O, H, n = shape
    u = np.empty((O, H, n), dtype=np.float64)
    for oi in range(O):
        for hi in range(H):
            for ui in range(n):
                rng = np.random.default_rng(R.stca_seed(seed_prefix, panel, oi, hi + 1, ui))
                u[oi, hi, ui] = rng.random()
    return u


def _pit_from_components(cdf_prev, pmf, u):
    pit_raw = cdf_prev + u * pmf
    illegal = (pit_raw < -1e-12) | (pit_raw > 1.0 + 1e-12)
    pit = np.clip(pit_raw, 0.0, 1.0)
    flat = np.sort(pit.reshape(-1))
    N = flat.size
    ks = float(max(np.max(np.arange(1, N + 1) / N - flat),
                   np.max(flat - np.arange(0, N) / N))) if N else 0.0
    return {
        "pit_mean": float(np.mean(flat)),
        "pit_var": float(np.var(flat)),
        "pit_ks": ks,
        "pit_min": float(flat[0]),
        "pit_max": float(flat[-1]),
        "pit_clipped_count": int(np.sum((pit_raw < 0.0) | (pit_raw > 1.0))),
        "pit_raw_min": float(np.min(pit_raw)),
        "pit_raw_max": float(np.max(pit_raw)),
        "pit_illegal_count": int(np.sum(illegal)),
        "pit_legal_before_clip": bool(not np.any(illegal)),
    }


def _mixture_components_stca(eta_pred, v_pred, obs, r_vec, order, dt, lmax):
    z, w, _ = A.gh_nodes(int(order))
    eta_a = np.asarray(eta_pred, dtype=np.float64)
    v_a = np.maximum(np.asarray(v_pred, dtype=np.float64), 0.0)
    obs_a = np.asarray(obs, dtype=np.float64)
    r_a = np.asarray(r_vec, dtype=np.float64)
    eta_node = eta_a[..., None] + np.sqrt(v_a)[..., None] * z
    lam = float(dt) * np.clip(A.softplus(eta_node), 0.0, float(lmax))
    rr = r_a.reshape((1,) * (eta_a.ndim - 1) + (len(r_a), 1))
    yy = obs_a[..., None]
    lp = A.nb_logpmf(yy, lam, rr)
    pmf = np.sum(np.exp(lp) * w, axis=-1)
    logpmf = logsumexp(lp + np.log(w), axis=-1)
    wrong = np.sum(A.nb_cdf_prev_wrong_stca(yy, lam, rr) * w, axis=-1)
    corr = np.sum(A.nb_cdf_prev_correct(yy, lam, rr) * w, axis=-1)
    return {"pmf": pmf, "logpmf": logpmf, "cdf_prev_wrong": wrong, "cdf_prev_correct": corr}


def run_stca_recompute(proto: dict, stca_proto: dict, stca_score: dict) -> dict:
    cfg = proto["nb_audit"]
    nb = stca_proto["nb"]
    order = int(nb["T_eval_gh_order"])
    dt = float(nb["dt"])
    lmax = float(nb["lmax"])
    seed_prefix = cfg["pit_seed_prefix_preserved"]
    panels_out = {}
    all_ok = True
    for panel in nb["panels"]:
        t0 = time.time()
        data = NB.truth_and_data_stca(panel, stca_proto)
        init = NB.nb_init_stca(data["train"], stca_proto)
        fits = {}
        for arm, joint_r in (("K0_frozen", False), ("K1_joint", True)):
            fits[arm] = NB.fit_em_stca(data["train"], stca_proto, init["params"], joint_r=joint_r)
        orig_arms = stca_score["sections"]["P1-NB"]["panels"][panel]["arms"]
        origins = [int(x) for x in nb["eval_origins"]]
        H = int(nb["eval_horizon"])
        obs_future = np.stack([data["eval"][int(r0):int(r0) + H, :] for r0 in origins], axis=0)
        u = _u_stca(panel, obs_future.shape, seed_prefix)
        arm_out = {}
        for arm, fit in fits.items():
            params = fit["params"]
            filt = NB.nb_filter_stca(data["eval"], params, stca_proto,
                                     n_steps=max(origins), arm="E3")
            if not filt["info"]["ok"]:
                raise RuntimeError(f"STCA P1-NB filter replay failed: {panel}/{arm}")
            eta_pred, v_pred = NB.nb_forecast_stca(filt["ms"], filt["Ps"], params, origins, H)
            comp = _mixture_components_stca(eta_pred, v_pred, obs_future, params["r"],
                                            order, dt, lmax)
            nll = float(np.mean(-comp["logpmf"]))
            wrong_pit = _pit_from_components(comp["cdf_prev_wrong"], comp["pmf"], u)
            corr_pit = _pit_from_components(comp["cdf_prev_correct"], comp["pmf"], u)
            arch = orig_arms[arm]["metrics"]
            arch_pit = arch["eval"]["pit"]
            arch_r = np.asarray(arch["r_hat"], dtype=np.float64)
            r_replay = np.asarray(params["r"], dtype=np.float64)
            r_diff = float(np.max(np.abs(r_replay - arch_r)))
            nll_diff = float(abs(nll - float(arch["eval_nll"])))
            pit_keys = ("pit_mean", "pit_var", "pit_ks", "pit_min", "pit_max",
                        "pit_clipped_count", "pit_raw_min", "pit_raw_max")
            repro_diffs = {k: float(abs(wrong_pit[k] - float(arch_pit[k]))) for k in pit_keys}
            repro_max = max(repro_diffs.values())
            fit_tol = float(cfg["stca_fit_identity_tol"])
            repro_ok = bool(r_diff <= fit_tol and nll_diff <= 1e-10 and repro_max <= 1e-10)
            corr_ok = bool(corr_pit["pit_legal_before_clip"] and corr_pit["pit_clipped_count"] == 0)
            all_ok = all_ok and repro_ok and corr_ok
            arm_out[arm] = {
                "fit_identity": {
                    "r_max_abs_diff_vs_archive": r_diff,
                    "eval_nll_abs_diff_vs_archive": nll_diff,
                    "archive_eval_nll": float(arch["eval_nll"]),
                    "replay_eval_nll": nll,
                    "pass": repro_ok,
                },
                "historical_wrong_pit": {
                    "archived": {k: arch_pit[k] for k in pit_keys},
                    "archived_definition": arch_pit["definition"],
                    "archived_seed_prefix": arch_pit["seed_prefix"],
                    "reproduction": wrong_pit,
                    "max_abs_diff_reproduction_vs_archive": repro_max,
                    "defect": "betainc complement-argument error: used lam/(lam+r) instead of r/(r+lam)",
                    "evidence": "archived raw PIT exceeds 1; clipping masked illegal randomized PIT",
                },
                "corrected_pit": {
                    **corr_pit,
                    "definition": cfg["definition_correct"],
                    "seed_prefix": seed_prefix,
                    "delta_mean_vs_archived": float(corr_pit["pit_mean"] - float(arch_pit["pit_mean"])),
                    "delta_var_vs_archived": float(corr_pit["pit_var"] - float(arch_pit["pit_var"])),
                    "delta_ks_vs_archived": float(corr_pit["pit_ks"] - float(arch_pit["pit_ks"])),
                    "pass_legal_no_clip": corr_ok,
                },
                "all_finite": bool(A.strict_finite(wrong_pit) and A.strict_finite(corr_pit)),
            }
        panels_out[panel] = {
            "arms": arm_out,
            "seconds": float(time.time() - t0),
            "all_finite": bool(all(a["all_finite"] for a in arm_out.values())),
        }
    legal_all = bool(all(
        panels_out[p]["arms"][a]["corrected_pit"]["pass_legal_no_clip"]
        for p in panels_out for a in panels_out[p]["arms"]))
    preserve_gate = bool(all(
        panels_out[p]["arms"][a]["fit_identity"]["pass"]
        for p in panels_out for a in panels_out[p]["arms"]))
    return {
        "section": "P0-3-STCA",
        "panels": panels_out,
        "replay_fit_note": "STCA v1 EM/filter functions are replayed solely to recreate archived fitted parameters; corrected CDF/PIT code is independent in amei_v1_common.",
        "archived_stca_score_sha256": A.sha_file("results/magi_hg/stca_v1_score.json"),
        "all_corrected_pit_legal_no_clip": legal_all,
        "all_replay_identity_pass": preserve_gate,
        "seconds": float(sum(p["seconds"] for p in panels_out.values())),
        "all_finite": bool(all(p["all_finite"] for p in panels_out.values())),
    }


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["formal", "unit"])
    args = ap.parse_args()
    t0 = time.time()
    frozen_before = A.verify_protocol()
    proto = A.load_json(A.PROTOCOL_PATH)
    if args.cmd == "unit":
        unit = run_unit_audit(proto)
        print("UNIT_PASS", unit["pass"])
        print("MAX_ERRORS", unit["max_errors"])
        return unit
    stca_proto = A.load_json(proto["nb_audit"]["stca_protocol"])
    stca_score = A.load_json(proto["nb_audit"]["stca_archive"])
    score_sha_before = A.sha_file(proto["nb_audit"]["stca_archive"])
    unit = run_unit_audit(proto)
    recompute = run_stca_recompute(proto, stca_proto, stca_score)
    score_sha_after = A.sha_file(proto["nb_audit"]["stca_archive"])
    frozen_after = A.verify_protocol()
    preserve_ok = bool(score_sha_after == score_sha_before and frozen_after["all_ok"])
    out = {
        "schema": SCHEMA,
        "module": MODULE,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "same_mice_caveat": A.SAME_MICE_CAVEAT,
        **A.REQUIRED_TOP,
        "design_path": A.DESIGN_PATH,
        "design_sha256": proto["design_sha256"],
        "protocol_path": A.PROTOCOL_PATH,
        "protocol_sha256": frozen_before["protocol_sha256"],
        "frozen_checks": {"before": frozen_before, "after": frozen_after, "all_ok": bool(frozen_after["all_ok"])},
        "unit_audit": unit,
        "stca_recompute": recompute,
        "stca_score_sha256_before": score_sha_before,
        "stca_score_sha256_after": score_sha_after,
        "historical_record_note": "Original STCA v1 score remains byte-identical; historical wrong formula, archived raw PIT and clip counts are preserved and compared side-by-side.",
        "gates": {
            "NB-UNIT": bool(unit["pass"]),
            "NB-PIT": bool(recompute["all_corrected_pit_legal_no_clip"]),
            "NB-PRESERVE": bool(recompute["all_replay_identity_pass"] and preserve_ok),
        },
        "seconds": float(time.time() - t0),
    }
    out["all_finite"] = bool(
        A.strict_finite(out["gates"])
        and A.strict_finite(unit["max_errors"])
        and recompute["all_finite"]
        and A.strict_finite(recompute["panels"])
    )
    out_path = proto["outputs"]["nb_audit_path"]
    A.write_json(out_path, out)
    print("WROTE", out_path)
    print("GATES", out["gates"])
    print("SECONDS", out["seconds"])
    return out


if __name__ == "__main__":
    main()
