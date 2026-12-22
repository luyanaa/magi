"""Freeze MAGI Numerical Reference Core v1 protocol (new file only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from experiments.magi_hg_round import nrc_v1_common as N


def _p0h_arm_params(animal: str, arm: str) -> dict:
    path = f"results/magi_hg/p0h_stationary_calibration_cells/{animal}_p0h_stationary_calibration_cell.json"
    doc = N.load_json(path)
    p = doc["arms"][arm]["params"]
    out = {}
    for key in ("A", "Q", "V0", "mu0", "C", "b", "r"):
        if key in p:
            out[key] = np.asarray(p[key], dtype=np.float64)
    return out


def main() -> int:
    checks = N.frozen_checks()
    if not checks["frozen_all_ok"]:
        bad = [k for k, v in checks["frozen"].items() if not v["ok"]]
        raise SystemExit(f"frozen SHA mismatch: {bad}")
    if not checks["old_all_ok"]:
        bad = [k for k, v in checks["old_readonly"].items() if not v["ok"]]
        raise SystemExit(f"old readonly SHA mismatch: {bad}")

    design_sha = N.sha_file(N.DESIGN_DOC)
    from experiments.magi_hg_round import p0klmnop_common as K

    animals = ["UCLA034", "ZFM-02373", "ZM_2241", "ZM_2240", "CSH_ZAD_029", "KS094"]
    arms = ["H0", "E3_frozen"]
    p0m_cells = {}
    obs_max = 0.0
    obs_max_label = None
    obs_total = 0
    for animal in animals:
        for arm in arms:
            cell_path = f"results/magi_hg/p0m_stationary_generation_audit_cells/{animal}_{arm}_p0m_stationary_generation_audit_cell.json"
            model = "E3" if arm == "E3_frozen" else "E1"
            cell = N.load_json(cell_path)
            params = _p0h_arm_params(animal, arm)
            stat = K.stationary_moments_stable(params, model, order=1024)
            ref_mean = [float(x) for x in np.asarray(stat["mean"])]
            ref_var = [float(x) for x in np.asarray(stat["var"])]
            cell_obs_max = 0.0
            for s in cell["seeds"]:
                for stat_key in ("z_mean", "z_var"):
                    for val in s[stat_key]:
                        obs_total += 1
                        av = abs(float(val))
                        cell_obs_max = max(cell_obs_max, av)
                        if av > obs_max:
                            obs_max = av
                            obs_max_label = f"{animal}_{arm}"
            # Cross-check protocol-frozen analytic moments against the old cell.
            mean_diff = float(np.max(np.abs(np.asarray(ref_mean) - np.asarray(cell["analytic"]["ref_mean"]))))
            var_diff = float(np.max(np.abs(np.asarray(ref_var) - np.asarray(cell["analytic"]["ref_var"]))))
            if mean_diff > 1e-12 or var_diff > 1e-12:
                raise RuntimeError(f"analytic mismatch {animal} {arm}: {mean_diff} {var_diff}")
            p0m_cells[f"{animal}_{arm}"] = {
                "animal": animal,
                "arm": arm,
                "model": model,
                "cell_path": cell_path,
                "cell_sha256": N.sha_file(cell_path),
                "analytic_mean_order1024": ref_mean,
                "analytic_var_order1024": ref_var,
                "old_observed_cell_max_abs_z": cell_obs_max,
                "old_observed_z_count": obs_total if False else sum(1 for _ in cell["seeds"]) * 12 * 2,
            }
    if obs_total != 864:
        raise RuntimeError(f"expected 864 observed z values, got {obs_total}")
    if abs(obs_max - 3.625499126557942) > 1e-12:
        raise RuntimeError(f"unexpected observed T_max {obs_max}")

    small_cases = {
        "E1_d1_T6_n2": {
            "model": "E1", "k": 1, "n": 2, "T": 6,
            "Y": [[0, 1], [1, 0], [2, 1], [0, 2], [1, 1], [1, 0]],
            "theta_eval": [0.6, 0.25, 0.3, 0.2, 0.8, -0.5, -0.2, 0.3],
        },
        "E3_d1_T6_n2": {
            "model": "E3", "k": 1, "n": 2, "T": 6,
            "Y": [[0, 1], [2, 0], [3, 1], [1, 2], [0, 3], [2, 1]],
            "theta_eval": [0.6, 0.25, 0.3, 0.2, 0.8, -0.5, -0.2, 0.3, float(np.log(2.0)), float(np.log(5.0))],
        },
        "E1_d2_T4_n2": {
            "model": "E1", "k": 2, "n": 2, "T": 4,
            "Y": [[0, 1], [1, 2], [0, 1], [2, 0]],
            "theta_eval": [0.5, 0.1, 0.0, 0.4, 0.18, 0.04, 0.25, 0.20, 0.03, 0.15, 0.3, -0.2,
                           0.7, -0.3, -0.2, 0.6, 0.1, 0.4],
        },
        "E3_d2_T4_n2": {
            "model": "E3", "k": 2, "n": 2, "T": 4,
            "Y": [[1, 0], [2, 3], [0, 2], [4, 1]],
            "theta_eval": [0.5, 0.1, 0.0, 0.4, 0.18, 0.04, 0.25, 0.20, 0.03, 0.15, 0.3, -0.2,
                           0.7, -0.3, -0.2, 0.6, 0.1, 0.4, float(np.log(2.5)), float(np.log(4.0))],
        },
        "P_ref_d2_T2_n2_E1": {
            "model": "E1", "k": 2, "n": 2, "T": 2,
            "Y": [[0, 1], [2, 0]],
            "theta_eval": [0.5, 0.1, 0.0, 0.4, 0.18, 0.04, 0.25, 0.20, 0.03, 0.15, 0.3, -0.2,
                           0.7, -0.3, -0.2, 0.6, 0.1, 0.4],
        },
        "P_ref_d2_T2_n2_E3": {
            "model": "E3", "k": 2, "n": 2, "T": 2,
            "Y": [[1, 0], [3, 2]],
            "theta_eval": [0.5, 0.1, 0.0, 0.4, 0.18, 0.04, 0.25, 0.20, 0.03, 0.15, 0.3, -0.2,
                           0.7, -0.3, -0.2, 0.6, 0.1, 0.4, float(np.log(2.5)), float(np.log(4.0))],
        },
    }

    protocol = {
        "schema": "magi_hg.nrc_v1.protocol.v1",
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "design_doc": N.DESIGN_DOC,
        "design_sha256": design_sha,
        "frozen_expected": dict(N.EXPECTED_FROZEN),
        "old_readonly_expected": dict(N.OLD_READONLY),
        "frozen_count": len(N.EXPECTED_FROZEN),
        "old_readonly_count": len(N.OLD_READONLY),
        "common": {
            "dt": N.DT,
            "lmax": N.LMAX,
            "probes": list(N.PROBES),
            "counts_cache": N.COUNT_CACHE,
            "ucla_yfit_raw_sha256": "8eeb10cdce58f6ab39fdf89015ca7631e9de631ba2791107693735b0db7c1dfa",
            "ucla_p0h_cell": "results/magi_hg/p0h_stationary_calibration_cells/UCLA034_p0h_stationary_calibration_cell.json",
            "ucla_p0n_cell": "results/magi_hg/p0n_gauge_whitening_cells/UCLA034_E3_frozen_p0n_gauge_whitening_cell.json",
            "i3_p0o_cell": "results/magi_hg/p0o_gradient_mode_audit_cells/sim_d2_p0o_gradient_mode_audit_cell.json",
            "i3_p0i_cell": "results/magi_hg/p0i_laplace_direct_cells/sim_d2_p0i_laplace_direct_cell.json",
            "seed_prefix_phase1": "nrc_v1_phase1_v1",
            "seed_prefix_bootstrap": "nrc_v1_p0m_boot_v1",
            "pack_order": ["A_rowmajor", "Q_lower_rowmajor_incl_diag", "V0_lower_rowmajor_incl_diag", "mu0", "C_rowmajor", "b", "log_r_if_E3"],
        },
        "small_cases": small_cases,
        "phase1": {
            "mpmath_dps": 50,
            "emit_points": {
                "poisson_k": [0, 1, 2, 5, 10],
                "poisson_lam": [0.25, 1.3, 4.2, 12.0],
                "nb_k": [0, 1, 3, 7],
                "nb_r": [0.7, 2.5, 8.0],
                "nb_lam": [0.4, 1.7, 6.5],
            },
            "emit_tolerances": {"abs": 1e-12, "scale_rel": 1e-9},
            "predictive_probe_y": [0, 1, 2],
            "predictive_orders": [64, 512],
            "predictive_tolerances": {"abs": 1e-6, "scale_rel": 1e-6},
            "gh_orders": [128, 256, 512],
            "moments_tolerances_d1": {"abs": 1e-6, "scale_rel": 1e-6},
            "moments_tolerances_d2": {"abs": 1e-5, "scale_rel": 1e-5},
            "gh_order_new_d1": 256,
            "gh_order_new_d2": 256,
            "gh_order_old_gate_d1": 512,
            "gh_order_old_gate_d2": 512,
            "sim_n": 20000,
            "sim_z_tol": 5.0,
            "sim_rel_tol": 0.05,
            "grid_d1": {"M_coarse": 401, "M_fine": 801, "range": [-6.0, 6.0], "refine_abs_tol": 1e-4},
            "grid_d2": {"M_coarse": 31, "M_fine": 41, "range": [-5.0, 5.0], "refine_abs_tol": 2e-3},
            "laplace": {
                "newton_max_iter": 80,
                "newton_tol": 1e-10,
                "fd_eps_grid": [1e-5, 1e-6, 1e-7],
                "fd_eps_selected": 1e-6,
                "fixedz_tol": 1e-6,
                "total_tol": 2e-5,
                "gauge_F_tol": 1e-8,
                "gauge_F_rel_tol": 1e-10,
                "gauge_logjoint_tol": 1e-8,
                "gauge_direction_tol": 1e-6,
                "direction_n": 4,
            },
            "ucla": {
                "exact_white_F_abs_tol": 1e-6,
                "exact_white_F_scale_rel_tol": 1e-9,
                "hvp_rel_tol": 1e-5,
                "mode_gz_tol": 1e-8,
            },
            "oracle": {
                "model": "E1", "k": 1, "n": 2, "T": 20, "R": 100,
                "truth": {"A": [[0.6]], "Q": [[0.25]], "V0": [[0.3]], "mu0": [0.2],
                          "C": [[0.8], [-0.5]], "b": [-0.2, 0.3]},
                "tol": {"A_abs": 0.05, "Q_abs": 0.1, "mu0_abs": 0.15, "V0_abs": 0.15,
                        "C_abs": 0.15, "b_abs": 0.15},
            },
        },
        "p0m_bootstrap": {
            "seed_prefix": "nrc_v1_p0m_boot_v1",
            "animals": animals,
            "arms": arms,
            "cells": p0m_cells,
            "draws": 128,
            "steps": 1024,
            "seeds": 3,
            "probes": list(N.PROBES),
            "stats": ["z_mean", "z_var"],
            "z_grid_count": 864,
            "B": 200,
            "alpha": 0.05,
            "observed_T_max": obs_max,
            "observed_T_max_label": obs_max_label,
            "observed_z_count": obs_total,
            "old_cells_sha_immutable": True,
        },
        "gates": {
            "phase1": ["P1-EMIT-REF", "P1-QUAD-REF", "P1-LAPLACE-AD", "P1-UCLA-LOCATE",
                       "P1-POSTERIOR-GRID", "P1-GEN-MOMENTS", "P1-ORACLE", "P1-I3-DIAG"],
            "phase2": ["P2-EMIT-REF", "P2-QUAD-REF", "P2-RESID-MOM", "P2-RELIABILITY",
                       "P2-MAXT", "P2-PROB-SCORE", "P2-DIRECTIONAL", "P2-WHITEN-LOCATE",
                       "P2-I3-REFONLY"],
            "phase3_entry_rule": "P1-ALL and P2-ALL",
        },
        "phase2": {
            "resid_moment_bins": 5,
            "resid_moment_n": 20000,
            "resid_moment_z_tol": 5.0,
            "resid_moment_var_ratio_tol": 0.08,
            "reliability_bins": 20,
            "reliability_n": 20000,
            "reliability_abs_tol": 0.05,
            "reliability_z_tol": 5.0,
            "prob_score_n": 20000,
            "prob_score_reliability_abs_tol": 0.05,
            "bootstrap_alpha": 0.05,
        },
        "phase3": {
            "allowed_only_if": "phase3_entry_allowed",
            "items": ["nb_variance_budget_joint_estimation", "h2_revalidation", "shared_state_independent_drift_identifiability"],
            "executed": False,
        },
    }
    if not N.all_finite(protocol):
        raise RuntimeError("protocol finite check failed")
    N.write_json(N.PROTOCOL_PATH, protocol)
    sha = N.sha_file(N.PROTOCOL_PATH)
    print(json.dumps({"protocol": N.PROTOCOL_PATH, "sha256": sha,
                      "design_sha256": design_sha,
                      "frozen_count": len(N.EXPECTED_FROZEN),
                      "old_readonly_count": len(N.OLD_READONLY),
                      "observed_T_max": obs_max,
                      "observed_T_max_label": obs_max_label}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
