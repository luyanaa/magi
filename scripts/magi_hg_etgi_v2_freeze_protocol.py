#!/usr/bin/env python3
"""Freeze ETGI v2 P0 protocol; never touches v1 or historical artifacts.

Writes only results/magi_hg/etgi_v2_protocol.json.  The canonical body SHA
(excluding protocol_sha256) is stored separately from the raw file SHA.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import nrc_bridge_common as B
from experiments.magi_hg_round import etgi_v2_common as V
from experiments.magi_hg_round import etgi_v2_laplace as L2

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = V.SCHEMA_PROTOCOL

V1_FROZEN = {
    "docs/MAGI_HG_ETGI_V1_DESIGN.zh-CN.md":
        "bc3bdfbc560a215a16a579574f1c6505c9b80b126b38eba6bf5130824eae5196",
    "docs/MAGI_HG_ETGI_V1_EXPERIMENT_PLAN.zh-CN.md":
        "b01d24e71a9dced42501e98065a98a0a6ab9d8c3dde5f356a62f732045515838",
    "docs/MAGI_HG_ETGI_V1_RESULTS.zh-CN.md":
        "9c9908e56e59e104fa5d634b032d72e09593e46bebbcfc04f54270f00ef01e12",
    "scripts/magi_hg_etgi_v1_freeze_protocol.py":
        "b4ee8c9e74e487f30c0e307abcd8e35de37c1ec205bc5942f2a7cd64a54de37f",
    "results/magi_hg/etgi_v1_protocol.json":
        "b50917fe7d188bd0154f9d7e3c35e6da16e23200e3405eee4502a2c74a429d48",
    "results/magi_hg/etgi_v1_score.json":
        "4dd0363cb0a7dda9cc9d5eac4449ca622feac44bbcdf4f91bfbc79d2198da1c0",
    "results/magi_hg/etgi_v1_validation.json":
        "24e08fc9b52928564d6ed60b09ff8049a0ca3a8466645e61f55770a167b0ce8b",
    "results/magi_hg/etgi_v1_a_transfer.json":
        "88f01aa352cc2c154902fd0e5312deecefb2e3d24f0100b9ac83bd8f15c8adf1",
    "results/magi_hg/etgi_v1_b_clamp.json":
        "3ccd9af5702a3999c8a3bce9e057abdf275a0f6bb751858e6a67fb49e6cf42d5",
    "results/magi_hg/etgi_v1_c_emission.json":
        "c138ecc6e5ae4c1aad2449e0e7db393064892f639bb7b6e9a91da9f127bb0569",
    "results/magi_hg/etgi_v1_d_synthetic.json":
        "4dbe8d589d3dfff5c1b4b75fec0423e992606f28c96a9dd3645ec8708e1db815",
    "results/magi_hg/etgi_v1_e_fit.json":
        "473a1f886b26563937929d6081169bd3d3ba92389a1b97779c59e204789b3ce5",
    "results/magi_hg/etgi_v1_f_fit.json":
        "4d738c2a17a61abb186da16cc2439fd2f56f4ac495aa6d4373c9ec1169521e56",
    "results/magi_hg/etgi_v1_g_eval.json":
        "99df45b1324c16ab0f1d152f578003dd2cbe80379f81f4f4eafa8dc989937f0e",
    "results/magi_hg/etgi_v1_c2_cells/etgi_v1_c2_CSH_ZAD_029.json":
        "f6f356760d97aaff80d42d04b74462bb8f21ff368293f139d5189cfaa35b69a3",
    "results/magi_hg/etgi_v1_c2_cells/etgi_v1_c2_KS094.json":
        "ec4a097f7d0f7e4146c3c5f2f66f2552a9dd2b9cc171db29545eb1105254b1c1",
    "results/magi_hg/etgi_v1_c2_cells/etgi_v1_c2_UCLA034.json":
        "5eb550969dba47646997b877ee8aa1449c888bd2b284ea1a800f76f79e5c071f",
    "results/magi_hg/etgi_v1_c2_cells/etgi_v1_c2_ZFM-02373.json":
        "ff1a9511398a9b1a194763ca5e614c3889ac0c12523bde6fab515e3b4fd5af63",
    "results/magi_hg/etgi_v1_c2_cells/etgi_v1_c2_ZM_2240.json":
        "3af304d44217d48f081cd71f44863d38946a18a5cb53d80733086a2b887764a9",
    "results/magi_hg/etgi_v1_c2_cells/etgi_v1_c2_ZM_2241.json":
        "99b4e7e72553d43870c20d3dd80b70a3c1c760cbe836ea9567e5cb6bdba511f1",
    "experiments/magi_hg_round/etgi_v1_common.py":
        "d7e395ec9388df1d3aceb15c46f99685fd8e2022e3303216c9b9f108807dca3d",
    "experiments/magi_hg_round/etgi_v1_laplace.py":
        "24640a3d7b61cc7f41b788f48045d83e0d752dd4117f92faa2a123efd6d8c8bb",
    "experiments/magi_hg_round/etgi_v1_a_transfer.py":
        "f13954d1010681815540cd21b965f238a2292c84de1a41c3f9b435c85df6a517",
    "experiments/magi_hg_round/etgi_v1_b_clamp.py":
        "a3ff9627bc261d133a91c0374627f2be755bc8a2b2b6efe2e74d17de717b0a26",
    "experiments/magi_hg_round/etgi_v1_c_emission.py":
        "1ac38546d35ed38ebb9703d14ff4df160f3b70cb9069e972212dd6a93b8b5740",
    "experiments/magi_hg_round/etgi_v1_d_synthetic.py":
        "05ee60684cf0ce4380a1040bf47bbdb5f372d373bc7884ac02338c55f6f31212",
    "experiments/magi_hg_round/etgi_v1_e_fit.py":
        "103121959ab081c0398bb414eb81b8c092a6368a0ce6c5161c4329cee09f5c81",
    "experiments/magi_hg_round/etgi_v1_f_fit.py":
        "ab0d0e33e92d4d202df43841ec477450d24dbc08c6f57665f4117804b8eae25c",
    "experiments/magi_hg_round/etgi_v1_g_eval.py":
        "971b3c3b089ebb4670c53445f1c31e90ff118cc8775511541839068574e6063b",
    "experiments/magi_hg_round/etgi_v1_score.py":
        "c3b42d593a12cab9d1624c6e176c4fad9b373ff086ec7d08290dc923fe18d1f3",
}


def _load_v1_freeze():
    path = ROOT / "scripts/magi_hg_etgi_v1_freeze_protocol.py"
    spec = importlib.util.spec_from_file_location("magi_hg_etgi_v1_freeze_protocol", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha_file(rel: str) -> str:
    return V.sha_file(ROOT / rel)


def verify_map(name: str, expected: dict) -> dict:
    actual = {}
    bad = []
    for rel, exp in expected.items():
        got = sha_file(rel)
        actual[rel] = got
        if got != exp:
            bad.append({"path": rel, "expected": exp, "actual": got})
    if bad:
        raise RuntimeError(f"{name} SHA mismatch: {bad}")
    return {"name": name, "count": len(expected), "all_ok": True, "actual": actual}


def verify_fails(name: str, expected: dict) -> dict:
    out = {}
    bad = []
    for rel, gates in expected.items():
        doc = C.load_json(ROOT / rel)
        top = doc.get("gates") if isinstance(doc, dict) else None
        vals = {}
        for gate in gates:
            val = top.get(gate) if isinstance(top, dict) else None
            vals[gate] = val if isinstance(val, (bool, int, str)) else None
            if val is not False:
                bad.append({"path": rel, "gate": gate, "value": vals[gate]})
        out[rel] = vals
    if bad:
        raise RuntimeError(f"{name} FAIL gates not preserved: {bad}")
    return out


def verify_v1_score() -> dict:
    rel = "results/magi_hg/etgi_v1_score.json"
    doc = C.load_json(ROOT / rel)
    gates = doc.get("gates") or {}
    expected_gates = {"A": True, "B": True, "C": False, "D": False,
                      "E": False, "F": False, "G": False}
    checks = {
        "gates_match_frozen": bool(gates == expected_gates),
        "gate_pass_false": bool(doc.get("gate_pass") is False),
        "all_gates_true_false": bool(doc.get("all_gates_true") is False),
        "v1_status_text": doc.get("status_text"),
        "v1_gates": gates,
        "all_ok": bool(gates == expected_gates
                       and doc.get("gate_pass") is False
                       and doc.get("all_gates_true") is False),
    }
    if not checks["all_ok"]:
        raise RuntimeError(f"v1 score fail record changed: {checks}")
    return checks


def main() -> dict:
    design_sha = sha_file(V.DESIGN_DOC)
    plan_sha = sha_file(V.PLAN_DOC)
    if design_sha != V.EXPECTED_DESIGN_SHA:
        raise RuntimeError(f"v2 design SHA mismatch: {design_sha}")
    if plan_sha != V.EXPECTED_PLAN_SHA:
        raise RuntimeError(f"v2 plan SHA mismatch: {plan_sha}")
    v1freeze = _load_v1_freeze()
    historical = dict(v1freeze.HISTORICAL_FROZEN)
    hist_fails = dict(v1freeze.HISTORICAL_FAILS)
    hist_map = verify_map("historical_frozen", historical)
    v1_map = verify_map("v1_frozen", V1_FROZEN)
    fail_map = verify_fails("historical_fails", hist_fails)
    v1_score_checks = verify_v1_score()
    bridge_proto, info, bridge_ctx = B.bridge_protocol_context()
    if not (bridge_ctx.get("all_ok") and bridge_ctx.get("readonly_all_ok")
            and bridge_ctx.get("protocol_sha_ok")):
        raise RuntimeError("Bridge protocol context failed")
    bridge_frozen = B.frozen_checks()
    if not bridge_frozen.get("all_ok"):
        raise RuntimeError("Bridge frozen checks failed")

    core_sha = {rel: sha_file(rel) for rel in V1_FROZEN
                if rel.startswith("experiments/magi_hg_round/etgi_v1_")}
    v2_freeze_sha = sha_file("experiments/magi_hg_round/etgi_v2_common.py")

    frozen_checks = {
        "design_sha256": design_sha,
        "design_sha_ok": True,
        "plan_sha256": plan_sha,
        "plan_sha_ok": True,
        "historical_all_ok": bool(hist_map["all_ok"]),
        "historical_count": hist_map["count"],
        "historical_fails_ok": True,
        "historical_fails_checked": len(fail_map),
        "v1_frozen_all_ok": bool(v1_map["all_ok"]),
        "v1_frozen_count": v1_map["count"],
        "v1_score_fail_preserved": bool(v1_score_checks["all_ok"]),
        "bridge_protocol_all_ok": bool(bridge_ctx["all_ok"]),
        "bridge_readonly_all_ok": bool(bridge_ctx["readonly_all_ok"]),
        "bridge_frozen_all_ok": bool(bridge_frozen["all_ok"]),
        "bridge_frozen_counts": {
            "frozen": int(bridge_frozen.get("frozen_count", 0)),
            "old_readonly": int(bridge_frozen.get("old_readonly_count", 0)),
            "nrc_v1": int(bridge_frozen.get("nrc_v1_count", 0)),
        },
        "etgi_v1_core_code_sha256": core_sha,
        "etgi_v2_common_sha256": v2_freeze_sha,
        "all_ok": True,
    }

    constants = {
        "exp_linear_smooth_width": float(V.EXP_LINEAR_SMOOTH_WIDTH),
        "mode_tight_grad_tol": float(V.MODE_TIGHT_GRAD_TOL),
        "mode_tight_step_tol": float(V.MODE_TIGHT_STEP_TOL),
        "mode_tight_max_iter": int(V.MODE_TIGHT_MAX_ITER),
        "mode_accept_max_grad": float(V.MODE_ACCEPT_MAX_GRAD),
        "fd_eps_schedule": list(V.FD_EPS_SCHEDULE),
        "fd_obj_diff_floor": float(V.FD_OBJ_DIFF_FLOOR),
        "fd_atol": float(V.FD_ATOL),
        "fd_rtol": float(V.FD_RTOL),
        "fd_sens_coords": list(V.FD_SENS_COORDS),
        "fd_sens_eps": list(V.FD_SENS_EPS),
        "torch_atol": float(V.TORCH_ATOL),
        "torch_rtol": float(V.TORCH_RTOL),
        "torch_mode_grad_max": float(V.TORCH_MODE_GRAD_MAX),
        "torch_h_abs_tol": float(V.TORCH_H_ABS_TOL),
        "torch_logdet_rel_tol": float(V.TORCH_LOGDET_REL_TOL),
        "torch_synth_seed": int(V.TORCH_SYNTH_SEED),
        "torch_synth_t": int(V.TORCH_SYNTH_T),
        "torch_synth_m": int(V.TORCH_SYNTH_M),
        "torch_synth_d": int(V.TORCH_SYNTH_D),
        "link_consistency_abs_tol": float(V.LINK_CONSISTENCY_ABS_TOL),
        "link_consistency_rel_tol": float(V.LINK_CONSISTENCY_REL_TOL),
        "link_origins": list(V.LINK_ORIGINS),
        "link_horizons": list(V.LINK_HORIZONS),
        "link_c1_fit_order": int(V.LINK_C1_FIT_ORDER),
        "link_c1_eval_order": int(V.LINK_C1_EVAL_ORDER),
        "cov_gh_order": int(V.COV_GH_ORDER),
        "cov_gh_ref_order": int(V.COV_GH_REF_ORDER),
        "cov_mc_n": int(V.COV_MC_N),
        "cov_mc_seed": int(V.COV_MC_SEED),
        "cov_h": int(V.COV_H),
        "cov_sym_tol": float(V.COV_SYM_TOL),
        "cov_psd_tol": float(V.COV_PSD_TOL),
        "cov_noise_mask_tol": float(V.COV_NOISE_MASK_TOL),
        "cov_diag_var_rtol": float(V.COV_DIAG_VAR_RTOL),
        "cov_gh_rel_frob_tol": float(V.COV_GH_REL_FROB_TOL),
        "cov_gh_mean_tol": float(V.COV_GH_MEAN_TOL),
        "cov_mc_full_rel_frob_tol": float(V.COV_MC_FULL_REL_FROB_TOL),
        "cov_mc_cum_rel_frob_tol": float(V.COV_MC_CUM_REL_FROB_TOL),
        "cov_mc_mean_norm_tol": float(V.COV_MC_MEAN_NORM_TOL),
        "animals": list(V.ANIMALS),
        "probes": list(V.PROBES),
        "n_obs": int(V.N_OBS),
        "k_dim": int(V.K_DIM),
        "dt": float(V.DT),
        "t_fit": int(V.T_FIT),
        "total_bins": int(V.TOTAL_BINS),
        "v2_link_smooth_width_module": float(L2.V2_LINK_SMOOTH_WIDTH),
    }

    v1_frozen_thresholds = {
        "C2_FIT_MAXITER": int(C.C2_FIT_MAXITER),
        "C2_KKT_TOL": float(C.C2_KKT_TOL),
        "C2_FIT_GTOL": float(C.C2_FIT_GTOL),
        "D_KKT_TOL": float(C.D_KKT_TOL),
        "E_KKT_TOL": float(C.E_KKT_TOL),
        "F_KKT_TOL": float(C.F_KKT_TOL),
        "D_FD_TOL": float(C.D_FD_TOL),
        "D_LBFGS_MAXITER": int(C.D_LBFGS_MAXITER),
        "C_FIT_MAXITER": int(C.C_FIT_MAXITER),
        "D_REC_MEAN_REL_TOL": float(C.D_REC_MEAN_REL_TOL),
        "D_REC_VAR_REL_TOL": float(C.D_REC_VAR_REL_TOL),
        "D_REC_COV_FROB_TOL": float(C.D_REC_COV_FROB_TOL),
        "D_REC_NLL_GAP_TOL": float(C.D_REC_NLL_GAP_TOL),
        "D_REC_MIN_SEED_FRAC": float(C.D_REC_MIN_SEED_FRAC),
        "E_FIT_MAXITER": int(C.E_FIT_MAXITER),
        "F_FIT_MAXITER": int(C.F_FIT_MAXITER),
        "G_COV_REL_FROB_TOL": float(C.G_COV_REL_FROB_TOL),
        "G_PIT_KS_TOL": float(C.G_PIT_KS_TOL),
        "G_PIT_MEAN_TOL": float(C.G_PIT_MEAN_TOL),
        "G_PIT_VAR_TOL": float(C.G_PIT_VAR_TOL),
        "G_TAIL_ABS_TOL": float(C.G_TAIL_ABS_TOL),
        "G_LAG1_ABS_TOL": float(C.G_LAG1_ABS_TOL),
        "G_NLL_IMPROVE_TOL": float(C.G_NLL_IMPROVE_TOL),
        "v1_baseline_commit": C.ETGI_BASELINE_COMMIT,
        "v1_status_text": C.ETGI_STATUS_TEXT,
        "v1_same_mice_caveat": C.SAME_MICE_CAVEAT,
        "v1_g_dev_caveat": C.G_DEV_CAVEAT,
        "v1_gates": v1_score_checks["v1_gates"],
        "v1_gate_pass": False,
        "v1_all_gates_true": False,
    }

    protocol = {
        "schema": SCHEMA,
        "protocol_path": str(V.PROTOCOL_PATH.relative_to(ROOT)),
        "design_doc": V.DESIGN_DOC,
        "design_sha256": design_sha,
        "plan_doc": V.PLAN_DOC,
        "plan_sha256": plan_sha,
        "status_text": V.STATUS_TEXT,
        "baseline_commit": C.ETGI_BASELINE_COMMIT,
        "same_mice_caveat": V.SAME_MICE_CAVEAT,
        "g_dev_caveat": V.G_DEV_CAVEAT,
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "scored": False,
        "promotion": "none",
        "p1_authorized": False,
        "p2_authorized": False,
        "p1_p2_executed": False,
        "gate_order": ["V1-PRESERVE", "P0-LINK", "P0-GRAD-SYNTH",
                       "P0-GRAD-ZFM", "P0-COV", "P0-SCORE"],
        "historical_frozen": historical,
        "historical_fails": hist_fails,
        "historical_verified": hist_map,
        "historical_fails_verified": fail_map,
        "v1_frozen": dict(V1_FROZEN),
        "v1_verified": v1_map,
        "v1_score_checks": v1_score_checks,
        "v1_frozen_thresholds": v1_frozen_thresholds,
        "bridge_protocol_checks": {
            "protocol_path": bridge_ctx["protocol_path"],
            "protocol_sha256": bridge_ctx["protocol_sha256"],
            "protocol_sha_expected": bridge_ctx["protocol_sha_expected"],
            "protocol_sha_ok": bool(bridge_ctx["protocol_sha_ok"]),
            "design_sha256": bridge_ctx["design_sha256"],
            "design_sha_ok": bool(bridge_ctx["design_sha_ok"]),
            "readonly_all_ok": bool(bridge_ctx["readonly_all_ok"]),
            "readonly_count": int(bridge_ctx["readonly_count"]),
            "frozen_all_ok": bool(bridge_frozen["all_ok"]),
            "all_ok": bool(bridge_ctx["all_ok"] and bridge_frozen["all_ok"]),
        },
        "frozen_checks": frozen_checks,
        "constants": constants,
        "gates": {
            "V1-PRESERVE": "all v1 files, SHAs, FAIL gates, thresholds, caveats unchanged; v1 score gate_pass/all_gates_true remain false",
            "P0-LINK": "exact-vs-smooth link audit complete over configured/fitted tau, C1 72 units, consistency grid, all 12 C2 saved fits; failures explicit",
            "P0-GRAD-SYNTH": "torch float64 AD implicit gradient validates all-free synthetic Laplace gradient within frozen tolerances",
            "P0-GRAD-ZFM": "ZFM saved/tight replay, block/component/Hessian, torch validation, 73/73 adaptive FD within frozen tolerance, sensitive coords explicit",
            "P0-COV": "analytic full joint covariance G checks symmetry/PSD/noise mask/diagonal variance, GH convergence, fixed-seed MC within frozen tolerances",
            "P0-SCORE": "P0 artifacts complete, finite, consistent; no P1/P2, no real-panel joint fit, no promotion",
        },
        "outputs": {
            "protocol_path": "results/magi_hg/etgi_v2_protocol.json",
            "link_path": "results/magi_hg/etgi_v2_p0_link.json",
            "grad_path": "results/magi_hg/etgi_v2_p0_grad.json",
            "g_path": "results/magi_hg/etgi_v2_g_eval.json",
            "score_path": "results/magi_hg/etgi_v2_p0_score.json",
            "validation_path": "results/magi_hg/etgi_v2_validation.json",
        },
        "protocol_semantics": {
            "protocol_sha256": "canonical body SHA excluding protocol_sha256 field",
            "protocol_file_sha256": "raw file bytes SHA stored separately",
            "derived_artifacts": "protocol_sha256 equals canonical body SHA of frozen protocol",
        },
        "compliance": {
            "new_v2_files_only": True,
            "v1_unchanged": True,
            "historical_unchanged": True,
            "no_silent_hessian_jitter": True,
            "no_silent_clip_reinterpretation": True,
            "no_threshold_change_after_final_results": True,
            "no_promotion_this_round": True,
            "no_p1_p2": True,
            "no_real_panel_joint_fit": True,
        },
        "all_finite": True,
    }
    if not V.all_finite_obj(protocol):
        raise RuntimeError("protocol contains non-finite values")
    protocol["protocol_sha256"] = V.protocol_body_sha256(protocol)
    protocol["all_finite"] = bool(V.all_finite_obj(protocol))
    V.write_json(V.PROTOCOL_PATH, protocol)
    file_sha = V.sha_file(V.PROTOCOL_PATH)
    ctx = V.protocol_context()[1]
    if not ctx["checks"]["all_ok"]:
        raise RuntimeError(f"protocol verification failed: {ctx['checks']}")
    print(json.dumps({
        "protocol": str(V.PROTOCOL_PATH.relative_to(ROOT)),
        "protocol_sha256": protocol["protocol_sha256"],
        "protocol_file_sha256": file_sha,
        "design_sha256": design_sha,
        "plan_sha256": plan_sha,
        "historical_count": hist_map["count"],
        "historical_fails_count": len(fail_map),
        "v1_frozen_count": v1_map["count"],
        "v1_score_fail_preserved": True,
        "bridge_frozen_all_ok": bool(bridge_frozen["all_ok"]),
        "all_finite": protocol["all_finite"],
    }, indent=1))
    return protocol


if __name__ == "__main__":
    main()
