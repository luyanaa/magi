"""Freeze protocol for MAGI-HG P2 Multidimensional Drift.

Reads frozen M8 real protocol, frozen code/data artifacts, and the design doc;
verifies SHAs, strong-unit rule, and C2 loadings; writes the new protocol JSON.
No archived files are modified.  Run from repo root with
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DESIGN_DOC = "docs/MAGI_HG_P2_MULTIDIMENSIONAL_DRIFT_DESIGN.zh-CN.md"
OUT_PATH = "results/magi_hg/p2_multidimensional_drift_protocol.json"
M8_PROTOCOL = "results/magi_hg/m8_rwplds_real_protocol.json"
P2_COSMO_PROTOCOL = "results/magi_hg/p2_cosmoothing_protocol.json"
M3_PROTOCOL = "results/magi_hg/m3_ibl_short_replication_v1_protocol.json"
M4_AUDIT_PROTOCOL = "results/magi_hg/m4_ibl_source_audit_v1_protocol.json"

M8_SHA = "3f40130e7fdc910415a2407b7246b986d4a45601edaeb7acec0e1ca3199d59b7"
P2_COSMO_SHA = "70c6081d7cb09dbc3e874a616d22b3fbd0861220471c4a7775d72807b9ad2828"
M3_SHA = "2a4595a9853b891746a3ba087b032c3a15e6f63c5bd64469266b0f1e220f10a6"
M4_AUDIT_SHA = "a9f8f74c10efee112b205c0b4824065033a53d7dae8dc8d0832736151cab2c29"

PANEL_7 = [
    "CSH_ZAD_025",
    "DY_009",
    "DY_016",
    "KS043",
    "PL033",
    "PL050",
    "UCLA048",
]
P1_COHORT = [
    "ZM_2240",
    "ZFM-02373",
    "UCLA034",
    "ZM_2241",
    "CSH_ZAD_029",
    "KS094",
]

FROZEN_CODE = [
    "experiments/magi_hg_round/launch_contract.py",
    "experiments/magi_hg_round/m6_1a_horizon_v3.py",
    "experiments/magi_hg_round/m6_plds.py",
    "experiments/magi_hg_round/p2_cosmoothing.py",
]

BIN_MS = 250
DT = 0.25
FIT_BINS = 440
EVAL_BINS = 280
TOTAL_BINS = 720
K_LAT = 2
MC_DRAWS = 256
N_GRID = 200
PMF_ROWSUM_TOL = 1e-9
PRED_OBS_CAP = 200
STRONG_THRESHOLD = 1.0

SIM_SEEDS = [101, 202, 303]
SIM_TRUTH_SPECS = [
    {"label": "S_OU2_080", "kind": "S_OU2", "a_true": 0.80, "primary": False,
     "role": "boundary_fast_mean_reversion"},
    {"label": "S_OU2_090", "kind": "S_OU2", "a_true": 0.90, "primary": True,
     "role": "primary"},
    {"label": "S_OU2_095", "kind": "S_OU2", "a_true": 0.95, "primary": True,
     "role": "primary"},
    {"label": "S_OU2_098", "kind": "S_OU2", "a_true": 0.98, "primary": False,
     "role": "boundary_near_unit"},
    {"label": "S_OU2_0995", "kind": "S_OU2", "a_true": 0.995, "primary": False,
     "role": "boundary_indistinguishable_from_rw"},
    {"label": "S_RW2", "kind": "S_RW2", "a_true": 1.0, "primary": True,
     "role": "primary"},
]
SIM_PRIMARY_TRUTHS = ["S_OU2_090", "S_OU2_095", "S_RW2"]
SIM_BOUNDARY_TRUTHS = ["S_OU2_080", "S_OU2_098", "S_OU2_0995"]

TRUTH_R_ANG = math.pi / 6.0
TRUTH_AMP = [0.5, 0.15]
TRUTH_MU = 3.0
TRUTH_B = [math.log(TRUTH_MU / DT), math.log(TRUTH_MU / DT)]
RW_Q_DIAG = [0.002, 0.0005]
TRUTH_ETA_CLIP = 30.0

FITTER = {
    "method": "L-BFGS-B",
    "maxiter": 100,
    "ftol": 1e-10,
    "gtol": 1e-6,
    "maxls": 40,
    "b_bounds": [-10.0, 12.0],
    "l00_bounds": [-12.0, 8.0],
    "l10_bounds": [-8.0, 8.0],
    "l11_bounds": [-12.0, 8.0],
    "a_bounds": [0.0, 0.999],
    "rw_a": 1.0,
    "rw_v0": 1e-8,
    "q_floor": 1e-8,
    "smooth_window": 11,
    "init_q_floor": 1e-6,
    "init_q_diag_jitter": 1e-4,
    "ou_a_init_primary": 0.95,
    "ou_a_init_fallback": 0.5,
    "estep_max_newton_opt": 60,
    "estep_tol_opt": 1e-9,
    "estep_max_newton_final": 80,
    "estep_tol_final": 1e-10,
    "filter_max_newton": 25,
    "filter_tol": 1e-9,
    "fallback_on": "optimizer_failure_or_final_newton_not_converged",
}

SIM_GATES = {
    "G-SIM-FIN": {
        "require_all_finite": True,
        "require_final_newton_converged_all": True,
        "pmf_rowsum_max_err_max": PMF_ROWSUM_TOL,
    },
    "G-SIM-OU-LL": {
        "truths": ["S_OU2_090", "S_OU2_095"],
        "delta_ll_min_strict": 1.0,
        "required_count": 6,
    },
    "G-SIM-RW-LL": {
        "truths": ["S_RW2"],
        "delta_ll_max_strict": 0.0,
        "required_count": 3,
    },
    "G-SIM-OU-A": {
        "truths": ["S_OU2_090", "S_OU2_095"],
        "abs_a_err_max": 0.10,
        "required_count": 6,
    },
    "G-SIM-RW-A": {
        "truths": ["S_RW2"],
        "a_hat_ou_min": 0.98,
        "required_count": 3,
    },
    "G-SIM-OPT": {
        "truths": ["S_OU2_090", "S_OU2_095", "S_RW2"],
        "require_success_both_arms": True,
        "required_count": 9,
    },
}

REAL_ENDPOINTS = {
    "ou_evidence_delta_ll_min_strict": 1.0,
    "rw_evidence_delta_ll_max_strict": -1.0,
    "direction_labels": {
        "ou_favored": "delta_ll > 1.0",
        "rw_favored": "delta_ll < -1.0",
        "indistinguishable": "-1.0 <= delta_ll <= 1.0",
    },
    "branch_rule": (
        "n_ou_favored >= 4 and median(delta_ll) > 1.0 and n_rw_favored <= 1 -> "
        "ou_mean_reversion_supported_panel; "
        "n_rw_favored >= 4 and median(delta_ll) < -1.0 and n_ou_favored <= 1 -> "
        "rw_drift_supported_panel; otherwise -> drift_dynamics_not_resolved"
    ),
    "n_ou_favored_min_b1": 4,
    "median_delta_ll_min_b1": 1.0,
    "n_rw_favored_max_b1": 1,
    "n_rw_favored_min_b2": 4,
    "median_delta_ll_max_b2": -1.0,
    "n_ou_favored_max_b2": 1,
    "branch_labels": {
        "b1": "ou_mean_reversion_supported_panel",
        "b2": "rw_drift_supported_panel",
        "b3": "drift_dynamics_not_resolved",
    },
    "secondary_descriptive_only": [
        "predictive_nll",
        "delta_nll",
        "Q_eigenvalues_desc",
        "Q_matrices",
        "b_hat",
    ],
}

DISCLOSURE = {
    "panel_source": "same public IBL Brain-Wide Map release; same 7 animals as P2 Co-Smoothing",
    "same_panel_as_p2_cosmoothing": True,
    "independent_cohort_replication_claim": False,
    "new_laboratory_or_external_cohort_claim": False,
    "external_validation_performed": False,
    "overlap_with_p1_joint_cohort": [],
    "p1_joint_cohort": P1_COHORT,
    "p1_external_replication_reused": False,
    "m3_scope_verbatim": (
        "Independent-animal repeat of the secondary short-time contrast in the same "
        "IBL Brain-Wide Map release. No new laboratory or external-cohort claim; no "
        "online release-clock, cross-animal fit, behavioral predictor, generation, H0 "
        "or Blind-6 access, or changes to existing artifacts or strategies."
    ),
    "m4_source_audit_boundary": (
        "M4 source audit is a read-only metadata/AP-corroboration audit of six "
        "different subjects (ranks 31-36); it is not P2 data, not an alignment "
        "validation, and does not enter P2 analysis."
    ),
}

REFS_EXTRA = [
    "results/magi_hg/m8_rwplds_real_protocol.json",
    P2_COSMO_PROTOCOL,
    M3_PROTOCOL,
    M4_AUDIT_PROTOCOL,
]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _canonical_sha(obj) -> str:
    s = json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _canonicalize_c2(U: np.ndarray) -> np.ndarray:
    C = np.array(U[:, :2], dtype=np.float64, copy=True)
    for j in range(C.shape[1]):
        idx = int(np.argmax(np.abs(C[:, j])))
        if C[idx, j] < 0.0:
            C[:, j] *= -1.0
    return C


def main() -> None:
    assert _sha(ROOT / M8_PROTOCOL) == M8_SHA, "M8 protocol SHA mismatch"
    assert _sha(ROOT / P2_COSMO_PROTOCOL) == P2_COSMO_SHA, "P2 cosmo protocol SHA mismatch"
    assert _sha(ROOT / M3_PROTOCOL) == M3_SHA, "M3 protocol SHA mismatch"
    assert _sha(ROOT / M4_AUDIT_PROTOCOL) == M4_AUDIT_SHA, "M4 audit protocol SHA mismatch"

    design_sha = _sha(ROOT / DESIGN_DOC)
    m8 = _load_json(M8_PROTOCOL)
    assert m8["scored"] is False and m8["promotion"] == "none"
    assert m8["strong_unit_rule"]["threshold"] == STRONG_THRESHOLD
    assert m8["data"]["bin250"].keys() >= set(PANEL_7)
    assert set(m8["strong_unit_rule"]["per_animal"].keys()) == set(PANEL_7)
    assert m8["strong_unit_rule"]["rule"].startswith("S_a = {u: w_u >= 1.0}")

    # Frozen panel order is the p2_cosmoothing.ANIMALS order; assert literal match.
    p2c = _load_json(P2_COSMO_PROTOCOL)
    assert list(p2c["animals"]) == PANEL_7, (p2c["animals"], PANEL_7)

    refs: dict[str, str] = {}
    for rel in FROZEN_CODE + REFS_EXTRA + [DESIGN_DOC]:
        path = ROOT / rel
        assert path.is_file(), rel
        refs[rel] = _sha(path)

    animals_out = {}
    for animal in PANEL_7:
        data = m8["data"]["bin250"][animal]
        strong = m8["strong_unit_rule"]["per_animal"][animal]
        fit_path = data["fit_counts_path"]
        eval_path = data["eval_counts_path"]
        plds_path = data["plds_fit_path"]
        meta_path = data["fitmeta_path"]
        for path_field, sha_field in [
            ("fit_counts_path", "fit_counts_sha256"),
            ("eval_counts_path", "eval_counts_sha256"),
            ("plds_fit_path", "plds_fit_sha256"),
            ("fitmeta_path", "fitmeta_sha256"),
        ]:
            path_key = data[path_field]
            actual = _sha(ROOT / path_key)
            assert actual == data[sha_field], (animal, path_key)
            refs[path_key] = actual

        Y_fit = np.load(ROOT / fit_path)
        Y_eval = np.load(ROOT / eval_path)
        fitmeta = _load_json(meta_path)
        assert Y_fit.ndim == 2 and Y_eval.ndim == 2
        assert Y_fit.shape == (FIT_BINS, data["n_units"]), (animal, Y_fit.shape)
        assert Y_eval.shape == (EVAL_BINS, data["n_units"]), (animal, Y_eval.shape)
        assert int(Y_fit.sum()) == int(data["fit_counts_sum"])
        assert int(Y_eval.sum()) == int(data["eval_counts_sum"])
        assert str(fitmeta.get("plds_fit_sha256", "")) == data["plds_fit_sha256"]
        assert str(fitmeta.get("plds_fit_path", "")) == plds_path

        with np.load(ROOT / plds_path) as z:
            C4 = np.array(z["C"], dtype=np.float64)
        assert C4.shape == (data["n_units"], 4)
        assert np.all(np.isfinite(C4))
        mu_hat = Y_fit.mean(axis=0)
        sqnorm = np.sum(C4 * C4, axis=1)
        w = sqnorm * mu_hat
        units = [int(u) for u in np.where(w >= STRONG_THRESHOLD)[0]]
        assert units == [int(u) for u in strong["units"]], (animal, units, strong["units"])
        assert len(units) == int(strong["n_selected"])
        idx = np.array(units, dtype=np.int64)
        # M8 stored summaries are rounded to 6 decimals; verify both raw rule and stored.
        stored_norm = np.array(strong["loading_norm"], dtype=np.float64)
        stored_mu = np.array(strong["mu_per_bin"], dtype=np.float64)
        stored_w = np.array(strong["w"], dtype=np.float64)
        assert np.max(np.abs(np.sqrt(sqnorm[idx]) - stored_norm)) < 1e-5
        assert np.max(np.abs(mu_hat[idx] - stored_mu)) < 1e-5
        assert np.max(np.abs(w[idx] - stored_w)) < 1e-5
        assert abs(float(w[idx].sum()) - float(strong["sum_w"])) < 1e-4

        C4s = C4[idx, :]
        U, S, Vt = np.linalg.svd(C4s, full_matrices=False)
        C2 = _canonicalize_c2(U)
        ortho_err = float(np.max(np.abs(C2.T @ C2 - np.eye(2))))
        assert ortho_err < 1e-12, (animal, ortho_err)
        c2_sha = _canonical_sha(C2.tolist())

        animals_out[animal] = {
            "fit_counts_path": fit_path,
            "fit_counts_sha256": data["fit_counts_sha256"],
            "eval_counts_path": eval_path,
            "eval_counts_sha256": data["eval_counts_sha256"],
            "fitmeta_path": meta_path,
            "fitmeta_sha256": data["fitmeta_sha256"],
            "plds_fit_path": plds_path,
            "plds_fit_sha256": data["plds_fit_sha256"],
            "n_units_total": int(data["n_units"]),
            "fit_bins": FIT_BINS,
            "eval_bins": EVAL_BINS,
            "fit_counts_sum": int(data["fit_counts_sum"]),
            "eval_counts_sum": int(data["eval_counts_sum"]),
            "strong_unit_rule": {
                "rule": "w_u = ||C_{4,u}||_2^2 * mean_fit(y_u) >= 1.0",
                "threshold": STRONG_THRESHOLD,
                "units": units,
                "n_selected": len(units),
                "loading_norm": [float(x) for x in np.sqrt(sqnorm[idx])],
                "loading_sqnorm": [float(x) for x in sqnorm[idx]],
                "mu_per_bin": [float(x) for x in mu_hat[idx]],
                "w": [float(x) for x in w[idx]],
                "sum_w": float(w[idx].sum()),
            },
            "c2_rule": (
                "top-2 left singular subspace of frozen k=4 C over strong units; "
                "orthonormal columns; max-abs-component sign canonicalized positive"
            ),
            "c2": C2.tolist(),
            "c2_sha256": c2_sha,
            "c2_orthonormal_max_abs_err": ortho_err,
            "c4_singular_values_top4": [float(x) for x in S[:4]],
        }

    proto = {
        "schema": "magi_hg.p2_multidimensional_drift.protocol.v1",
        "task": "MAGI-HG P2 Multidimensional Drift",
        "question": (
            "Can a shared d=2 latent intercept drift be identified by a 2-cell "
            "structured OU2 vs RW2 fit, and does the 250 ms real 7-animal strong-unit "
            "subset favor OU mean reversion or RW drift?"
        ),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scored": False,
        "promotion": "none",
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": design_sha,
        "scope": {
            "primary_resolution_bin_ms": BIN_MS,
            "stages": [
                "2-cell identifiability simulation (S_OU2 vs S_RW2)",
                "250 ms real strong-unit subset (7 animals, d=2)",
            ],
            "latent_dim": K_LAT,
            "latent_dynamics": ["OU2", "RW2"],
            "external_validation": False,
            "repeats_or_extends_k1_rwplds": False,
            "m8_k1_rwplds_status_disclosure": "prior k=1 RW-PLDS real result was archived not_usable; P2 does not override it",
            "fit_window_only": True,
            "eval_window_never_used_for_estimation": True,
            "no_post_hoc_real_threshold_changes": True,
        },
        "animals_order": PANEL_7,
        "animals_data": animals_out,
        "disclosure": DISCLOSURE,
        "geometry": {
            "bin_ms": BIN_MS,
            "dt": DT,
            "fit_bins": FIT_BINS,
            "eval_bins": EVAL_BINS,
            "total_bins": TOTAL_BINS,
            "fit_window_s": FIT_BINS * DT,
            "eval_window_s": EVAL_BINS * DT,
            "latent_dim": K_LAT,
            "mc_draws": MC_DRAWS,
            "n_grid": N_GRID,
            "pred_obs_cap": PRED_OBS_CAP,
            "pmf_rowsum_max_err_tol": PMF_ROWSUM_TOL,
            "reference_c2_rule": "per animal: SVD of frozen k=4 C rows at strong units, top-2 left singular vectors, sign canonicalized",
            "sim_c_matrix": "I_2",
        },
        "simulation": {
            "truth_specs": SIM_TRUTH_SPECS,
            "seeds": SIM_SEEDS,
            "primary_truths": SIM_PRIMARY_TRUTHS,
            "boundary_truths": SIM_BOUNDARY_TRUTHS,
            "n_datasets": len(SIM_TRUTH_SPECS) * len(SIM_SEEDS),
            "n_primary_datasets": len(SIM_PRIMARY_TRUTHS) * len(SIM_SEEDS),
            "n_boundary_datasets": len(SIM_BOUNDARY_TRUTHS) * len(SIM_SEEDS),
            "n_arms": 2,
            "n_fits_total": len(SIM_TRUTH_SPECS) * len(SIM_SEEDS) * 2,
            "total_bins": TOTAL_BINS,
            "fit_bins": FIT_BINS,
            "eval_bins": EVAL_BINS,
            "dt": DT,
            "generator": {
                "r_ang": TRUTH_R_ANG,
                "amp": TRUTH_AMP,
                "mu": TRUTH_MU,
                "b": TRUTH_B,
                "eta_clip": TRUTH_ETA_CLIP,
                "rw_q_diag": RW_Q_DIAG,
                "ou_q_rule": "Q = (1 - a_true^2) * Vss; Vss = R diag(amp) R^T",
                "ou_z0_rule": "z0 = chol(Vss) @ N(0,I_2)",
                "rw_z0_rule": "zeros(2)",
                "rw_q_rule": "Q = R diag(rw_q_diag) R^T; z_{t+1}=z_t+chol(Q)@N(0,I_2)",
                "ou_z_rule": "z_{t+1}=a_true*z_t+chol(Q)@N(0,I_2)",
                "observation_rule": "Y ~ Poisson(dt * exp(clip(b + z, -eta_clip, eta_clip)))",
                "rng_rule": "np.random.default_rng(seed); draw Q/z0, then T-1 2D normals, then Y once",
                "data_sha_rule": "sha256(ascontiguousarray(Y.astype(int64)).tobytes())",
            },
            "fit_uses_fit_slice": "Y[:440]",
            "prediction_uses": "filter full Y[:720]; one-step predictive pmf at j=440..719",
        },
        "fitter": FITTER,
        "seed_derivation": {
            "prefix": "magi_hg.p2_multidimensional_drift.v1|",
            "data_rng": "np.random.default_rng(seed) with integer SIM_SEEDS (no prefix)",
            "prediction_rng": (
                "seed_stream(prefix,'pred',cell_label,int(j)) = "
                "int(sha256(prefix|'pred'|cell_label|j)[:12],16) % 2**31"
            ),
            "sim_cell_label": "f'{truth_label}_s{seed}'",
            "real_cell_label": "f'real_{animal}'",
            "fit_rng": "deterministic; no random restarts",
        },
        "sim_gates": SIM_GATES,
        "endpoints": REAL_ENDPOINTS,
        "gates": {
            "G-PROTO": "protocol SHA constant, design doc SHA, constants, panel order, reference SHAs, flags",
            "G-DATA": "7 real animal cells + 18 sim cells present; source SHAs, strong units, C2, sim data hashes match",
            "G-SIM": "sim_score sim_gate_pass is true",
            "G-FIN": "all 14 real fits/predictions finite; final newton converged; pmf rowsum <= 1e-9; flags present",
            "G-BRANCH": "per-animal direction and 7-animal branch follow frozen rules",
        },
        "gate_constants": {
            "sim_ou_primary_delta_ll_min_strict": 1.0,
            "sim_rw_primary_delta_ll_max_strict": 0.0,
            "sim_ou_primary_abs_a_err_max": 0.10,
            "sim_rw_primary_a_hat_min": 0.98,
            "sim_require_all_finite": True,
            "sim_require_final_newton_converged_all": True,
            "sim_require_primary_opt_success": True,
            "sim_pmf_rowsum_max_err_max": PMF_ROWSUM_TOL,
            "real_ou_evidence_delta_ll_min_strict": 1.0,
            "real_rw_evidence_delta_ll_max_strict": -1.0,
            "real_b1_n_ou_min": 4,
            "real_b1_median_min": 1.0,
            "real_b1_n_rw_max": 1,
            "real_b2_n_rw_min": 4,
            "real_b2_median_max": -1.0,
            "real_b2_n_ou_max": 1,
        },
        "reference_artifacts": dict(sorted(refs.items())),
        "n_reference_artifacts": len(refs),
    }
    out = ROOT / OUT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(proto, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    out.write_text(text, encoding="utf-8")
    print("wrote", OUT_PATH)
    print("protocol_sha256", _sha(out))
    print("design_doc_sha256", design_sha)
    print("n_reference_artifacts", len(refs))
    print("animals_units", {a: animals_out[a]["strong_unit_rule"]["n_selected"] for a in PANEL_7})
    print("c2_shas", {a: animals_out[a]["c2_sha256"][:12] for a in PANEL_7})


if __name__ == "__main__":
    main()
