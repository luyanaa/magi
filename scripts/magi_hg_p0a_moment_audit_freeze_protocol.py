"""Freeze protocol for MAGI-HG P0-A Poisson-lognormal Moment Audit.

Reads only frozen artifacts/design doc; writes the new protocol JSON.
No archived files are modified. Run from repo root with PYTHONPATH="$(pwd)".
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESIGN_DOC = "docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md"
OUT_PATH = "results/magi_hg/p0a_moment_audit_protocol.json"

P1_PROTOCOL = "results/magi_hg/p1_external_mouse_replication_protocol.json"
P1_SCORE = "results/magi_hg/p1_external_mouse_replication_score.json"
P1_CELL_DIR = "results/magi_hg/p1_external_mouse_replication_cells"
M3_PROTOCOL = "results/magi_hg/m3_ibl_short_replication_v1_protocol.json"
M3_SPLIT = "results/magi_hg/m3_ibl_short_replication_v1_split.json"
M3_RESULTS = "results/magi_hg/m3_ibl_short_replication_v1_results.json"
M0_PROTOCOL = "results/magi_hg/m0_ibl_v1_protocol.json"

UPSTREAM_CODE = [
    "experiments/magi_hg_round/launch_contract.py",
    "experiments/magi_hg_round/m0_ibl.py",
    "experiments/magi_hg_round/m0_ibl_ranges.py",
    "experiments/magi_hg_round/m0_ibl_sources.py",
    "experiments/magi_hg_round/m1_ibl_temporal.py",
    "experiments/magi_hg_round/m2_ibl_loao_v2.py",
    "experiments/magi_hg_round/m2_ibl_v3_replay.py",
    "experiments/magi_hg_round/m2_ibl_v3_screen.py",
    "experiments/magi_hg_round/m3_ibl_abc_neural.py",
    "experiments/magi_hg_round/m3_ibl_launch.py",
    "experiments/magi_hg_round/m3_ibl_short_assay.py",
    "experiments/magi_hg_round/m3_ibl_short_replication.py",
    "experiments/magi_hg_round/m6_1a_machinery_v3.py",
    "experiments/magi_hg_round/m6_count_lds_v3.py",
    "experiments/magi_hg_round/m6_plds.py",
    "experiments/magi_hg_round/p2_cosmoothing.py",
    "experiments/magi_hg_round/p2_obs_scaling.py",
    "experiments/magi_hg_round/p1_external_mouse_replication.py",
]

ANIMALS = ("ZM_2240", "ZFM-02373", "UCLA034", "ZM_2241", "CSH_ZAD_029", "KS094")
WINDOWS = {
    "ZM_2240": [30, 210],
    "ZFM-02373": [60, 240],
    "UCLA034": [30, 210],
    "ZM_2241": [30, 210],
    "CSH_ZAD_029": [90, 270],
    "KS094": [180, 360],
}
PANEL_7 = (
    "CSH_ZAD_025",
    "DY_009",
    "DY_016",
    "KS043",
    "PL033",
    "PL050",
    "UCLA048",
)
PROBES = (12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8)
POOL = tuple(i for i in range(40) if i not in PROBES)
ORIGINS = tuple(480 + 4 * i for i in range(48))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def main() -> None:
    assert len(POOL) == 28 and len(ORIGINS) == 48 and ORIGINS[-1] == 668
    assert not (set(ANIMALS) & set(PANEL_7))

    p1 = _load_json(P1_PROTOCOL)
    assert tuple(p1["animals_order"]) == ANIMALS
    m3_split = _load_json(M3_SPLIT)
    m3_results = _load_json(M3_RESULTS)
    assert list(m3_split["subjects"]) == list(ANIMALS)
    assert [a["subject"] for a in m3_results["animals"]] == list(ANIMALS)

    animals = {}
    p1_cells = {}
    for animal in ANIMALS:
        cell_rel = f"{P1_CELL_DIR}/{animal}_external_mouse_replication_cell.json"
        cell = _load_json(cell_rel)
        assert cell["animal"] == animal
        assert cell["scored"] is False and cell["promotion"] == "none"
        assert cell["source"]["counts_shape"] == [720, 40]
        assert cell["source"]["window_s_half_open"] == WINDOWS[animal]
        assert tuple(cell["source"]["probe_indices"]) == PROBES
        assert tuple(cell["source"]["pool_indices"]) == POOL
        p1_animal = p1["animals"][animal]
        animals[animal] = {
            "subject": animal,
            "lab": p1_animal["lab"],
            "eid": p1_animal["eid"],
            "pid": p1_animal["pid"],
            "window_s_half_open": WINDOWS[animal],
            "all_m3_windows_s_half_open": p1_animal["all_m3_windows_s_half_open"],
            "probe_indices": list(PROBES),
            "pool_indices": list(POOL),
            "counts_shape": [720, 40],
        }
        p1_cells[animal] = {
            "cell_path": cell_rel,
            "counts_sha256": cell["source"]["counts_sha256"],
            "model_full": cell["model_full"],
            "risk_full": {
                "risk1_mean": cell["risk"]["full"]["risk1_mean"],
                "risk2_mean": cell["risk"]["full"]["risk2_mean"],
                "entropy1_mean": cell["risk"]["full"]["entropy1_mean"],
            },
            "decoder_available_in_archive": False,
        }

    refs = {}
    for rel in [
        M0_PROTOCOL,
        M3_PROTOCOL,
        M3_SPLIT,
        M3_RESULTS,
        P1_PROTOCOL,
        P1_SCORE,
        *[v["cell_path"] for v in p1_cells.values()],
        *UPSTREAM_CODE,
    ]:
        p = ROOT / rel
        assert p.is_file(), f"missing reference: {rel}"
        refs[rel] = _sha(p)
    design_sha = _sha(ROOT / DESIGN_DOC)

    proto = {
        "schema": "magi_hg.p0a_moment_audit.protocol.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": design_sha,
        "scope": (
            "P0-A Poisson-lognormal moment audit on the frozen six-mouse P1 external "
            "replication cohort and frozen full-pool k=4 Poisson PLDS. Audit analytic, "
            "Monte Carlo, empirical and grid-tail predictive moments by animal/probe/horizon; "
            "diagnose latent posterior covariance, process noise Q, free-generation initial "
            "conditions, plug-in vs posterior-integrated decoders, exponential emission Fano "
            "amplification, and MC tail/grid truncation. No rescoring, promotion, new cohort "
            "or independent replication claim."
        ),
        "scored": False,
        "promotion": "none",
        "animals_order": list(ANIMALS),
        "animals": animals,
        "independence": {
            "seven_panel_animals": list(PANEL_7),
            "overlap_with_7_panel": sorted(set(ANIMALS) & set(PANEL_7)),
            "same_animals_as_p1_external_mouse_replication": True,
            "independent_cohort_replication_claim": False,
            "new_laboratory_or_external_cohort_claim": False,
            "same_public_release_as_7_panel": True,
            "source_side_isolation_partition_claim": False,
            "m3_assay_score_reuse": False,
            "p2_obs_scaling_archive_rescored": False,
            "p2_erratum_v2_boundary": (
                "H(p*,q)=H(p*)+D_KL(p*||q); a negative E_REAL-E_BAYES_H entropy gap alone "
                "does not imply over-diffusion and must be interpreted with coverage, "
                "randomized PIT, conditional variance and tail calibration."
            ),
        },
        "geometry": {
            "bin_ms": 250,
            "dt": 0.25,
            "fit_bins": 440,
            "eval_bins": 280,
            "total_bins": 720,
            "horizon_bins": 8,
            "h1s_bins": 4,
            "h2s_bins": 8,
            "origins_r0": list(ORIGINS),
            "n_origins": 48,
            "origin_step_bins": 4,
            "probes": list(PROBES),
            "pool": list(POOL),
            "n_grid": 200,
            "mc_draws": 256,
            "mc_seed_base": 90601,
            "mc_seed_stride": 7919,
            "decoder_ridge": 1e-6,
            "k_lat": 4,
            "em_config": {
                "max_iterations": 150,
                "rel_tol": 1e-5,
                "spectral_cap": 0.995,
            },
            "eta_clip": 40.0,
        },
        "model": {
            "kind": "poisson_plds",
            "source": "p1_external_mouse_replication full-pool fit",
            "seed_prefix": "magi_hg.p1_external_mouse_replication.v1|",
            "seed_rule": (
                "sha256('magi_hg.p1_external_mouse_replication.v1|' + '|'.join(parts))"
                "[:12] mod 2**31; full fit ('fit','full',animal)"
            ),
            "filter_steps": 668,
            "decoder_fit_window_bins": 440,
            "p1_cells": p1_cells,
            "repro_tol": 1e-8,
            "repro_check_fields": [
                "seed",
                "em_iterations",
                "converged",
                "fit_loglik_laplace",
                "spectral_radius_A",
                "risk1_mean",
                "risk2_mean",
                "entropy1_mean",
            ],
        },
        "audit": {
            "projection_formulas": {
                "state_mean": "m_h = A^h m_o",
                "state_cov": "P_h = A^h P_o (A^h)^T + Q_h",
                "Q_h_recursion": "Q_0=0; Q_h = A Q_{h-1} A^T + Q",
                "stationary_cov": "P_inf = solve_discrete_lyapunov(A,Q)",
                "count_mean": "E[Y] = dt*exp(b + c^T m_h + 0.5*v)",
                "count_var": (
                    "Var[Y] = E[Y] + dt^2*exp(2*(b+c^T m_h) + 2*v)*(exp(v)-1), "
                    "v = c^T P_h c"
                ),
                "pooled_moments": "pooled_var = mean_o(Var_o) + var_o(E_o, ddof=1)",
            },
            "stationary_free_generation": {
                "init": "mu0=0, V0=P_inf",
                "empirical_window": "eval 280 bins per probe",
                "mc_draws": 8192,
                "seed_rule": (
                    "sha256('magi_hg.p0a_moment_audit.v1|' + "
                    "'mc_freegen|animal|probe_ordinal')[:12] mod 2**31"
                ),
            },
            "mc_convergence": {
                "reps": 5,
                "s_grid": [64, 128, 256, 512, 1024, 4096],
                "nested_prefix": True,
                "seed_rule": (
                    "sha256('magi_hg.p0a_moment_audit.v1|' + "
                    "'mc_conv|animal|rep|origin_index')[:12] mod 2**31"
                ),
            },
            "mc_seed_variability": {
                "reps": 4,
                "s": 256,
                "seed_rule": (
                    "sha256('magi_hg.p0a_moment_audit.v1|' + "
                    "'mc_seed|animal|rep|origin_index')[:12] mod 2**31"
                ),
            },
            "tail": {
                "thresholds": [10, 20, 50, 100, 200],
                "reference_draws": 8192,
                "reference_seed_rule": (
                    "sha256('magi_hg.p0a_moment_audit.v1|' + "
                    "'mc_tail|animal|origin_index')[:12] mod 2**31"
                ),
                "grid_pmf": {
                    "n_grid": 200,
                    "mc_draws": 256,
                    "seed": "P1 baseline MC_SEED_BASE + origin_index*MC_SEED_STRIDE",
                },
            },
            "decoder_integration": {
                "method": "tensor Gauss-Hermite posterior-integrated Poisson-lognormal ridge",
                "order": 5,
                "n_nodes": 625,
                "ridge": 1e-6,
                "optimizer": "L-BFGS-B",
                "maxiter": 300,
                "init": "plug-in fit_probe_decoders (a, W)",
                "objective": (
                    "sum_t log sum_s omega_s Poisson(y_t | dt*exp(a+w^T z_{t,s})) "
                    "- 0.5*ridge*||w||^2"
                ),
                "require_converged": True,
                "objective_improvement_tol": 1e-8,
            },
        },
        "metrics": {
            "per_probe_horizon": [
                "cPc_mean/min/max/by_origin",
                "posterior_proj_var_mean",
                "q_finite_proj_var",
                "cov_decomp_max_abs_residual",
                "analytic conditional/pooled moments and Fano",
                "analytic variance components and linearization relative difference",
                "mc baseline conditional/pooled moments, relative errors, projection variance error",
                "empirical moments, standardized residual summaries, empirical max future count",
                "mc convergence by sample size and seed variability",
                "tail probabilities (model baseline/reference/grid/empirical) and grid tail mass",
                "decoder integrated analytic moments and residual comparison",
            ],
            "per_probe": [
                "cPinf_c, cQc, cQ_to_cPinf",
                "stationary analytic/MC/empirical moments",
                "decoder integration coefficients/objective",
                "observed max counts and grid exceedance counts",
            ],
            "raw_archive": [
                "P_h projected cPc by origin",
                "model params A,Q,mu0,V0,C_pool,b_pool,decoder_a,decoder_W",
            ],
        },
        "gates": {
            "G-PROTO": "protocol SHA recalculated; schema/design SHA/references/flags pass",
            "G-DATA": "load_animal_counts gdata checks; counts SHA/shape equal archived P1 external cell",
            "G-REPRO": "recomputed full fit/risk summaries equal archived P1 external cell within 1e-8",
            "G-CAUSAL": "post-origin counts zeroed leaves filter state bitwise unchanged (max_abs_diff=0.0)",
            "G-NLB": "probe fit-count permutation leaves full-pool PLDS params bitwise unchanged (max_abs_diff=0.0)",
            "G-FIN": (
                "all scalars finite; spectral radius <= 0.995+1e-9; pmf rows sum to 1 <=1e-8; "
                "P_h min eig >= -1e-9; covariance decomposition and Lyapunov relative residual "
                "<=1e-8; integrated decoders converged with objective no worse than init"
            ),
        },
        "references": refs,
    }
    out = ROOT / OUT_PATH
    out.write_text(json.dumps(proto, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"written": OUT_PATH, "sha256": _sha(out)}, indent=1))


if __name__ == "__main__":
    main()
