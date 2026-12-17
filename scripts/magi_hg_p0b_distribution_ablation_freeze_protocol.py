"""Freeze protocol for MAGI-HG P0-B same-mean predictive distribution ablation.

Reads only frozen artifacts/design doc; writes the new protocol JSON.
No archived files are modified. Run from repo root with PYTHONPATH="$(pwd)".
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESIGN_DOC = "docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md"
OUT_PATH = "results/magi_hg/p0b_distribution_ablation_protocol.json"

P1_PROTOCOL = "results/magi_hg/p1_external_mouse_replication_protocol.json"
P1_SCORE = "results/magi_hg/p1_external_mouse_replication_score.json"
P1_CELL_DIR = "results/magi_hg/p1_external_mouse_replication_cells"
M3_PROTOCOL = "results/magi_hg/m3_ibl_short_replication_v1_protocol.json"
M3_SPLIT = "results/magi_hg/m3_ibl_short_replication_v1_split.json"
M3_RESULTS = "results/magi_hg/m3_ibl_short_replication_v1_results.json"
M0_PROTOCOL = "results/magi_hg/m0_ibl_v1_protocol.json"

P0A_PROTOCOL = "results/magi_hg/p0a_moment_audit_protocol.json"
P0A_SCORE = "results/magi_hg/p0a_moment_audit_score.json"
P0A_VALIDATION = "results/magi_hg/p0a_moment_audit_validation.json"
P0A_CELL_DIR = "results/magi_hg/p0a_moment_audit_cells"
P0A_FREEZE_SCRIPT = "scripts/magi_hg_p0a_moment_audit_freeze_protocol.py"
P0A_RUNNER = "experiments/magi_hg_round/p0a_moment_audit.py"
P0A_RESULTS_DOC = "docs/MAGI_HG_P0A_MOMENT_AUDIT_RESULTS.zh-CN.md"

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
S3_TRAIN_ORIGINS = tuple(200 + 4 * i for i in range(60))
S3_TRAIN_HORIZON = 4
S3_S_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
S3_TIE_TOL = 1e-12
QUAD_LOG_LAM_MIN = math.log(1e-8)
QUAD_LOG_LAM_MAX = math.log(500.0)
QUAD_MAX_STEP = 0.025
QUAD_N_NODES = int(math.ceil((QUAD_LOG_LAM_MAX - QUAD_LOG_LAM_MIN) / QUAD_MAX_STEP)) + 1
TAIL_THRESHOLDS = (10, 20, 50, 100, 200)
COEXCEED_THRESHOLDS = (10, 20, 50)
JOINT_H = 4
S_PRED_DRAWS = 2048
S_ENERGY_DRAWS = 256
JOINT_ETA_CLIP = 30.0
NLL_FLOOR = 1e-300
ENTROPY_FLOOR = 1e-300


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def main() -> None:
    assert len(POOL) == 28 and len(ORIGINS) == 48 and ORIGINS[-1] == 668
    assert len(S3_TRAIN_ORIGINS) == 60 and S3_TRAIN_ORIGINS[0] == 200 and S3_TRAIN_ORIGINS[-1] == 436
    assert not (set(ANIMALS) & set(PANEL_7))
    assert QUAD_N_NODES == 987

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

    p0a_cells = {}
    for animal in ANIMALS:
        cell_rel = f"{P0A_CELL_DIR}/{animal}_p0a_moment_audit_cell.json"
        cell = _load_json(cell_rel)
        assert cell["animal"] == animal
        assert cell["scored"] is False and cell["promotion"] == "none"
        p0a_cells[animal] = {
            "cell_path": cell_rel,
            "cell_schema": cell["schema"],
            "tail_grid_by_probe_horizon": {
                str(probe): {
                    str(h): cell["probes"][str(probe)]["by_horizon"][str(h)]["tail"]["grid_tail"]
                    for h in (4, 8)
                }
                for probe in PROBES
            },
        }

    refs = {}
    for rel in [
        DESIGN_DOC,
        M0_PROTOCOL,
        M3_PROTOCOL,
        M3_SPLIT,
        M3_RESULTS,
        P1_PROTOCOL,
        P1_SCORE,
        *[v["cell_path"] for v in p1_cells.values()],
        P0A_PROTOCOL,
        P0A_SCORE,
        P0A_VALIDATION,
        *[v["cell_path"] for v in p0a_cells.values()],
        P0A_FREEZE_SCRIPT,
        P0A_RUNNER,
        P0A_RESULTS_DOC,
        *UPSTREAM_CODE,
    ]:
        p = ROOT / rel
        assert p.is_file(), f"missing reference: {rel}"
        refs[rel] = _sha(p)
    design_sha = _sha(ROOT / DESIGN_DOC)

    proto = {
        "schema": "magi_hg.p0b_distribution_ablation.protocol.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": design_sha,
        "scope": (
            "P0-B same-mean predictive distribution ablation S0-S4 on the frozen six-mouse "
            "P1 external replication cohort and frozen full-pool k=4 Poisson PLDS. All arms "
            "share the analytic predictive mean unless explicitly noted; fit-window-only "
            "parameter fitting/calibration; eval-window-only scoring. Answers whether the "
            "conditional mean dominates, whether latent uncertainty improves marginal "
            "probabilistic prediction, and whether shared latent states improve joint "
            "prediction. No rescoring, promotion, independent cohort, external validation, "
            "or unified stochastic-realization claim."
        ),
        "scored": False,
        "promotion": "none",
        "animals_order": list(ANIMALS),
        "animals": animals,
        "independence": {
            "seven_panel_animals": list(PANEL_7),
            "overlap_with_7_panel": sorted(set(ANIMALS) & set(PANEL_7)),
            "same_animals_as_p1_external_mouse_replication": True,
            "same_animals_as_p0a_moment_audit": True,
            "independent_cohort_replication_claim": False,
            "new_laboratory_or_external_cohort_claim": False,
            "external_validation_claim": False,
            "same_public_release_as_7_panel": True,
            "source_side_isolation_partition_claim": False,
            "m3_assay_score_reuse": False,
            "p2_obs_scaling_archive_rescored": False,
            "p2_erratum_v2_boundary": (
                "H(p*,q)=H(p*)+D_KL(p*||q); a negative E_REAL-E_BAYES_H entropy gap alone "
                "does not imply over-diffusion and must be interpreted with coverage, "
                "randomized PIT, conditional variance and tail calibration."
            ),
            "same_cohort_different_endpoint_or_dimension_not_independent_replication": True,
            "thresholds_pre_registered_no_post_hoc_adjustment": True,
            "s3_limitation": (
                "S3 changes only the predictive distribution (variance scaling and mean "
                "correction of the emission log-rate); it does not modify A, Q or the "
                "generative law, so scoring-layer calibration is not complete generative-"
                "model calibration and S3 is not a unified stochastic realization."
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
            "s3_train_origins_r0": list(S3_TRAIN_ORIGINS),
            "s3_train_horizon": S3_TRAIN_HORIZON,
            "s3_s_grid": list(S3_S_GRID),
            "s3_tie_tol": S3_TIE_TOL,
            "quadrature": {
                "rule": (
                    "uniform grid in u=log(lambda) over [log(1e-8), log(500)] with "
                    "n_nodes=ceil((HI-LO)/0.025)+1=987 and trapezoidal weights"
                ),
                "log_lambda_min": QUAD_LOG_LAM_MIN,
                "log_lambda_max": QUAD_LOG_LAM_MAX,
                "max_step": QUAD_MAX_STEP,
                "n_nodes": QUAD_N_NODES,
                "lower_tail_at_y0": "P(u<LO) added to pmf[0] via 0.5*erfc((mu_eta-LO)/(sd*sqrt(2)))",
                "terminal_mass": "pmf[N_GRID]=max(1-sum(pmf[:N_GRID]),0); normalize first N only if sum>1",
            },
            "tail_thresholds": list(TAIL_THRESHOLDS),
            "coverage_levels": [0.5, 0.9],
            "nll_floor": NLL_FLOOR,
            "entropy_floor": ENTROPY_FLOOR,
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
            "decoder_ridge": 1e-6,
            "decoder_source": "p2_obs_scaling.fit_probe_decoders(ms[:440], hist_full[:440], probes, 0.25)",
            "decoder_archive_match": "P0-A verified plugin decoder equals P1 full_score decoder bitwise",
            "p1_cells": p1_cells,
            "p0a_cells": p0a_cells,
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
            "p1_joint_repro_tol": 1e-8,
            "s2_p0a_tail_repro_tol": 1e-8,
        },
        "arms": {
            "order": ["S0", "S1", "S2", "S3", "S4", "S4_uncal"],
            "common_mean": (
                "mu_{o,h,i}=dt*exp(a_i+W_i^T m_h+0.5*v_{o,h,i}) using plugin decoder "
                "(a,W) fit on fit window; v_{o,h,i}=W_i^T P_h W_i; m_h,P_h propagated "
                "h steps from causal filter ms[r0-1],Ps[r0-1] with frozen A,Q"
            ),
            "S0": {
                "definition": "fixed-mean Poisson",
                "mean": "mu",
                "variance": "mu",
                "cross_probe_dependence": "independent",
                "cross_horizon_dependence": "independent",
                "pmf": "Poisson(mu) on 0..N_GRID-1; tail >=N_GRID stored at index N_GRID",
            },
            "S1": {
                "definition": "variance-matched negative binomial",
                "mean": "mu",
                "variance": "mu + mu^2*expm1(v_p)",
                "nb_size": "r=1/expm1(v_p)",
                "nb_prob": "p=r/(r+mu)",
                "degenerate": "v_p<=0 -> Poisson(mu)",
                "cross_probe_dependence": "independent",
                "cross_horizon_dependence": "independent",
                "pmf": "NB(r,p) on 0..N_GRID-1 in log-gamma space; tail at index N_GRID",
            },
            "S2": {
                "definition": "original frozen Poisson-lognormal PLDS mixture",
                "recenter": "none",
                "marginal_pmf": (
                    "per origin index oi, seed=MC_SEED_BASE+oi*MC_SEED_STRIDE, S=256 draws "
                    "of shared latent state for all probes/horizons via P0-A RNG sequence; "
                    "m6._mixture_pmf Poisson over lam with N_GRID=200"
                ),
                "mc_eta_clip": 40.0,
                "joint": (
                    "exact P1 joint_prediction_metrics procedure: seed=sha256('magi_hg.p1_external_mouse_replication.v1|joint|animal')"
                    "[:12] mod 2**31, single sequential numpy Generator across origins, "
                    "S_PRED_DRAWS=2048, S_ENERGY_DRAWS=256, eta clip +/-30, per-origin "
                    "z0~N(ms[r0-1],Ps[r0-1]), 4 steps z=Az+w, eta=zC^T+b, Poisson"
                ),
                "mc_mean_deviation_report": "report mean/max relative deviation of S2 MC mean from mu; do not interpret finite MC deviation as distribution difference",
            },
            "S3": {
                "definition": "fit-window calibrated Poisson-lognormal with shared latent state and per-probe variance scale s_i",
                "calibration_data": (
                    "training origins r0=200,204,...,436 (60) and h=1..4 only (all target "
                    "bins <=439 within fit window; no eval-window data used)"
                ),
                "s_grid": list(S3_S_GRID),
                "s_selection": (
                    "per animal per probe independently: minimize mean observed-point NLL "
                    "over all 60 origins x 4 horizons on s_grid; s=0 is Poisson limit; "
                    "ties within 1e-12 keep smaller s"
                ),
                "log_variance": "v_p'(s)=s_i*v_p",
                "mean_correction": "b_i'=a_i-0.5*(s_i-1)*v_p; mean_eta_i'=a_i+W_i^T m_h-0.5*(s_i-1)*v_p",
                "mean_preservation": "E[Y]=dt*exp(mean_eta_i'+0.5*s_i*v_p)=mu",
                "shared_latent_transform": (
                    "eta_i,h=b_i'+W_i^T m_h+sqrt(s_i)*W_i^T delta_h where "
                    "delta_h=z_h-m_h, delta_0~N(0,P_o), delta_h=A delta_{h-1}+w_h; "
                    "marginal log-variance s_i*v_p and covariance sqrt(s_i*s_j)*W_i^T P_h W_j, "
                    "so correlation matrix across probes is unchanged"
                ),
                "pmf": (
                    "log-rate uniform trapezoid quadrature: prior N(mu_eta_i', s_i*v_p), "
                    "Poisson(y|exp(u)), u in [log(1e-8),log(500)], 987 nodes; s_i=0 -> Poisson(mu)"
                ),
                "limitation": (
                    "only predictive distribution changed; A,Q and generative law unchanged; "
                    "scoring-layer calibration != complete generative-model calibration; "
                    "not a unified stochastic realization"
                ),
            },
            "S4": {
                "definition": "S3 calibrated per-probe marginals with shared dependence removed",
                "marginal": "identical to S3 per-probe calibrated Poisson-lognormal marginal",
                "dependence": "independent latent states per probe at each origin/h; temporal path within each probe retains frozen A,Q; exact marginal and temporal dependence retained",
                "joint_sampling": "independent probe latent paths delta_i~N(0,P_o) propagated by A,Q, transformed with s_i per probe",
            },
            "S4_uncal": {
                "definition": "sensitivity arm: S2 per-probe uncalibrated marginals with shared dependence removed",
                "marginal": "theoretical S2 per-probe Poisson-lognormal marginal (s_i=1, no mean correction); exact quadrature used",
                "dependence": "independent latent states per probe at each origin/h",
            },
            "joint_common": {
                "horizon_bins": JOINT_H,
                "s_pred_draws": S_PRED_DRAWS,
                "s_energy_draws": S_ENERGY_DRAWS,
                "eta_clip": JOINT_ETA_CLIP,
                "seed_rule_non_s2": (
                    "sha256('magi_hg.p0b_distribution_ablation.v1|' + "
                    "'joint|arm|animal')[:12] mod 2**31; one sequential numpy Generator per arm/animal"
                ),
                "seed_rule_s2": "exact P1 joint seed rule retained",
            },
        },
        "metrics": {
            "per_probe_horizon": [
                "nll_mean_over_origins",
                "entropy_mean_over_origins",
                "coverage_50_mean_over_origins",
                "coverage_90_mean_over_origins",
                "pit_mean_over_origins",
                "pit_var_over_origins",
                "pit_ks_over_origins",
                "conditional_mean_mean_over_origins",
                "conditional_var_mean_over_origins",
                "conditional_fano_mean_over_origins",
                "pooled_mean",
                "pooled_var",
                "pooled_fano",
                "tail_pred_by_threshold",
                "tail_emp_by_threshold",
                "tail_abs_diff_by_threshold",
                "tail_abs_diff_mean",
            ],
            "definitions": {
                "nll": "-log(max(pmf_grid[min(y,N_GRID)], 1e-300)) averaged over 48 origins",
                "entropy": "-sum_y p_y*log(max(p_y,1e-300)) over grid 0..N_GRID averaged over origins",
                "coverage": (
                    "equal-tailed central quantile interval on extended support: "
                    "L=min{y:F(y)>=(1-c)/2}, U=min{y:F(y)>=1-(1-c)/2}; covered iff "
                    "L<=y<=U, with U=N_GRID including all y>=N_GRID"
                ),
                "pit": (
                    "u=F(y-1)+U*p(y) with F(-1)=0, grid index min(y,N_GRID), and the same "
                    "frozen U~Uniform(0,1) for all arms; seed=_p0b_seed('pit',animal,origin_index,h,probe)"
                ),
                "pit_summary": "empirical mean, variance (ddof=0), and two-sided KS distance to Uniform(0,1) over 48 origins",
                "conditional_moments": {
                    "S0": "mean=mu; var=mu",
                    "S1": "mean=mu; var=mu+mu^2*expm1(v_p)",
                    "S2": "mean=mu; var=mu+mu^2*expm1(v_p) analytic; S2 finite-MC mean deviation reported separately",
                    "S3": "mean=mu; var=mu+mu^2*expm1(s_i*v_p)",
                    "S4": "mean=mu; var=mu+mu^2*expm1(s_i*v_p)",
                    "S4_uncal": "mean=mu; var=mu+mu^2*expm1(v_p)",
                },
                "pooled_moments": "pooled_var=mean_o(cond_var_o)+var_o(cond_mean_o, ddof=1); pooled_fano=pooled_var/pooled_mean",
                "empirical_moments": "observed future counts over 48 origins: mean, var(ddof=1), fano=var/mean",
                "tail_thresholds": list(TAIL_THRESHOLDS),
                "tail_probability": "P(Y>=k)=sum_{y=k}^{N_GRID} pmf[y]; empirical mean(obs>=k)",
            },
            "joint": {
                "horizon": "1 s cumulative counts over 4 bins from each eval origin",
                "empirical_vectors": "48 origins x 12 probes cumulative counts",
                "energy_score": "mean_i ||draws_i-y|| - 0.5*mean_{i,j} ||draws_i-draws_j|| over first S_ENERGY_DRAWS=256 predictive draws",
                "energy_score_ind": "same energy score after independently permuting each probe column of the 256 draws with the sequential Generator",
                "energy_dependence_skill": "energy_score_ind - energy_score",
                "covariance_metrics": "cov_pred average over origins of np.cov(cum,rowvar=False,ddof=0); cov_emp np.cov(emp_vectors,rowvar=False,ddof=0); cov_rel_frob, corr_rel_frob, trace_ratio, offdiag_abs_mean_pred/emp follow P1 joint_prediction_metrics",
                "coexceedance": {
                    "thresholds": list(COEXCEED_THRESHOLDS),
                    "definition": "for each unordered probe pair (66) and threshold c: mean over origins of P(Y_i>=c and Y_j>=c); empirical over 48 origins, predictive over all S_PRED_DRAWS=2048 draws; report mean over pairs and thresholds plus by-threshold arrays",
                },
                "energy_skill_S2_vs_S4_1s": "ES(S4)-ES(S2); positive favors shared dependence (lower energy score for S2)",
                "energy_skill_S3_vs_S4_1s": "ES(S4)-ES(S3); positive favors shared dependence (lower energy score for S3)",
            },
        },
        "branches": {
            "threshold_animals": 5,
            "n_animals": 6,
            "threshold_cohort_mean": 0.0,
            "latent_uncertainty_marginal": {
                "per_animal_statistic": "mean_probe(NLL_S0_1s - NLL_S2_1s) over 12 probes at h=4",
                "supported_if": "at least 5/6 animals have per_animal_statistic > 0 and cohort mean > 0",
                "verdict_supported": "latent_uncertainty_marginal_supported",
                "verdict_not_supported": "latent_uncertainty_marginal_not_supported",
                "secondary_contrasts": [
                    "mean_probe(NLL_S0_1s - NLL_S3_1s)",
                    "mean_probe(NLL_S1_1s - NLL_S2_1s)",
                    "mean_probe(NLL_S0_1s - NLL_S2_1s) at h=8",
                ],
            },
            "shared_dependence_joint": {
                "per_animal_statistic": "energy_skill_S2_vs_S4_1s = ES(S4)-ES(S2) at 1 s cumulative counts",
                "supported_if": "at least 5/6 animals have per_animal_statistic > 0 and cohort mean > 0",
                "verdict_supported": "shared_dependence_joint_supported",
                "verdict_not_supported": "shared_dependence_joint_not_supported",
                "secondary_contrasts": [
                    "energy_skill_S3_vs_S4_1s = ES(S4)-ES(S3)",
                    "energy_skill_S2_vs_S4_uncal_1s = ES(S4_uncal)-ES(S2)",
                ],
            },
            "questions": {
                "Q1_conditional_mean_dominance": "compare S0 vs S2/S3 marginal NLL at 1 s and 2 s; report sign/counts/cohort means without post-hoc threshold",
                "Q2_latent_uncertainty_marginal": "compare S2/S3 vs S0/S1 marginal NLL, entropy, coverage, PIT, conditional variance/Fano and tail calibration",
                "Q3_shared_dependence_joint": "compare S2/S3 vs S4/S4_uncal 1 s joint energy score, covariance/correlation error and co-exceedance",
            },
        },
        "gates": {
            "G-PROTO": "protocol SHA recalculated; schema/design SHA/references/flags/arms/metrics/branches pass",
            "G-DATA": "load_animal_counts gdata checks; counts SHA/shape equal archived P1 external cell",
            "G-REPRO": "recomputed full fit/risk summaries equal archived P1 external cell within 1e-8; S2 joint metrics equal archived P1 joint_prediction metrics within 1e-8; S2 grid tails equal archived P0-A tail.grid_tail within 1e-8",
            "G-CAUSAL": "post-origin counts zeroed leaves filter state bitwise unchanged (max_abs_diff=0.0)",
            "G-NLB": "probe fit-count permutation leaves full-pool PLDS params bitwise unchanged (max_abs_diff=0.0)",
            "G-FIN": (
                "all scalars finite; spectral radius <= 0.995+1e-9; all arm pmf rows sum to 1 "
                "within 1e-8; S2 marginal pmf reproduces p2.single_unit_predictive_pmf within "
                "1e-8; S3 selected s_i in frozen grid; S3/S4 pmf row sums and tail valid; "
                "decoder plugin match bitwise; S3 calibration uses only training origins inside fit window"
            ),
        },
        "references": refs,
    }
    out = ROOT / OUT_PATH
    out.write_text(json.dumps(proto, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sha = _sha(out)
    print(json.dumps({"written": OUT_PATH, "sha256": sha, "n_references": len(refs)}, indent=1))


if __name__ == "__main__":
    main()
