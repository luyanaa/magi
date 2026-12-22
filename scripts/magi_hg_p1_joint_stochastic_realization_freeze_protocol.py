"""Freeze protocol for MAGI-HG P1 Joint Stochastic Realization.

Reads only frozen M3 artifacts and the design doc; writes the new protocol JSON.
No archived files are modified.  Run from repo root with PYTHONPATH="$(pwd)".
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DESIGN_DOC = "docs/MAGI_HG_P1_JOINT_STOCHASTIC_REALIZATION_DESIGN.zh-CN.md"
OUT_PATH = "results/magi_hg/p1_joint_stochastic_realization_protocol.json"

M3_PROTOCOL = "results/magi_hg/m3_ibl_short_replication_v1_protocol.json"
M3_SPLIT = "results/magi_hg/m3_ibl_short_replication_v1_split.json"
M3_RESULTS = "results/magi_hg/m3_ibl_short_replication_v1_results.json"
M0_PROTOCOL = "results/magi_hg/m0_ibl_v1_protocol.json"

FROZEN_CODE = [
    "experiments/magi_hg_round/launch_contract.py",
    "experiments/magi_hg_round/m0_ibl.py",
    "experiments/magi_hg_round/m0_ibl_ranges.py",
    "experiments/magi_hg_round/m0_ibl_sources.py",
    "experiments/magi_hg_round/m1_ibl_temporal.py",
    "experiments/magi_hg_round/m2_ibl_v3_replay.py",
    "experiments/magi_hg_round/m2_ibl_loao_v2.py",
    "experiments/magi_hg_round/m2_ibl_v3_screen.py",
    "experiments/magi_hg_round/m3_ibl_short_replication.py",
    "experiments/magi_hg_round/m3_ibl_short_assay.py",
    "experiments/magi_hg_round/m3_ibl_launch.py",
    "experiments/magi_hg_round/m3_ibl_abc_neural.py",
    "experiments/magi_hg_round/m6_plds.py",
    "experiments/magi_hg_round/m6_count_lds_v3.py",
    "experiments/magi_hg_round/m6_1a_machinery_v3.py",
    "experiments/magi_hg_round/p2_cosmoothing.py",
    "experiments/magi_hg_round/p2_obs_scaling.py",
]

PANEL_7 = [
    "CSH_ZAD_025",
    "DY_009",
    "DY_016",
    "KS043",
    "PL033",
    "PL050",
    "UCLA048",
]

PROBES = [12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8]
POOL = [i for i in range(40) if i not in PROBES]
ORIGINS = [480 + 4 * i for i in range(48)]
SIM_TRUTHS = ["S_PLDS", "S_IND", "S_GLM"]
SIM_SEEDS = [101, 202, 303]
EMCFG = {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def main() -> None:
    assert list(np.random.default_rng(4242).permutation(40)[:12]) == PROBES
    assert len(POOL) == 28 and len(ORIGINS) == 48 and ORIGINS[-1] == 668

    m3_proto = _load_json(M3_PROTOCOL)
    split = _load_json(M3_SPLIT)
    results = _load_json(M3_RESULTS)
    animals = list(split["subjects"])
    assert animals == [a["subject"] for a in results["animals"]]
    assert len(animals) == 6
    assert not (set(animals) & set(PANEL_7)), "cohort overlaps 7-panel"
    excluded = list(m3_proto["enrollment"]["excluded_previous_subjects"])
    assert not (set(animals) & set(excluded)), "cohort overlaps M3 excluded subjects"
    parsed = {}
    for a, mrow in zip(animals, results["animals"], strict=True):
        assert mrow["engineering_pass"] is True
        assert len(mrow["panel"]) == 2 and [len(x) for x in mrow["panel"]] == [20, 20]
        srow = next(r for r in split["screened"] if r["subject"] == a)
        assert srow["disposition"] == "eligible"
        sel = srow["selected"]
        assert sel["eligible"] is True
        win = list(sel["windows_s_half_open"][0])
        assert int(win[1]) - int(win[0]) == 180
        parsed[a] = {
            "subject": a,
            "eid": srow["eid"],
            "pid": srow["pid"],
            "lab": srow["lab"],
            "window_s_half_open": [int(win[0]), int(win[1])],
            "all_m3_windows_s_half_open": [
                [int(x[0]), int(x[1])] for x in sel["windows_s_half_open"]
            ],
            "projected_bytes": int(sel["projected_bytes"]),
            "n_planned_ranges": int(len(sel["planned_ranges"])),
            "n_allowed_requests": int(3 + len(sel["planned_ranges"])),
            "m3_row_group_count": int(len(sel["row_groups_per_window"])),
            "panel": [[int(u) for u in mrow["panel"][0]], [int(u) for u in mrow["panel"][1]]],
            "fit_support": mrow["fit_support"],
        }
        assert parsed[a]["n_planned_ranges"] in (3, 6)

    total_bytes = int(sum(v["projected_bytes"] for v in parsed.values()))
    total_gets = int(sum(v["n_allowed_requests"] for v in parsed.values()))
    assert total_bytes == 113434412, total_bytes
    assert total_gets == 42, total_gets
    assert int(results["transport"]["bytes"]) == total_bytes
    assert int(results["transport"]["GETs"]) == total_gets

    refs = {}
    for rel in [M0_PROTOCOL, M3_PROTOCOL, M3_SPLIT, M3_RESULTS, *FROZEN_CODE]:
        p = ROOT / rel
        assert p.is_file(), f"missing reference: {rel}"
        refs[rel] = _sha(p)
    design_sha = _sha(ROOT / DESIGN_DOC)

    proto = {
        "schema": "magi_hg.p1_joint_stochastic_realization.protocol.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": design_sha,
        "scope": (
            "Re-frozen minimal P1 joint stochastic realization on the same six IBL "
            "Brain-Wide Map mice disjoint from the archived 7-panel cohort. Same "
            "public release and same six animals as p1_external_mouse_replication; "
            "new protocol, joint PMF/conditional covariance/synchrony/free-generation "
            "endpoints and parameterized simulation calibration gates; no reuse of "
            "external T4 or M3 assay scores as evidence, no independent-cohort claim, "
            "no edits to frozen archives, no promotion or scoring."
        ),
        "m3_source_caveat_verbatim": m3_proto["scope"],
        "source_artifacts": {
            "m3_protocol": M3_PROTOCOL,
            "m3_split": M3_SPLIT,
            "m3_results": M3_RESULTS,
        },
        "animals_order": animals,
        "animals": parsed,
        "independence": {
            "seven_panel_animals": PANEL_7,
            "m3_excluded_previous_subjects": excluded,
            "overlap_with_7_panel": sorted(set(animals) & set(PANEL_7)),
            "overlap_with_m3_excluded": sorted(set(animals) & set(excluded)),
            "same_public_release": True,
            "same_as_p1_external_replication_cohort": True,
            "external_replication_animals": animals,
            "new_laboratory_or_external_cohort_claim": False,
            "independent_cohort_replication_claim": False,
            "external_t4_results_reused_as_evidence": False,
            "source_side_isolation_partition_claim": False,
            "m4_source_audit_note": (
                "m4_ibl_source_audit_v1_results.json certified_source_side_partitions=0 "
                "is a source-side partition audit; this protocol uses same-session "
                "fit/eval time split like archived P1/P2 and makes no source-side "
                "isolation claim."
            ),
        },
        "geometry": {
            "bin_ms": 250,
            "dt": 0.25,
            "fit_bins": 440,
            "eval_bins": 280,
            "total_bins": 720,
            "fit_span_s": [0, 110],
            "eval_span_s": [110, 180],
            "lags": 4,
            "horizon_bins": 8,
            "h1s_bins": 4,
            "h2s_bins": 8,
            "origins_r0": ORIGINS,
            "n_origins": 48,
            "origin_step_bins": 4,
            "n_grid": 200,
            "mc_draws": 256,
            "mc_seed_base": 90601,
            "mc_seed_stride": 7919,
            "heldout_seed": 4242,
            "heldout_n": 12,
            "probes": PROBES,
            "pool": POOL,
            "probe_pool_rule": "default_rng(4242).permutation(40)[:12]; panel order = Isocortex 20 then TH 20",
            "decoder_ridge": 1e-6,
            "joint_horizon_bins": 4,
            "joint_activation_quantile": 0.75,
            "joint_activation_block_bins": 4,
            "joint_n_fit_blocks": 110,
            "S_pred_draws": 4096,
            "S_energy_draws": 256,
            "joint_pmf_floor": 1e-6,
            "ind_pmf_floor": 1e-12,
            "freegen_paths": 128,
            "freegen_len_bins": 280,
            "energy_perm_seed_offset": 104729,
        },
        "model": {
            "kind": "poisson_plds",
            "latent_dim": 4,
            "em_config": dict(EMCFG),
            "fit_window_only": True,
            "eval_window_never_used_for_estimation": True,
            "probes_never_enter_plds_fit": True,
            "probe_decoders": "ridge on fit-window posterior mean latents; evaluation adapters only",
            "seed_prefix": "magi_hg.p1_joint_stochastic_realization.v1|",
            "seed_rule": (
                "sha256('magi_hg.p1_joint_stochastic_realization.v1|' + '|'.join(parts))"
                "[:12] mod 2**31; real full fit ('fit','full',animal); real joint "
                "('joint',animal); real free generation ('gen',animal); simulation "
                "fit default_rng(seed+13); simulation joint default_rng(31337); "
                "simulation free generation ('simgen',truth,seed)"
            ),
            "joint_rng_rule": (
                "real joint default_rng(joint_seed); simulation joint default_rng(31337); "
                "origins ascending; per origin: initial standard_normal((S_pred_draws,k)) "
                "then per bin process standard_normal and poisson(mu); eigen square-root "
                "of Ps[r0-1] with eigenvalue floor 1e-12; LQ=_safe_chol(Q)"
            ),
            "energy_perm_rule": "default_rng((joint_seed + 104729) mod 2**31); per origin per probe permutation(S_energy_draws)",
            "freegen_rng_rule": "default_rng(gen_seed); 128 sequential calls to m6_plds._simulate_counts",
            "nlb_perm_rule": "np.random.default_rng(991); per probe column permutation of fit-window counts",
        },
        "transport": {
            "sidecar_cache_dir": "~/Library/Caches/magi-hg/ibl-m3-short-replication-v1",
            "event_cache_dir": "~/Library/Caches/magi-hg/p1-joint-stochastic-realization-v1",
            "event_cache_must_be_empty_before_first_use": True,
            "sidecar_offline_GETs_required": 0,
            "event_range_whitelist": "exact https official-bucket URL/ranges from M3 split range_plan only",
            "per_animal_max_GETs": {
                a: int(v["n_allowed_requests"]) for a, v in parsed.items()
            },
            "per_animal_exact_bytes": {
                a: int(v["projected_bytes"]) for a, v in parsed.items()
            },
            "max_total_GETs": total_gets,
            "max_total_bytes": total_bytes,
            "m3_observed_transport_reference": results["transport"],
            "event_payload_local_cache_in_m3": False,
        },
        "endpoints": {
            "J1": {
                "name": "joint_pmf_dependency_gain",
                "metric": "joint_pmf_dependency_gain",
                "definition": (
                    "ind_pmf_nll - joint_pmf_nll; 48 eval origins, 12 probes, 66 pairs; "
                    "binary activation = count >= per-probe 0.75 quantile of 110 fit 1s blocks; "
                    "joint q_ab from 4096 path draws per origin; floor joint 1e-6 and "
                    "independent 1e-12; denominator 48*66"
                ),
                "positive_means": "joint binary PMF NLL lower than independent marginal product NLL",
                "branch_rule": "n_positive >= 5 of 6 and cohort mean > 0",
                "labels": {
                    "supported": "joint_pmf_dependency_supported",
                    "otherwise": "joint_pmf_dependency_not_supported",
                },
                "metrics": [
                    "joint_pmf_nll",
                    "ind_pmf_nll",
                    "joint_pmf_dependency_gain",
                    "joint_pmf_brier",
                ],
                "joint_activation_quantile": 0.75,
                "joint_pmf_floor": 1e-6,
                "ind_pmf_floor": 1e-12,
            },
            "J2": {
                "name": "conditional_pairwise_covariance_and_correlation",
                "primary_metric": "cond_cov_rel_frob",
                "definition": (
                    "cov_pred=mean_origin cov(cum_draws,ddof=0); "
                    "cov_emp_cond=cov(emp_vectors-mean_preds,ddof=0); "
                    "cond_cov_rel_frob=||cov_pred-cov_emp_cond||_F/||cov_emp_cond||_F; "
                    "corr analog via _corr_from_cov; trace ratio=trace(cov_pred)/trace(cov_emp_cond)"
                ),
                "metrics": [
                    "cond_cov_rel_frob",
                    "cond_corr_rel_frob",
                    "cond_trace_ratio",
                    "cond_offdiag_abs_mean_pred",
                    "cond_offdiag_abs_mean_emp",
                    "raw_cov_rel_frob",
                    "raw_corr_rel_frob",
                    "raw_trace_ratio",
                ],
                "cov_branch_rule": "n_le_0.80 >= 5 of 6 and cohort mean <= 0.70",
                "corr_branch_rule": "n_le_0.65 >= 5 of 6 and cohort mean <= 0.55",
                "overall_branch_rule": "both cov and corr calibration rules pass",
                "thresholds": {
                    "cond_cov_rel_frob_per_animal_max": 0.80,
                    "cond_cov_rel_frob_mean_max": 0.70,
                    "cond_corr_rel_frob_per_animal_max": 0.65,
                    "cond_corr_rel_frob_mean_max": 0.55,
                },
                "labels": {
                    "cov_calibrated": "cond_cov_calibrated",
                    "cov_otherwise": "cond_cov_not_calibrated",
                    "corr_calibrated": "cond_corr_calibrated",
                    "corr_otherwise": "cond_corr_not_calibrated",
                    "calibrated": "conditional_covariance_calibrated",
                    "otherwise": "conditional_covariance_not_calibrated",
                },
                "raw_background_only": True,
            },
            "J3": {
                "name": "joint_activation_and_synchronous_rates",
                "metrics": [
                    "sync_rate_pred",
                    "sync_rate_emp",
                    "sync_rate_rel_err",
                    "active_rate_pred",
                    "active_rate_emp",
                    "active_rate_rel_err",
                ],
                "definition": (
                    "sync_rate=mean_{origin,i<j} P(a_i=1,a_j=1); "
                    "active_rate=mean_{origin,i} P(a_i=1); "
                    "rel_err=|pred-emp|/max(emp,1e-12)"
                ),
                "sync_branch_rule": "n_le_0.35 >= 5 of 6 and cohort mean <= 0.30",
                "active_branch_rule": "n_le_0.15 >= 5 of 6 and cohort mean <= 0.12",
                "overall_branch_rule": "both sync and active calibration rules pass",
                "thresholds": {
                    "sync_rate_rel_err_per_animal_max": 0.35,
                    "sync_rate_rel_err_mean_max": 0.30,
                    "active_rate_rel_err_per_animal_max": 0.15,
                    "active_rate_rel_err_mean_max": 0.12,
                },
                "labels": {
                    "sync_calibrated": "sync_rate_calibrated",
                    "sync_otherwise": "sync_rate_not_calibrated",
                    "active_calibrated": "active_rate_calibrated",
                    "active_otherwise": "active_rate_not_calibrated",
                    "calibrated": "joint_activation_rates_calibrated",
                    "otherwise": "joint_activation_rates_not_calibrated",
                },
            },
            "J4": {
                "name": "free_generation_path_statistics",
                "definition": (
                    "128 stationary paths x 280 bins from full-pool PLDS and probe decoder; "
                    "compare mean, Fano, relative Fano, lag1 and cross-probe correlation "
                    "to eval-window empirical probe counts"
                ),
                "metrics": [
                    "freegen_mean_rel_mae",
                    "freegen_fano_mae",
                    "freegen_fano_rel_mae",
                    "freegen_lag1_mae",
                    "freegen_corr_rel_frob",
                ],
                "criteria": {
                    "freegen_mean_rel_mae": {"per_animal_max": 0.80, "mean_max": 0.65},
                    "freegen_fano_rel_mae": {"per_animal_max": 0.60, "mean_max": 0.45},
                    "freegen_lag1_mae": {"per_animal_max": 0.30, "mean_max": 0.25},
                    "freegen_corr_rel_frob": {"per_animal_max": 0.60, "mean_max": 0.50},
                },
                "overall_branch_rule": "all four criteria pass with >=5 of 6 per-animal and cohort mean",
                "labels": {
                    "calibrated": "free_generation_calibrated",
                    "otherwise": "free_generation_not_calibrated",
                },
            },
            "J0_background": {
                "name": "energy_score_and_unconditional_covariance_background",
                "descriptive_only": True,
                "metrics": [
                    "energy_score_1s",
                    "energy_score_ind_1s",
                    "energy_dependence_skill",
                    "raw_cov_rel_frob",
                    "raw_corr_rel_frob",
                    "raw_trace_ratio",
                ],
                "energy_perm_seed_offset": 104729,
            },
        },
        "simulation": {
            "truths": SIM_TRUTHS,
            "seeds": SIM_SEEDS,
            "n_units": 40,
            "total_bins": 720,
            "dt": 0.25,
            "S_pred_draws": 4096,
            "S_energy_draws": 256,
            "freegen_paths": 128,
            "freegen_len_bins": 280,
            "joint_activation_quantile": 0.75,
            "joint_horizon_bins": 4,
            "em_config": dict(EMCFG),
            "seed_rule": (
                "simulation fit default_rng(seed+13); simulation joint "
                "default_rng(31337); simulation free generation ('simgen',truth,seed)"
            ),
            "generators": {
                "S_PLDS": {
                    "A": "I*0.95 + standard_normal((4,4))*0.03, then scale to spectral radius 0.95",
                    "Q": "I*0.025",
                    "C": "standard_normal((40,4))*0.45",
                    "rates": "exp(uniform(log(0.5), log(30.0), 40))",
                    "b": "log(rates)",
                    "mu0": "zeros(4)",
                    "V0": "I*0.05",
                    "rng_draw_order": ["A", "C", "rates"],
                    "simulate": "m6_count_lds_v3.simulate_plds(params, 720, 0.25, seed+7), cast int64",
                    "simulate_seed_suffix": 7,
                },
                "S_IND": {
                    "rng_draw_order": ["rates", "x[0]", "eps", "poisson"],
                    "phi": 0.9,
                    "sigma": 0.3,
                    "sd": "sigma/sqrt(1-phi**2)",
                    "x0": "rng.normal(0, sd, 40)",
                    "eps": "rng.normal(0, sigma, (719, 40))",
                    "transition": "x[t+1] = phi*x[t] + eps[t]",
                    "lam": "0.25*exp(x + log(rates) - 0.5*sd**2)",
                    "sample": "rng.poisson(maximum(lam, 1e-12)).astype(int64)",
                },
                "S_GLM": {
                    "rng_draw_order": [
                        "for each unit: n_terms=integers(1,4); per term: lag=integers(0,4), mag=uniform(0.1,0.5), sign=(random()<0.7 ? -1 : +1)",
                        "rates",
                        "per time: poisson",
                    ],
                    "n_terms": "int(rng.integers(1,4))",
                    "lag": "int(rng.integers(0,4))",
                    "mag": "float(rng.uniform(0.1,0.5))",
                    "sign": "-1 if rng.random()<0.7 else +1",
                    "term_draw_order": ["lag", "mag", "sign"],
                    "positive_weight_cap": 0.6,
                    "a": "log(rates) - log(0.25)",
                    "eta": "a + einsum('nl,nl->n', log1p(Xh), W)",
                    "mu": "0.25*exp(clip(eta, -30, 30))",
                    "shift": "Xh[:,1:]=Xh[:,:-1]; Xh[:,0]=Y[t]",
                    "sample": "rng.poisson(mu), cast int64",
                },
            },
            "gates": {
                "SIM-COMPLETE": "9 sim cells present, schema/protocol/flags valid, all finite, spectral_radius_A <= 0.995+1e-9",
                "SIM-J1-GAIN": {
                    "S_PLDS_positive_min": 3,
                    "S_PLDS_mean_min": 0.0005,
                    "null_positive_max": 2,
                    "null_mean_margin": 0.0005,
                },
                "SIM-J2-COV": {
                    "S_PLDS_cond_cov_max": 0.50,
                    "S_PLDS_mean_margin_vs_null": 0.05,
                },
                "SIM-J3-RATES": {
                    "S_PLDS_sync_rel_err_max": 0.35,
                    "S_PLDS_active_rel_err_max": 0.15,
                },
                "SIM-J4-FREEGEN": {
                    "S_PLDS_mean_rel_mae_max": 0.60,
                    "S_PLDS_fano_rel_mae_max": 0.35,
                    "S_PLDS_lag1_mae_max": 0.18,
                    "S_PLDS_corr_rel_frob_max": 0.35,
                },
            },
        },
        "gates": {
            "G-PROTO": "protocol SHA constant equals recalculated; schema/constants/design SHA/refs/flags pass",
            "G-DATA": "M3 pins; cohort disjoint from 7-panel and M3 excluded; engineering_pass; sidecars SHA/offline; exact range whitelist and GET/byte budget; panel and fit events equal M3 results; bin conservation",
            "G-FIN": "all reported scalars and matrices finite; spectral_radius_A <= 0.995+1e-9 for full fit and sim fits",
            "G-CAUSAL": "causal filter state (ms and Ps) at origins [480,576,668] bitwise unchanged when post-origin counts zeroed (max_abs_diff=0.0)",
            "G-NLB": "permuting 12 probe fit counts leaves full-pool PLDS params (A,Q,C,b,mu0,V0) bitwise unchanged (max_abs_diff=0.0)",
            "G-SIM": "sim score exists, protocol SHA matches, and sim_gate_pass=true before real animal cells and aggregate",
            "causal_check_origins": [480, 576, 668],
        },
        "reference_artifacts": refs,
        "disclosures": [
            "The six animals are disjoint from the archived 7-panel and M3 excluded cohorts, but come from the same public IBL Brain-Wide Map release; no new laboratory or external-cohort claim.",
            "The six animals are the same animals as the archived P1 External Mouse Replication cohort; this protocol is a new protocol and endpoint set on the same cohort, not an independent-cohort replication and not an independent validation of the external replication result.",
            "M3 frozen scope explicitly says 'No new laboratory or external-cohort claim' (verbatim quoted in m3_source_caveat_verbatim); M3 assay endpoints/geometry (1000/250 ms regional rates, k=2) are not reused here.",
            "External replication T4 and all other external replication scores are background-only and are not reused as evidence for this protocol.",
            "Only the first 180 s M3 phase window per animal is used; all three M3 phase windows are listed for audit only; event payload is fetched via exact-range whitelist into a new empty cache because M3 local cache holds sidecars only.",
            "m4_ibl_source_audit_v1_results.json certified_source_side_partitions=0 concerns source-side fit/outcome partition audit; this protocol uses same-session fit/eval time split and makes no source-side partition claim.",
            "Probe cells (12 units) never enter PLDS fitting; probe decoders are evaluation-time ridge adapters fitted on fit-window posterior means; G-NLB locks this scope.",
            "Parameterized simulation calibration (S_PLDS/S_IND/S_GLM, seeds 101/202/303) gates real-data execution via G-SIM; simulation results are not real animal cohort evidence.",
            "n=6 animals; branch labels use the pre-frozen >=5/6 and positive-mean or per-animal-max/mean-max rules; sign-test p-values are descriptive only and no significance/independent-lab claim is made.",
            "scored=false and promotion=none; negative, mixed or boundary outcomes are archived equally; no edits to archived files or frozen code; no .npz outputs.",
        ],
        "non_goals": [
            "no new laboratory cohort claim",
            "no M3 external-cohort claim",
            "no independent-cohort replication claim relative to p1_external_mouse_replication",
            "no reuse of M3 or external replication scores as evidence",
            "no source-side partition claim",
            "no bin50 or other sampling rate",
            "no cross-animal fit",
            "no behavioral predictor, H0 or Blind-6 access",
            "no model selection or promotion",
            "no edits to frozen archives/files; no .npz outputs",
        ],
        "scored": False,
        "promotion": "none",
    }
    out = ROOT / OUT_PATH
    out.write_text(json.dumps(proto, indent=1, sort_keys=True) + "\n")
    print("wrote", OUT_PATH)
    print("sha256:", _sha(out))
    print("design_sha256:", design_sha)
    print("refs:", len(refs), "bytes:", total_bytes, "GETs:", total_gets)


if __name__ == "__main__":
    main()
