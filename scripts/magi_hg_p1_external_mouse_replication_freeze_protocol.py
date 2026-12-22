"""Freeze protocol for MAGI-HG P1 External Mouse Replication.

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
DESIGN_DOC = "docs/MAGI_HG_P1_EXTERNAL_MOUSE_REPLICATION_DESIGN.zh-CN.md"
OUT_PATH = "results/magi_hg/p1_external_mouse_replication_protocol.json"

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
        "schema": "magi_hg.p1_external_mouse_replication.protocol.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": design_sha,
        "scope": (
            "Re-frozen minimal P1 external-animal replication on six independent IBL "
            "Brain-Wide Map mice disjoint from the archived 7-panel cohort. Same public "
            "release, not a new laboratory/external cohort claim; new 250 ms k=4 "
            "evaluation geometry and endpoints, no reuse of M3 assay scores, no edits "
            "to frozen archives, no promotion or scoring."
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
            "new_laboratory_or_external_cohort_claim": False,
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
        },
        "model": {
            "kind": "poisson_plds",
            "latent_dim": 4,
            "em_config": {
                "max_iterations": 150,
                "rel_tol": 1e-5,
                "spectral_cap": 0.995,
            },
            "fit_window_only": True,
            "eval_window_never_used_for_estimation": True,
            "probes_never_enter_plds_fit": True,
            "probe_decoders": "ridge on fit-window posterior mean latents; evaluation adapters only",
            "seed_rule": (
                "sha256('magi_hg.p1_external_mouse_replication.v1|' + '|'.join(parts))"
                "[:12] mod 2**31; full fit ('fit','full',animal); subset "
                "('fit',animal,strategy,rep,k); random order ('rand',animal,rep); "
                "joint ('joint',animal); free generation ('gen',animal)"
            ),
        },
        "transport": {
            "sidecar_cache_dir": "~/Library/Caches/magi-hg/ibl-m3-short-replication-v1",
            "event_cache_dir": "~/Library/Caches/magi-hg/p1-external-mouse-replication-v1",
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
            "T1": {
                "name": "cross_unit_shared_latent_gain",
                "metric": "delta_cross_1s",
                "definition": (
                    "mean over 12 probes of (risk_C2_probe - risk_PLDS_full_probe); "
                    "risk = mean over 48 origins and first 4 bins of predictive NLL (nats/bin)"
                ),
                "positive_means": "PLDS full-pool model lower NLL than probe's own direct GLM C2",
                "branch_rule": "n_positive >= 5 of 6 and cohort mean > 0",
                "labels": {
                    "supported": "cross_unit_supported",
                    "otherwise": "cross_unit_not_supported",
                },
            },
            "T2": {
                "name": "dynamic_vs_matched_history_baseline",
                "metric": "delta_dyn_ewma_1s",
                "definition": "mean over 12 probes of (risk_C1_probe - risk_PLDS_full_probe) at 1s",
                "positive_means": "PLDS better than matched EWMA C1",
                "branch_rule": "n_positive >= 5 of 6 and cohort mean > 0",
                "labels": {
                    "supported": "dynamic_vs_ewma_supported",
                    "otherwise": "dynamic_vs_ewma_not_supported",
                },
                "sensitivity_metric": "delta_dyn_cbest_1s",
                "sensitivity_only": True,
            },
            "T3": {
                "name": "small_budget_saturation_and_task_selection",
                "k_grid": [8, 16, 28],
                "random_reps": 2,
                "metric": "delta_task_vs_random_1s",
                "definition": (
                    "mean over k in {8,16} and 12 probes of (mean over 2 random reps of "
                    "risk_random(rep,k,probe) - risk_task(k,probe))"
                ),
                "positive_means": "task-Riccati selection lower NLL than random nested subsets",
                "branch_rule": "n_positive >= 5 of 6 and cohort mean > 0",
                "labels": {
                    "supported": "task_selection_supported",
                    "otherwise": "task_selection_not_supported",
                },
                "saturation": {
                    "definition": (
                        "task_risk(k)=mean over 12 probes 1s risk; "
                        "rel_gain_8_16=(risk8-risk16)/risk8; "
                        "rel_gain_16_28=(risk16-risk28)/risk16"
                    ),
                    "abs_rel_gain_16_28_max": 0.01,
                    "frac_of_prev_rel_gain_max": 0.5,
                    "labels": {
                        "saturated": "saturated_at_16",
                        "no_gain": "no_gain_16_to_full",
                        "otherwise": "not_saturated_at_16",
                    },
                },
            },
            "T4": {
                "name": "joint_predictive_covariance_and_free_generation",
                "descriptive_only": True,
                "joint_horizon_bins": 4,
                "S_pred_draws": 2048,
                "S_energy_draws": 256,
                "freegen_paths": 128,
                "freegen_len_bins": 280,
                "metrics": [
                    "cov_rel_frob",
                    "corr_rel_frob",
                    "trace_ratio",
                    "energy_score_1s",
                    "energy_score_ind_1s",
                    "energy_dependence_skill",
                    "freegen_mean_rel_mae",
                    "freegen_fano_mae",
                    "freegen_lag1_mae",
                    "freegen_corr_rel_frob",
                ],
                "success_gate": None,
            },
        },
        "gates": {
            "G-PROTO": "protocol SHA constant equals recalculated; schema/constants/design SHA/refs/flags pass",
            "G-DATA": "M3 pins; cohort disjoint from 7-panel and M3 excluded; engineering_pass; sidecars SHA/offline; exact range whitelist and GET/byte budget; panel and fit events equal M3 results; bin conservation",
            "G-FIN": "all reported scalars finite; spectral_radius_A <= 0.995+1e-9 for full and subset fits",
            "G-CAUSAL": "causal filter state (ms and Ps) at origins [480,576,668] bitwise unchanged when post-origin counts zeroed (max_abs_diff=0.0)",
            "G-NLB": "permuting 12 probe fit counts leaves full-pool PLDS params (A,Q,C,b,mu0,V0) bitwise unchanged (max_abs_diff=0.0)",
            "causal_check_origins": [480, 576, 668],
        },
        "reference_artifacts": refs,
        "disclosures": [
            "Six animals are disjoint from the archived 7-panel and M3 excluded cohorts, but come from the same public IBL Brain-Wide Map release; no new laboratory or external-cohort claim.",
            "M3 frozen scope explicitly says 'No new laboratory or external-cohort claim' (verbatim quoted in m3_source_caveat_verbatim); M3 assay endpoints/geometry (1000/250 ms regional rates, k=2) are not reused here.",
            "Only the first 180 s M3 phase window per animal is used; all three M3 phase windows are listed for audit only; event payload is fetched via exact-range whitelist into a new cache because M3 local cache holds sidecars only.",
            "m4_ibl_source_audit_v1_results.json certified_source_side_partitions=0 concerns source-side fit/outcome partition audit; this protocol uses same-session fit/eval time split and makes no source-side partition claim.",
            "Probe cells (12 units) never enter PLDS fitting; probe decoders are evaluation-time ridge adapters fitted on fit-window posterior means; G-NLB locks this scope.",
            "n=6 animals; branch labels use the pre-frozen >=5/6 and positive-mean rule; sign-test p-values are descriptive only and no significance/independent-lab claim is made.",
            "scored=false and promotion=none; negative, mixed or boundary outcomes are archived equally; no edits to archived files or frozen code; no .npz outputs.",
        ],
        "non_goals": [
            "no new laboratory cohort claim",
            "no M3 external-cohort claim",
            "no reuse of M3 assay scores as evidence",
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
