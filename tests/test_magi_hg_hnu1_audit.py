"""Offline tests for HNU1-R-Audit (G2 replay synthetic, G1/G3/G4 statistics synthetic)."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.magi_hg_round import hnu1_r_audit as runner
from experiments.magi_hg_round import hnu1_r_audit_model as am
from experiments.magi_hg_round import hnu1_r_score as hrs


def _protocol() -> dict:
    return hrs.read_protocol()


# ---------------------------------------------------------------------------
# G2 synthetic replay
# ---------------------------------------------------------------------------


def test_g2a_loo_excludes_self_and_marker_has_no_contribution() -> None:
    protocol = _protocol()
    out = am.run_g2a(am.DEFAULT_G2_CONFIG["g2a"], protocol)
    assert out["status"] == "pass", out["issues"]
    assert out["params_match_max_abs_diff"] <= 1e-12
    assert out["loo_self_exclusion_max_abs_err"] <= 1e-12
    assert out["leaky_variant_summary"]["sensitivity_ok"] is True
    assert out["leaky_variant_summary"]["record_max_abs_diff_vs_loo"] > 1e-6
    marker = out["marker_summary"]
    assert marker["marker_corr_is_identity"] is True
    assert marker["marker_self_excluded"] is True
    assert marker["r_own_h0_equals_other_session_max_abs_err"] <= 1e-12
    assert marker["r_own_h0_difference_if_marker_mixed_in"] > 1e-6
    assert marker["q_own_matches_explicit_other_session_max_abs_err"] <= 1e-12
    assert marker["marker_params_match_scorer_max_abs_diff"] <= 1e-12
    assert out["static_checks"]["ok"] is True

    # Direct numeric replay with scorer function on same synthetic sessions
    cfg = am.DEFAULT_G2_CONFIG["g2a"]
    rng = np.random.default_rng(cfg["seed"] + 77)
    a = rng.normal(size=(cfg["T"], cfg["parcels"]))
    b = rng.normal(size=(cfg["T"], cfg["parcels"]))
    design = protocol["design"]
    scorer = hrs._fit_h1_student_t_causal(
        [a, b],
        cfg["budget_tr"],
        cfg["eval_origins"],
        cfg["h_tr"],
        cfg["nu_grid"],
        cfg["scale_bounds"],
        float(design["ar_ridge"]),
        float(design["corr_shrinkage"]),
    )
    ref = am.replay_h1_calibration(
        [a, b],
        cfg["budget_tr"],
        cfg["eval_origins"],
        cfg["h_tr"],
        float(design["ar_ridge"]),
        float(design["corr_shrinkage"]),
        cfg["nu_grid"],
        cfg["scale_bounds"],
    )
    assert am._max_param_diff(scorer, ref["params"]) == 0.0


def test_g2b_k1_prefix_strictly_before_eval_origin() -> None:
    protocol = _protocol()
    out = am.run_g2b(am.DEFAULT_G2_CONFIG["g2b"], protocol)
    assert out["status"] == "pass", out["issues"]
    assert out["params_match_max_abs_diff"] == 0.0
    assert out["calibration_origins"] == [60, 90, 120]
    assert out["effective_sub_budget_tr"] == 60
    assert out["calibration_last_row_index"] == 123
    assert out["earliest_eval_origin"] == 150
    assert out["strictly_before_eval_origin"] is True
    assert out["future_perturbation_beyond_row_123"]["param_max_abs_delta"] == 0.0
    assert out["future_perturbation_beyond_row_123"]["record_max_abs_delta"] == 0.0
    assert out["truth_rows_120_124_perturbation_record_delta"] > 1e-6
    assert out["r_own_sub_equals_prefix"] is True
    assert out["r_own_sub_vs_full_session_max_abs_diff"] > 1e-9
    assert out["static_checks"]["ok"] is True


def test_g2c_local_window_boundaries_and_ctx_unused() -> None:
    protocol = _protocol()
    out = am.run_g2c(am.DEFAULT_G2_CONFIG["g2c"], protocol)
    assert out["status"] == "pass", out["issues"]
    assert out["arithmetic_ok"] is True
    assert out["boundary_tests_ok"] is True
    assert out["exception_tests"]["ok"] is True
    assert out["start_index"] == 10
    assert out["window_end_exclusive"] == 30
    assert out["truth_start"] == 30
    assert out["truth_end_exclusive"] == 34
    assert out["ctx_tr_ignored"] is True
    assert out["ctx_tr_probe_max_abs_diff"] == 0.0
    assert any(f["code"] == "history_context_tr_unused" for f in out["findings"])
    b = out["boundary_tests"]
    assert b["before_window"]["stats_diff"] == 0.0
    assert b["before_window"]["truth_diff"] == 0.0
    assert b["after_truth"]["stats_diff"] == 0.0
    assert b["after_truth"]["truth_diff"] == 0.0
    assert b["window_start"]["stats_diff"] > 0.0
    assert b["window_last"]["mean_diff"] > 0.0
    assert b["truth_first"]["stats_diff"] == 0.0 and b["truth_first"]["truth_diff"] > 0.0
    assert b["truth_last"]["stats_diff"] == 0.0 and b["truth_last"]["truth_diff"] > 0.0

    # Direct off-by-one boundaries on scorer function
    design = protocol["design"]
    rng = np.random.default_rng(123)
    s = rng.normal(size=(40, 4))
    ridge, shrink = float(design["ar_ridge"]), float(design["corr_shrinkage"])
    # exact start=0 valid (o_t == budget), and truth ending exactly at T valid
    hrs._fit_local_prefix_window(s, 10, 10, h_tr=3, ridge=ridge, shrink=shrink)
    hrs._fit_local_prefix_window(s, 37, 10, h_tr=3, ridge=ridge, shrink=shrink)
    with pytest.raises(ValueError):
        hrs._fit_local_prefix_window(s, 9, 10, h_tr=3, ridge=ridge, shrink=shrink)
    with pytest.raises(ValueError):
        hrs._fit_local_prefix_window(s, 38, 10, h_tr=3, ridge=ridge, shrink=shrink)


def test_g2d_crn_seed_structure_and_shared_normals() -> None:
    protocol = _protocol()
    out = am.run_g2d(am.DEFAULT_G2_CONFIG["g2d"], protocol)
    assert out["status"] == "pass", out["issues"]
    assert out["normals_seed_reproducible"] is True
    assert out["chi_seed_reproducible_equal_nu"] is True
    assert out["chi_differs_when_nu_differs"] is True
    assert out["same_normals_same_energy"] is True
    assert out["different_normals_changes_energy"] is True
    assert out["static_checks"]["single_crn_normals_precomputed"] is True
    assert out["static_checks"]["normals_lookup_shared_across_arms"] is True
    assert out["static_checks"]["chi_seed_structure"] is True
    assert out["static_checks"]["chi_seed_shared_local_own_swap"] is True
    assert out["static_checks"]["corr_swap_energy_strided"] is True
    base = int(protocol["design"]["seed"])
    assert out["normal_seed_structure"] == [base, 0, 1, 150]
    assert out["chi_seed_structure"] == [base + 500, 0, 4, 120, 150]
    codes = {f["code"] for f in out["findings"]}
    assert "chi_draws_not_coupled_when_nu_differs" in codes
    assert "corr_swap_energy_strided_every_5_donors" in codes


def test_g2_runner_selftest_structure_without_archive() -> None:
    protocol = _protocol()
    audit = {"gates": {"G2": am.DEFAULT_G2_CONFIG}}
    out = am.run_g2(audit, protocol)
    assert out["status"] == "pass"
    assert out["leakage_detected"] is False
    assert set(out["subgates"]) == {"G2a", "G2b", "G2c", "G2d"}


# ---------------------------------------------------------------------------
# G1 synthetic statistics
# ---------------------------------------------------------------------------


def test_g1a_detects_linear_trend_and_handles_constant() -> None:
    rng = np.random.default_rng(1)
    sessions = np.arange(10, dtype=np.float64)
    # 6 subjects with strong common linear drift
    vals = np.array([2.0 * i + 0.5 * sessions + rng.normal(scale=0.1, size=10) for i in range(6)])
    res = am.analyze_g1a_metric(vals, n_sessions=10, n_perm=1000, seed=11)
    assert res["supported"] is True
    assert abs(res["primary_rho"]) > 0.3
    assert res["primary_perm_p"] < 0.01
    assert res["per_subject_positive"] == 6 and res["per_subject_negative"] == 0

    noise = rng.normal(size=(6, 10))
    res_noise = am.analyze_g1a_metric(noise, n_sessions=10, n_perm=1000, seed=12)
    assert res_noise["supported"] is False

    const = np.full((6, 10), 100.0)
    res_const = am.analyze_g1a_metric(const, n_sessions=10, n_perm=200, seed=13)
    assert res_const["degenerate"] is True
    assert res_const["supported"] is False
    assert res_const["primary_rho"] == 0.0

    # Multi-metric wrapper with missing subject skipped
    metas = {
        "s1": {"sessions": {f"ses-{i}": {"fd_mean": float(i) + 0.2 * rng.normal()} for i in range(1, 11)}},
        "s2": {"sessions": {f"ses-{i}": {"fd_mean": float(i) + 0.2 * rng.normal()} for i in range(1, 11)}},
        "s3": {"sessions": {"ses-1": {"fd_mean": 1.0}}},
    }
    sessions_names = [f"ses-{i}" for i in range(1, 11)]
    wrapped = am.analyze_g1a(metas, ["s1", "s2", "s3"], sessions_names, ["fd_mean"], n_perm=200, seed=14)
    assert wrapped["n_complete_subjects"] == 2
    assert set(wrapped["metrics"]) == {"fd_mean"}
    assert wrapped["trend_supported"] is True


def test_g1b_adjacency_contrast_detects_smooth_session_drift() -> None:
    n = 10
    p = 5
    # Smoothly varying correlation matrices across session order: rho_t = 0.05*t
    smooth = {}
    for sub in ("a", "b", "c"):
        mats = []
        for t in range(n):
            rho = 0.05 * (t + 1)
            mat = np.full((p, p), rho)
            np.fill_diagonal(mat, 1.0)
            mats.append(mat)
        smooth[sub] = mats
    res = am.analyze_g1b_from_corr_matrices(smooth, n_perm=1000, seed=21, perm_p_max=0.05)
    assert res["supported"] is True
    assert res["statistic_mean_adj_minus_nonadj"] < 0.0
    assert res["perm_p_one_sided"] < 0.05

    rng = np.random.default_rng(22)
    random_mats = {}
    for sub in ("a", "b", "c"):
        mats = []
        for _ in range(n):
            a = rng.normal(size=(p, p))
            cov = a @ a.T + 0.5 * np.eye(p)
            sd = np.sqrt(np.diag(cov))
            mats.append(cov / np.outer(sd, sd))
        random_mats[sub] = mats
    res_rand = am.analyze_g1b_from_corr_matrices(random_mats, n_perm=200, seed=23, perm_p_max=0.05)
    assert res_rand["supported"] is False
    assert len(res_rand["per_subject_contrast"]) == 3


# ---------------------------------------------------------------------------
# G3 synthetic replay / analysis
# ---------------------------------------------------------------------------


def _synthetic_meta(sub: str, sessions: list[str], fd: float, tsnr: float) -> dict:
    return {
        "subject": sub,
        "complete": True,
        "sessions": {
            ses: {
                "fd_mean": fd,
                "tsnr_mriqc": tsnr,
                "causal_tsnr_median": tsnr - 5.0,
            }
            for ses in sessions
        },
    }


def test_g3_pair_influence_and_quality_matching_flags() -> None:
    subjects = ["s1", "s2", "s3", "s4", "s5"]
    sessions = [f"ses-{i}" for i in range(1, 11)]
    rng = np.random.default_rng(31)
    pair_nll = {}
    frob_dist = {}
    # Donor quality rank is perfectly monotonic with donor NLL advantage (s1 best -> s5 worst)
    for r in subjects:
        for d in subjects:
            if r == d:
                continue
            d_idx = subjects.index(d)
            base = 10.0 + 0.01 * rng.normal() - 0.5 * d_idx
            pair_nll[(r, d)] = float(base)
            frob_dist[(r, d)] = float(0.1 * base + 0.001 * rng.normal())
    metas = {
        "s1": _synthetic_meta("s1", sessions, fd=0.2, tsnr=60.0),
        "s2": _synthetic_meta("s2", sessions, fd=0.25, tsnr=55.0),
        "s3": _synthetic_meta("s3", sessions, fd=0.3, tsnr=50.0),
        "s4": _synthetic_meta("s4", sessions, fd=0.35, tsnr=45.0),
        "s5": _synthetic_meta("s5", sessions, fd=0.5, tsnr=20.0),
    }
    cfg = {
        **am.DEFAULT_G3_CONFIG,
        "n_perm": 200,
    }
    out = am.analyze_g3_from_pair_nll(subjects, pair_nll, frob_dist, metas, ["ses-5", "ses-6", "ses-7", "ses-8"], cfg)
    assert out["g3a"]["max_influence_donor"] in ("s1", "s5")
    assert out["g3a"]["max_influence_share"] > 0.20
    assert out["g3a"]["status"] == "flag"
    # QC rank is monotonic with donor advantage and influence magnitude
    assert out["g3b"]["status"] == "flag"
    # Distance is nearly proportional to NLL => positive correlation
    assert out["g3c"]["frobenius_distance_vs_joint_nll"]["rho"] > 0.4
    assert out["g3c"]["status"] == "flag"
    assert out["status"] == "flag"
    assert len(out["flagged_reasons"]) >= 3
    # JSON serializable without NaN
    json.dumps(out, allow_nan=False)


def test_g3_replay_single_cell_and_balanced_case() -> None:
    protocol = _protocol()
    participants = ["s1", "s2", "s3", "s4"]
    sessions = list(protocol["cohort"]["history_sessions_ordered"]) + list(protocol["cohort"]["target_sessions"])
    rng = np.random.default_rng(32)
    p = 6
    sub_cache = {}
    meta_by_sub = {}
    for i, sub in enumerate(participants):
        # Shared latent AR(1) structure plus subject-specific perturbation
        ts_map = {}
        for ses in sessions:
            x = rng.normal(size=(300, p))
            y = np.cumsum(x * 0.1, axis=0) + x
            ts_map[ses] = y
        sub_cache[sub] = {
            "ts": ts_map,
            "fd": {s: 0.1 + 0.01 * i for s in sessions},
            "tsnr": {s: 50.0 + i for s in sessions},
        }
        meta_by_sub[sub] = _synthetic_meta(sub, sessions, fd=0.1 + 0.01 * i, tsnr=50.0 + i)
    cfg = {**am.DEFAULT_G3_CONFIG, "n_perm": 50}
    replay = am.replay_g3_corr_swap_single_cell(sub_cache, meta_by_sub, participants, protocol, cfg)
    assert len(replay["pair_nll"]) == len(participants) * (len(participants) - 1)
    assert all(np.isfinite(list(replay["pair_nll"].values())))
    analysis = am.analyze_g3_from_pair_nll(
        participants,
        replay["pair_nll"],
        replay["frob_dist"],
        meta_by_sub,
        replay["use_hist"],
        cfg,
    )
    assert analysis["status"] in ("pass", "flag")
    assert analysis["n_subjects"] == 4
    json.dumps(analysis, allow_nan=False)


# ---------------------------------------------------------------------------
# G4 synthetic cache/statistics tests
# ---------------------------------------------------------------------------


def test_g4a_integrity_clean_and_corrupt(tmp_path: Path) -> None:
    sub = "sub-synthetic"
    sessions = ["ses-1", "ses-2"]
    rng = np.random.default_rng(41)
    ts = {ses: rng.normal(size=(20, 100)).astype(np.float32) for ses in sessions}
    raw_npz = tmp_path / f"{sub}.npz"
    np.savez_compressed(raw_npz, **ts)
    npz_sha = sha256(raw_npz.read_bytes()).hexdigest()
    shape = [4, 4, 4, 20]
    meta = {
        "subject": sub,
        "is_dev": False,
        "complete": True,
        "npz_sha256": npz_sha,
        "atlas_receipt": {"url": "https://example/atlas", "bytes": 123, "sha256": "a" * 64},
        "total_streamed_bytes": 1000,
        "sessions": {
            ses: {
                "shape": shape,
                "epi0_dice_before": 0.8,
                "epi0_dice_after": 0.9,
                "covered_parcels_ge5vox": 100,
                "fd_mean": 0.1,
                "tsnr_mriqc": 60.0,
                "dummy_trs": 2,
                "causal_tsnr_median": 55.0,
            }
            for ses in sessions
        },
    }
    (tmp_path / f"{sub}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    manifest = {
        "expected_sessions": sessions,
        "subjects": {
            sub: {
                "is_dev": False,
                "total_stream_bytes": 1000,
                "xfm_h5": {"size": 100},
                "t1_mask": {"size": 100},
                "sessions": {
                    ses: {"bold_size": 350, "mriqc_size": 50} for ses in sessions
                },
            }
        },
    }
    # 100 + 100 + 2*(350+50) = 1000 matches meta total_streamed_bytes
    res = am.audit_g4a(tmp_path, manifest, [sub], sessions)
    assert res["status"] == "pass", res["issues"]
    assert res["npz_sha256_verified_subjects"] == 1
    assert res["stream_bytes_verified_subjects"] == 1
    assert res["manifest_alignment_verified_subjects"] == 1
    assert res["atlas_receipt_verified_subjects"] == 1
    assert res["stream_file_sha_receipts_available"] is False
    assert any(l["code"] == "stream_file_sha256_receipts_not_persisted" for l in res["limitations"])

    # Corrupt npz checksum
    bad = tmp_path / f"{sub}_meta.json"
    meta_bad = dict(meta)
    meta_bad["npz_sha256"] = "0" * 64
    bad.write_text(json.dumps(meta_bad), encoding="utf-8")
    res_bad = am.audit_g4a(tmp_path, manifest, [sub], sessions)
    assert res_bad["status"] == "flag"
    assert any(i["code"] == "npz_sha256_mismatch" for i in res_bad["issues"])

    # Missing subject => undetermined
    res_missing = am.audit_g4a(tmp_path, manifest, [sub, "sub-other"], sessions)
    assert res_missing["status"] == "flag" or res_missing["status"] == "undetermined"
    assert "sub-other" in res_missing["missing_subjects"]


def test_g4b_distribution_and_flagging() -> None:
    sessions = ["ses-1", "ses-2"]
    cfg = am.DEFAULT_G4_CONFIG
    clean_meta = {
        "subject": "s1",
        "sessions": {
            ses: {
                "epi0_dice_before": 0.80,
                "epi0_dice_after": 0.90,
                "covered_parcels_ge5vox": 100,
                "dummy_trs": 2,
            }
            for ses in sessions
        },
    }
    res_clean = am.audit_g4b({"s1": clean_meta}, ["s1"], sessions, cfg)
    assert res_clean["status"] == "pass"
    assert res_clean["n_sessions_checked"] == 2
    assert res_clean["distributions"]["epi0_dice_after"]["median"] == pytest.approx(0.90)

    bad_meta = json.loads(json.dumps(clean_meta))
    bad_meta["sessions"]["ses-2"].update(
        {"epi0_dice_before": 0.85, "epi0_dice_after": 0.60, "covered_parcels_ge5vox": 80}
    )
    res_bad = am.audit_g4b({"s1": bad_meta}, ["s1"], sessions, cfg)
    assert res_bad["status"] == "flag"
    assert res_bad["n_flagged_sessions"] == 1
    reasons = set(res_bad["flagged_sessions"][0]["reasons"])
    assert "covered_parcels_below_threshold" in reasons
    assert "epi0_dice_after_below_threshold" in reasons
    assert "epi0_dice_after_lt_before" in reasons

    drop_sessions = ["ses-1", "ses-2", "ses-3"]
    drop_meta = {
        "subject": "s1",
        "sessions": {
            "ses-1": {"epi0_dice_before": 0.90, "epi0_dice_after": 0.96, "covered_parcels_ge5vox": 100, "dummy_trs": 2},
            "ses-2": {"epi0_dice_before": 0.90, "epi0_dice_after": 0.95, "covered_parcels_ge5vox": 100, "dummy_trs": 2},
            "ses-3": {"epi0_dice_before": 0.75, "epi0_dice_after": 0.80, "covered_parcels_ge5vox": 100, "dummy_trs": 2},
        },
    }
    # median dice_after = 0.95; ses-3 is 0.15 below median (> 0.10) but above absolute floor and >= before
    res_drop = am.audit_g4b({"s1": drop_meta}, ["s1"], drop_sessions, cfg)
    assert res_drop["status"] == "flag"
    assert any("drop_vs_subject_median" in r for s in res_drop["flagged_sessions"] for r in s["reasons"])


def test_g4c_dummy_slicing_and_tsnr_caliber_static_review() -> None:
    protocol = _protocol()
    sessions = list(protocol["cohort"]["history_sessions_ordered"]) + list(protocol["cohort"]["target_sessions"])
    metas = {
        "s1": {
            "subject": "s1",
            "sessions": {
                ses: {
                    "shape": [64, 64, 43, 300],
                    "dummy_trs": 2,
                }
                for ses in sessions
            },
        }
    }
    out = am.audit_g4c(protocol, metas, ["s1"], sessions, am.DEFAULT_G4_CONFIG)
    assert out["static_checks"]["scorer_slices_dummy_trs"] is True
    assert out["static_checks"]["extractor_reads_mriqc_dummy_trs"] is True
    assert out["static_checks"]["extractor_calls_causal_qc_without_dtr"] is True
    assert out["static_checks"]["causal_qc_post_t0_only"] is True
    assert out["static_checks"]["causal_qc_accepts_no_dummy_trs"] is True
    assert out["dummy_trs_slicing_behavior"]["exact_match"] is True
    assert out["dummy_trs_slicing_behavior"]["max_abs_diff"] == 0.0
    assert out["min_clean_trs_required"] == 279
    assert out["min_clean_series_length_observed"] == 298
    assert out["causal_tsnr_excludes_dummy_trs"] is False
    assert any(i["code"] == "causal_tsnr_caliber_includes_dummy_trs" for i in out["issues"])
    assert out["status"] == "flag"

    # With dummy_trs <= 1 there is no dummy-vs-t0 mismatch; clean structural state passes
    metas_one = {
        "s1": {
            "subject": "s1",
            "sessions": {
                ses: {
                    "shape": [64, 64, 43, 300],
                    "dummy_trs": 1,
                }
                for ses in sessions
            },
        }
    }
    out_one = am.audit_g4c(protocol, metas_one, ["s1"], sessions, am.DEFAULT_G4_CONFIG)
    assert out_one["status"] == "pass"
    assert out_one["issues"] == []


# ---------------------------------------------------------------------------
# Freeze / runner protocol guard
# ---------------------------------------------------------------------------


def test_freeze_protocol_builder_and_runner_freeze_guard(monkeypatch) -> None:
    from scripts import magi_hg_hnu1_audit_freeze as freeze_mod

    p1 = freeze_mod.build_protocol()
    p2 = freeze_mod.build_protocol()
    assert freeze_mod.render_protocol(p1) == freeze_mod.render_protocol(p2)
    assert p1["schema"] == "magi_hg.hnu1_r_audit.protocol.v1"
    assert p1["scored"] is False and p1["promotion"] == "none"
    assert p1["parents"]["hnu1_r_protocol"]["sha256"] == am.HNU1_PROTOCOL_SHA256
    assert p1["pinned_hnu1_r_protocol_sha256"] == am.HNU1_PROTOCOL_SHA256
    assert p1["permutation"]["n_perm"] == 1000
    assert p1["gates"]["G1"]["n_perm"] == 1000
    assert p1["gates"]["G3"]["family"] == "H1_student_t_cv"
    assert p1["gates"]["G3"]["k_hist"] == 4
    assert p1["gates"]["G3"]["budget_s"] == 120
    assert p1["gates"]["G1"]["g1c"]["status"] == "FINAL"
    assert p1["gates"]["G1"]["g1c"]["literature_anchor"]["status"] == "FINAL"
    assert "ses-1..ses-10" in p1["gates"]["G1"]["g1c"]["literature_anchor"]["excerpt_from_spec"]
    assert p1["gates"]["G1"]["g1c"]["literature_anchor"]["participates_in_gate"] is False
    assert p1["gates"]["G4"]["min_covered_parcels_ge5vox"] == 95

    # Runner rejects unfrozen placeholder protocol
    monkeypatch.setattr(runner, "PROTOCOL_SHA256", "__PENDING_FREEZE__")
    with pytest.raises(RuntimeError):
        runner._require_frozen()
    monkeypatch.setattr(runner, "PROTOCOL_SHA256", "0" * 64)
    assert runner._require_frozen() == "0" * 64

    # Frozen audit protocol should exist and match runner constant after freeze
    proto_path = runner.ROOT / runner.PROTOCOL_PATH
    if proto_path.exists():
        runner_proto = json.loads(proto_path.read_text(encoding="utf-8"))
        assert runner_proto["schema"] == p1["schema"]
        assert runner.PROTOCOL_SHA256 != "__PENDING_FREEZE__"
