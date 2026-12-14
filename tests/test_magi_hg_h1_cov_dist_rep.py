"""Offline unit tests for H1-Cov-Dist-Rep + H1-Cov-QC."""
from __future__ import annotations

import json

import numpy as np

from experiments.magi_hg_round import h0_l_r2c as extraction
from experiments.magi_hg_round import h1_cov_dist as dist
from experiments.magi_hg_round import h1_cov_dist_rep as rep
from experiments.magi_hg_round import h1_cov_r as cov_r
from experiments.magi_hg_round import h1_multivariate as h1


def test_parse_confounds_and_qc_metrics() -> None:
    header = "non_steady_state_outlier00\tframewise_displacement\tstd_dvars\tglobal_signal\tcsf\twhite_matter\n"
    rows = ["1\tn/a\tn/a\t10.0\t5.0\t6.0"]
    rng = np.random.default_rng(11)
    for idx in range(817):
        fd_v = 0.8 if 440 <= idx <= 445 else float(rng.uniform(0.05, 0.25))
        sdv_v = 1.8 if idx == 442 else float(rng.uniform(0.9, 1.2))
        rows.append(f"0\t{fd_v:.6f}\t{sdv_v:.6f}\t{rng.normal():.6f}\t{rng.normal():.6f}\t{rng.normal():.6f}")
    raw = (header + "\n".join(rows) + "\n").encode("utf-8")

    nss0, fd0, n0 = extraction.parse_confounds(raw)
    cf = rep.parse_confounds_qc(raw)
    assert cf["n"] == n0 == 818
    assert np.array_equal(cf["nss"], nss0)
    assert np.allclose(cf["fd"], fd0)
    assert "rmsd" not in cf["available_columns"]

    mat = 500.0 + rng.normal(scale=5.0, size=(817, 100))
    qc = rep.compute_qc_from_matrix_and_confounds(mat, cf, n_lead=1)
    assert qc["rmsd_mean"] is None
    assert qc["std_dvars_mean"] is not None
    assert len(qc["window_qc"]["win_fd_max_mm"]) == len(h1.ORIGINS) == 8
    # Renumbered frame 440..445 falls inside origin 449 window [422, 453)
    idx_449 = h1.ORIGINS.index(449)
    assert qc["window_qc"]["win_fd_max_mm"][idx_449] >= 0.79
    json.dumps(qc, allow_nan=False)


def test_fast_student_t_and_spectral_eig_parity() -> None:
    rng = np.random.default_rng(22)
    h_len, p_len = 4, 100
    d = np.clip(0.6 + 0.2 * rng.random(p_len), 0.1, 0.95)
    a_tmp = rng.normal(scale=0.15, size=(p_len, 120))
    q = (a_tmp @ a_tmp.T) / 120.0 + 0.05 * np.eye(p_len)
    mean = rng.normal(scale=0.3, size=(h_len, p_len))
    truth = mean + rng.normal(scale=0.5, size=(h_len, p_len))
    normals = rng.standard_normal((2, 16, h_len, p_len))
    chi = rng.chisquare(df=9.5, size=(2, 16)) / 9.5

    sc_ref, gap_ref = dist.path_scores_student_t(truth, mean, d, q, 9.5, 1.3, normals, chi)
    sc_fast, gap_fast = rep.path_scores_student_t_fast(truth, mean, d, q, 9.5, 1.3, normals, chi)
    for k in sc_ref:
        assert abs(sc_ref[k] - sc_fast[k]) <= 1e-12
    assert float(np.max(np.abs(gap_ref - gap_fast))) <= 1e-12

    vals, vecs = np.linalg.eigh(0.5 * (q + q.T))
    vals = np.maximum(vals, 1e-12)
    q1 = dist.spectral_cov(q, 2.25, 1.45)
    q2 = rep._spectral_from_eig(vals, vecs, 2.25, 1.45)
    assert float(np.max(np.abs(q1 - q2))) <= 1e-12


def test_synthetic_rep_loso_drop_msc08_and_qc_pipeline() -> None:
    rng = np.random.default_rng(33)
    subjects = ["sub-MSC03", "sub-MSC04", "sub-MSC08"]
    baselines = ["ses-func01", "ses-func02", "ses-func03", "ses-func04"]
    targets = ["ses-func05", "ses-func06"]
    bounds = {
        "alpha_q90": [0.5, 4.0],
        "nu_bounds": [3.0, 200.0],
        "scale_bounds": [0.25, 4.0],
        "gamma_bounds": [0.4, 1.6],
        "gamma_wide_bounds": [0.4, 3.0],
        "scale_wide_bounds": [0.25, 8.0],
        "hetero_a0_bounds": [-1.2, 1.2],
        "hetero_a1_bounds": [-1.5, 1.5],
        "hetero_recent_pairs": 6,
    }
    frozen = {
        "dir_spec_cov90": {"local": {"gamma": 1.22, "scale": 1.59}, "corr_own": {"gamma": 1.6, "scale": 1.29}},
        "student_t_cov90": {"local": {"nu": 14.0, "scale": 1.50}, "corr_own": {"nu": 16.8, "scale": 1.55}},
    }
    proto = {
        "subjects": subjects,
        "baseline_sessions": baselines,
        "target_sessions": targets,
        "design": {"parcels": 100, "origins_after_leading_nss": list(h1.ORIGINS), "context_tr": h1.WINDOW, "horizon_tr": h1.H, "min_renumbered_len": 773, "draw_pairs": 16, "seed": 20261221},
        "dist_arms": {"calibration_bounds": bounds, "frozen_from_msc01_02": frozen},
        "qc_design": {"qc3_donor_matching_features": ["fd_mean_mm", "std_dvars_mean", "tsnr_median", "global_corr_mean"]},
        "metrics": ["joint_nll", "energy", "variogram_space", "variogram_time", "coverage_90", "covariance_rmse"],
    }

    scan_db = {}
    for s_idx, s in enumerate(subjects):
        fd_base = 0.42 if s == "sub-MSC08" else (0.12 + 0.04 * s_idx)
        for ses in baselines + targets:
            mat = 800.0 + rng.normal(scale=6.0, size=(814, 100))
            fd = np.full(818, fd_base, dtype=float)
            if s == "sub-MSC08" and ses == "ses-func05":
                fd[425:435] = 0.75
            sdv = np.full(818, 1.05 + 0.1 * s_idx, dtype=float)
            cf = {
                "nss": np.array([i < 4 for i in range(818)], dtype=bool),
                "fd": fd,
                "n": 818,
                "columns": {
                    "framewise_displacement": fd,
                    "std_dvars": sdv,
                    "global_signal": rng.normal(size=818),
                    "csf": rng.normal(size=818),
                    "white_matter": rng.normal(size=818),
                    "rmsd": fd * 0.6,
                },
                "available_columns": list(rep.QC_CONFOUND_COLS),
            }
            qc = rep.compute_qc_from_matrix_and_confounds(mat, cf, n_lead=4)
            scan_db[(s, ses)] = ({"scorable": True, "matrix": mat, "digest": "x", "L": 814, "n_nss": 4, "qc": qc}, {"qc": qc})

    out = rep._evaluate_rep(proto, lambda k: scan_db[k])
    assert len(out["days"]) == 6
    for s in subjects:
        assert set(out["calibration"][s].keys()) == {"local", "corr_own"}
        assert 0.4 <= out["calibration"][s]["corr_own"]["dir_spec_wide_mle"]["gamma"] <= 3.0

    # Verify numerical parity vs cov_r.score_target_day for gauss_raw & gauss_cal_q90 on day 0
    s0 = subjects[0]
    p_map = {}
    for s in subjects:
        ctxs = np.stack([cov_r._extract_baseline_blocks(scan_db[(s, b)][0]["matrix"])[0] for b in baselines])
        p_map[s] = cov_r._pairs_from_ctx_blocks(ctxs)
    c_r_cal = {"alpha_var": {"local": 1.0, "own": 1.0, "corr_own": 1.0}, "alpha_q90": {"local": out["calibration"][s0]["local"]["gauss_cal_q90"]["alpha_q90"], "own": 1.0, "corr_own": out["calibration"][s0]["corr_own"]["gauss_cal_q90"]["alpha_q90"]}}
    r_row = cov_r.score_target_day(scan_db[(s0, targets[0])][0]["matrix"], s0, targets[0], 0, p_map[s0], {d: p_map[d] for d in subjects if d != s0}, c_r_cal, 20261221, 16)
    rep_row = out["days"][0]
    for new_arm, old_arm in (("local__gauss_raw", "local"), ("corr_own__gauss_raw", "corr_own"), ("corr_swap__gauss_raw", "corr_swap"), ("corr_swap__gauss_cal_q90", "corr_swap_cal_q90")):
        for m in proto["metrics"]:
            assert abs(rep_row["scores"][new_arm][m] - r_row["scores"][old_arm][m]) <= 1e-12

    # Verify QC-1 excluded the high-motion MSC08 ses-func05 window around origin 449
    qc1 = out["summary"]["qc_audit"]["qc1_low_motion_strata"]
    assert qc1["all_windows"]["n_windows"] == 48
    assert qc1["clean_fd_max_le_0p5"]["n_windows"] < 48

    # Verify QC-2 drop_sub-MSC08 excluded sub-MSC08 as both recipient and donor
    c_node = out["summary"]["contrasts"]["corr_own__gauss_raw__vs__corr_swap__gauss_raw"]["joint_nll"]
    assert "sub-MSC08" not in c_node["drop_sub-MSC08"]["subject_medians"]
    assert c_node["drop_sub-MSC08"]["n_subjects"] == 2
    assert c_node["drop_sub-MSC08"]["n_days"] == 4
    expected_eq_loso = c_node["loso"]["sub-MSC08"]
    assert abs(expected_eq_loso - c_node["drop_sub-MSC08"]["equal_subject"]) <= 1e-12
    json.dumps(out, allow_nan=False)