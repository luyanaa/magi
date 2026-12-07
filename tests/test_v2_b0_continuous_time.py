"""Unit tests for MAGI v2 Phase 0 (B0) physical-clock & continuous-time priors."""
from __future__ import annotations

import numpy as np

from decoder.chart import CausalPCAChart
from decoder.continuous_time_prior import (
    PhysicalClockMacroPrior,
    causal_resample_sequence,
    compute_semigroup_errors,
    extract_hurwitz_generator,
    van_loan_discretize,
)
from decoder.multi_animal import MultiAnimalChartAtlas


def test_van_loan_semigroup_and_quadrature() -> None:
    F = np.array([[-0.35, 0.25, -0.05], [-0.15, -0.45, 0.18], [0.06, -0.12, -0.28]], dtype=np.float64)
    Sigma = np.array([[0.20, 0.04, -0.02], [0.04, 0.15, 0.03], [-0.02, 0.03, 0.18]], dtype=np.float64)
    c = np.array([0.05, -0.03, 0.02], dtype=np.float64)

    # Compare Van Loan against fine Riemann quadrature
    dt = 0.914  # ZAPBench rate ~1.0938 Hz
    A_vl, b_vl, Q_vl = van_loan_discretize(F, Sigma, dt, c=c)
    import scipy.linalg

    n_grid = 2000
    ds = dt / float(n_grid)
    Q_num = np.zeros_like(Sigma)
    b_num = np.zeros_like(c)
    for k in range(n_grid):
        s = (k + 0.5) * ds
        Es = scipy.linalg.expm(F * s)
        Q_num += (Es @ Sigma @ Es.T) * ds
        b_num += (Es @ c) * ds
    assert np.max(np.abs(Q_vl - Q_num)) < 1e-6
    assert np.max(np.abs(b_vl - b_num)) < 1e-6

    # Semigroup composition across mixed intervals (1/1.0938 Hz, 5.0 s, 0.25 s)
    for dt1, dt2 in ((0.914, 1.25), (0.25, 0.75), (5.0 / 3.0, 5.0 / 1.0938)):
        errs = compute_semigroup_errors(lambda h: (van_loan_discretize(F, Sigma, h)[0], van_loan_discretize(F, Sigma, h)[2]), dt1, dt2)
        assert errs["transition_semigroup_err"] < 1e-12
        assert errs["cov_semigroup_err"] < 1e-12

    # Round-trip recovery A(dt), b(dt), Q(dt) -> F, c, Sigma
    F_rec, c_rec, S_rec, diag = extract_hurwitz_generator(A_vl, b_vl, Q_vl, dt)
    assert diag["n_eigs_projected"] == 0.0
    assert np.max(np.abs(F_rec - F)) < 1e-8
    assert np.max(np.abs(c_rec - c)) < 1e-8
    assert np.max(np.abs(S_rec - Sigma)) < 1e-8


def test_causal_resample_zero_future_leakage() -> None:
    rng = np.random.default_rng(7)
    T = 80
    seq = rng.standard_normal((T, 3))
    out1 = causal_resample_sequence(seq, rate_src=5.5, rate_dst=4.0)
    seq_mut = seq.copy()
    seq_mut[40:] += 100.0
    out2 = causal_resample_sequence(seq_mut, rate_src=5.5, rate_dst=4.0)
    # Any output time < 40 / 5.5 must be bit-exact invariant to future perturbations
    n_safe = int(np.floor((39.999 / 5.5) * 4.0))
    assert np.array_equal(out1[:n_safe], out2[:n_safe])


def test_extract_hurwitz_embeddability_safety() -> None:
    # Negative real eigenvalue + unstable eigenvalue (>1) should cleanly project to Hurwitz real F & PSD Q
    A_bad = np.array([[-0.35, 0.1, 0.0], [0.0, 1.12, 0.05], [0.0, -0.05, 0.85]], dtype=np.float64)
    b_bad = np.array([0.02, -0.01, 0.03], dtype=np.float64)
    Q_bad = np.eye(3) * 0.05
    F, c, Sig, diag = extract_hurwitz_generator(A_bad, b_bad, Q_bad, dt=2.0)
    assert np.isfinite(F).all() and np.isfinite(c).all() and np.isfinite(Sig).all()
    assert diag["n_eigs_projected"] >= 2.0
    assert diag["max_re_F"] < 0.0
    assert float(np.min(np.linalg.eigvalsh(Sig))) > 0.0


def test_all_five_physical_clock_modes_and_od_equivariance() -> None:
    rng = np.random.default_rng(42)
    donors = []
    for aid, rate in (("d1", 2.0), ("d2", 3.5), ("d3", 5.5)):
        H_j = max(4, int(round(5.0 * rate)))
        T_j = 18 * H_j
        x = np.cumsum(rng.standard_normal((T_j, 3)) * (0.15 / np.sqrt(rate)), axis=0)
        s = x * 0.7
        o = x - s
        donors.append({"animal_id": aid, "rate_hz": rate, "H_step": H_j, "z_x_fit": x, "z_s_fit": s, "z_o_fit": o})

    target_rate = 1.0938
    target_H = max(4, int(round(5.0 * target_rate)))  # 5 frames
    loc_x = rng.standard_normal((12 * target_H, 3)) * 0.2
    loc_s = loc_x * 0.7
    loc_o = loc_x - loc_s
    cal_x = rng.standard_normal((10 * target_H, 3)) * 0.2
    cal_s = cal_x * 0.7
    cal_o = cal_x - cal_s
    Q_rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))

    for mode in ("B0-A", "B0-B", "B0-C", "B0-D1", "B0-D2"):
        pr = PhysicalClockMacroPrior(clock_mode=mode).fit_from_aligned_trajectories(
            donors, step_frames=target_H, target_rate_hz=target_rate,
        )
        mac_i = pr.build_hierarchical_macro(
            loc_x, loc_s, loc_o, cal_x, cal_s, cal_o, np.eye(3), step_frames=target_H, mode="zero_shot", seed=11,
        )
        # Rotate target data right by Q_rot and set R_align = Q_rot.T -> equivariant parameters
        mac_q = pr.build_hierarchical_macro(
            loc_x @ Q_rot, loc_s @ Q_rot, loc_o @ Q_rot,
            cal_x @ Q_rot, cal_s @ Q_rot, cal_o @ Q_rot,
            Q_rot.T, step_frames=target_H, mode="zero_shot", seed=11,
        )
        assert np.allclose(mac_q.raw_params_[0], Q_rot.T @ mac_i.raw_params_[0] @ Q_rot, atol=1e-9)
        if mode in ("B0-D1", "B0-D2"):
            sg = compute_semigroup_errors(pr.discretize_raw_at, 0.914, 1.35)
            assert sg["transition_semigroup_err"] < 1e-11
            assert sg["cov_semigroup_err"] < 1e-11
        if mode != "B0-A":
            pr_re = pr.retarget_clock(step_frames=20, target_rate_hz=4.0)
            pr_fresh = PhysicalClockMacroPrior(clock_mode=mode).fit_from_aligned_trajectories(
                donors, step_frames=20, target_rate_hz=4.0,
            )
            assert np.allclose(pr_re.raw_params_[0], pr_fresh.raw_params_[0], atol=1e-11)
            assert np.allclose(pr_re.Sig_blend_, pr_fresh.Sig_blend_, atol=1e-11)
            assert np.allclose(pr_re.Sig_o_, pr_fresh.Sig_o_, atol=1e-11)
            assert np.allclose(pr_re.bridge_std_, pr_fresh.bridge_std_, atol=1e-11)
