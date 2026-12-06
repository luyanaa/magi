"""Targeted verification for A2 matched local-covariance candidates.

These tests use only synthetic 9D errors/covariances. They do not load any
Toyoshima, Dev41, Virgin-93, or other raw cohort data.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ROUND_DIR = REPO_ROOT / "experiments" / "decoder_realization_round"
for _p in (REPO_ROOT, ROUND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import a2_local_covariance as a2  # noqa: E402
from decoder.population_covariance import (  # noqa: E402
    CHI2_9_90,
    PopulationCovariancePrior,
    _sym_spd,
)

REQUIRED_KEYS = {
    "joint_9d_cov90",
    "nll_9d",
    "log_radius_per_dim",
    "mean_mahal_sq",
    "causal_scale",
    "threshold",
}
CANDIDATES = (
    "Local_Shrink_Diag",
    "Local_Shrink_Iso",
    "PopCov_Shrink",
    "PopCov_Shrink_HierConformal",
    "PopCov_NoCrossTime_Check",
)


def _spd(rng: np.random.Generator, off_scale: float = 0.5, ridge: float = 0.3) -> np.ndarray:
    B = rng.standard_normal((9, 9)) * float(off_scale)
    return _sym_spd(B @ B.T + np.eye(9) * float(ridge), min_eig=1e-4)


def _random_orth(seed: int) -> np.ndarray:
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
    return Q


def _make_pop(seed: int = 101) -> PopulationCovariancePrior:
    rng = np.random.default_rng(seed)
    records = []
    for k in range(5):
        A = rng.standard_normal((9, 9)) * 0.28
        animal_cov = _sym_spd(A @ A.T + np.eye(9) * 0.4, min_eig=1e-4)
        L = np.linalg.cholesky(animal_cov)
        errors = rng.standard_normal((12, 9)) @ L.T
        emp_covs = np.stack([_spd(rng) for _ in range(12)], axis=0)
        records.append(
            {
                "animal_id": f"A{k}",
                "errors_canon": errors,
                "emp_covs_canon": emp_covs,
            }
        )
    return PopulationCovariancePrior(
        dim=3, n_horizons=3, min_eig=1e-4, conformal_tau=4.0
    ).fit_from_aligned_errors(records)


def _target_data(
    seed: int = 202, n_cal: int = 6, n_test: int = 4
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cov_cal = np.stack([_spd(rng, off_scale=0.65, ridge=0.30) for _ in range(n_cal)], axis=0)
    cov_test = np.stack([_spd(rng, off_scale=0.65, ridge=0.30) for _ in range(n_test)], axis=0)
    err_cal = np.einsum(
        "nij,nj->ni", np.linalg.cholesky(cov_cal), rng.standard_normal((n_cal, 9))
    ) * 1.15
    err_test = np.einsum(
        "nij,nj->ni", np.linalg.cholesky(cov_test), rng.standard_normal((n_test, 9))
    ) * 0.85
    return err_cal, cov_cal, err_test, cov_test


def _call(
    pop: PopulationCovariancePrior,
    R: np.ndarray,
    gamma: float,
    err_cal: np.ndarray,
    cov_cal: np.ndarray,
    err_test: np.ndarray,
    cov_test: np.ndarray,
) -> dict[str, dict[str, float]]:
    return a2.score_matched_covariances(
        pop, R, gamma, err_cal, cov_cal, err_test, cov_test
    )


def test_contract_keys_and_calibration_audit():
    pop = _make_pop()
    R = _random_orth(7)
    gamma = 0.42
    err_cal, cov_cal, err_test, cov_test = _target_data()
    out = _call(pop, R, gamma, err_cal, cov_cal, err_test, cov_test)

    assert tuple(out) == CANDIDATES
    for name in CANDIDATES:
        scores = out[name]
        assert set(scores) == REQUIRED_KEYS
        assert all(isinstance(value, float) for value in scores.values())
        assert all(np.isfinite(value) for value in scores.values())
        assert 0.0 <= scores["joint_9d_cov90"] <= 1.0
        assert 0.8 * CHI2_9_90 - 1e-12 <= scores["threshold"] <= 60.0 + 1e-12
        assert 1.0 <= scores["causal_scale"] <= 2.5 + 1e-12

    # The display arm changes only the D9.2 hierarchical q90.
    pop_scores = out["PopCov_Shrink"]
    hier_scores = out["PopCov_Shrink_HierConformal"]
    assert hier_scores["causal_scale"] == pop_scores["causal_scale"]
    assert hier_scores["nll_9d"] == pop_scores["nll_9d"]
    assert hier_scores["mean_mahal_sq"] == pop_scores["mean_mahal_sq"]

    # Reconstruct each candidate's calibration quantities from its own rule.
    cov_cal_pop = np.stack(
        [pop.shrink_covariance(cov_cal[i], R, gamma=gamma) for i in range(cov_cal.shape[0])],
        axis=0,
    )
    scale_pop = pop.causal_scale_from_cal(err_cal, cov_cal_pop)
    q_pop, n_pop = a2._local_conformal_q90(err_cal, cov_cal_pop * scale_pop)
    assert q_pop is not None and n_pop == cov_cal.shape[0]
    assert abs(pop_scores["causal_scale"] - scale_pop) < 1e-12
    assert abs(pop_scores["threshold"] - q_pop) < 1e-12
    thr_hier = pop.hierarchical_conformal_threshold(q_pop, n_pop, gamma=gamma)
    assert abs(hier_scores["threshold"] - thr_hier) < 1e-12

    cov_cal_diag = np.stack(
        [
            a2._local_shrink_covariance(cov_cal[i], gamma, "diag", pop.min_eig)
            for i in range(cov_cal.shape[0])
        ],
        axis=0,
    )
    scale_diag = pop.causal_scale_from_cal(err_cal, cov_cal_diag)
    q_diag, _ = a2._local_conformal_q90(err_cal, cov_cal_diag * scale_diag)
    assert abs(out["Local_Shrink_Diag"]["causal_scale"] - scale_diag) < 1e-12
    assert abs(out["Local_Shrink_Diag"]["threshold"] - q_diag) < 1e-12

    cov_cal_iso = np.stack(
        [
            a2._local_shrink_covariance(cov_cal[i], gamma, "iso", pop.min_eig)
            for i in range(cov_cal.shape[0])
        ],
        axis=0,
    )
    scale_iso = pop.causal_scale_from_cal(err_cal, cov_cal_iso)
    q_iso, _ = a2._local_conformal_q90(err_cal, cov_cal_iso * scale_iso)
    assert abs(out["Local_Shrink_Iso"]["causal_scale"] - scale_iso) < 1e-12
    assert abs(out["Local_Shrink_Iso"]["threshold"] - q_iso) < 1e-12

    pop_native = pop.transport_covariance(R)
    pop_native_no_cross = a2._zero_cross_time_blocks(pop_native)
    cov_cal_no_cross = np.stack(
        [
            a2._mix_population_covariance(
                cov_cal[i], pop_native_no_cross, gamma, pop.min_eig
            )
            for i in range(cov_cal.shape[0])
        ],
        axis=0,
    )
    q_no_cross, _ = a2._local_conformal_q90(err_cal, cov_cal_no_cross * scale_pop)
    no_cross_scores = out["PopCov_NoCrossTime_Check"]
    assert no_cross_scores["causal_scale"] == pop_scores["causal_scale"]
    assert abs(no_cross_scores["threshold"] - q_no_cross) < 1e-12


def test_gamma_zero_matches_all_primary_candidates_to_local_covariance():
    pop = _make_pop(seed=102)
    R = _random_orth(8)
    err_cal, cov_cal, err_test, cov_test = _target_data(seed=203)
    out = _call(pop, R, 0.0, err_cal, cov_cal, err_test, cov_test)

    reference = out["PopCov_Shrink"]
    for name in (
        "Local_Shrink_Diag",
        "Local_Shrink_Iso",
        "PopCov_NoCrossTime_Check",
    ):
        for key in REQUIRED_KEYS:
            assert abs(out[name][key] - reference[key]) < 1e-10


def test_local_diag_iso_preserve_marginals_and_scale():
    rng = np.random.default_rng(303)
    C = _spd(rng)
    gamma = 0.37

    diag = a2._local_shrink_covariance(C, gamma, "diag", 1e-4)
    iso = a2._local_shrink_covariance(C, gamma, "iso", 1e-4)

    assert np.allclose(
        a2._local_shrink_covariance(C, 0.0, "diag", 1e-4),
        C,
        rtol=0.0,
        atol=1e-12,
    )
    assert np.allclose(
        a2._local_shrink_covariance(C, 0.0, "iso", 1e-4),
        C,
        rtol=0.0,
        atol=1e-12,
    )
    assert np.allclose(
        a2._local_shrink_covariance(C, 1.0, "diag", 1e-4),
        np.diag(np.diag(C)),
        rtol=0.0,
        atol=1e-12,
    )
    assert np.allclose(
        a2._local_shrink_covariance(C, 1.0, "iso", 1e-4),
        np.eye(9) * (np.trace(C) / 9.0),
        rtol=0.0,
        atol=1e-12,
    )

    # Diag preserves every marginal variance; iso preserves total scale.
    assert np.allclose(np.diag(diag), np.diag(C), rtol=0.0, atol=1e-12)
    assert abs(np.trace(iso) - np.trace(C)) < 1e-12
    assert np.min(np.linalg.eigvalsh(diag)) > 0.0
    assert np.min(np.linalg.eigvalsh(iso)) > 0.0


def test_no_cross_time_check_preserves_marginals_and_population_scale():
    pop = _make_pop(seed=104)
    R = _random_orth(11)
    P = pop.transport_covariance(R)
    P_no_cross = a2._zero_cross_time_blocks(P)

    for h in range(3):
        block = slice(3 * h, 3 * h + 3)
        assert np.array_equal(P_no_cross[block, block], P[block, block])
    for h_row in range(3):
        for h_col in range(3):
            if h_row == h_col:
                continue
            rows = slice(3 * h_row, 3 * h_row + 3)
            cols = slice(3 * h_col, 3 * h_col + 3)
            assert np.all(P_no_cross[rows, cols] == 0.0)

    assert abs(np.trace(P_no_cross) - np.trace(P)) < 1e-12
    assert np.array_equal(P_no_cross, P_no_cross.T)
    assert np.min(np.linalg.eigvalsh(P_no_cross)) > 0.0

    rng = np.random.default_rng(404)
    C_local = _spd(rng)
    gamma = 0.37
    full = a2._mix_population_covariance(C_local, P, gamma, 1e-4)
    no_cross = a2._mix_population_covariance(C_local, P_no_cross, gamma, 1e-4)

    for h in range(3):
        block = slice(3 * h, 3 * h + 3)
        assert np.allclose(
            full[block, block], no_cross[block, block], rtol=0.0, atol=1e-12
        )
    assert abs(np.trace(full) - np.trace(no_cross)) < 1e-12

    # Only the population cross-time contribution differs; the local
    # cross-time contribution is identical in both mixtures.
    for h_row in range(3):
        for h_col in range(3):
            if h_row == h_col:
                continue
            rows = slice(3 * h_row, 3 * h_row + 3)
            cols = slice(3 * h_col, 3 * h_col + 3)
            assert np.allclose(
                full[rows, cols] - no_cross[rows, cols],
                gamma * P[rows, cols],
                rtol=0.0,
                atol=1e-12,
            )


def test_calibration_is_independent_of_test_suffix_and_inputs_are_untouched():
    pop = _make_pop(seed=105)
    R = _random_orth(13)
    gamma = 0.37
    err_cal, cov_cal, err_test, cov_test = _target_data(seed=205)
    refs = tuple(
        array.copy() for array in (err_cal, cov_cal, err_test, cov_test)
    )
    out = _call(pop, R, gamma, err_cal, cov_cal, err_test, cov_test)

    for array, ref in zip((err_cal, cov_cal, err_test, cov_test), refs):
        assert np.array_equal(array, ref)
    out_again = _call(pop, R, gamma, err_cal, cov_cal, err_test, cov_test)
    for name in CANDIDATES:
        for key in REQUIRED_KEYS:
            assert abs(out_again[name][key] - out[name][key]) < 1e-12

    err_test_alt = err_test.copy()
    cov_test_alt = cov_test.copy()
    err_test_alt[-1] = err_test_alt[-1] * 50.0 + 3.0
    cov_test_alt[-1] = cov_test_alt[-1] * 4.0
    out_alt = _call(pop, R, gamma, err_cal, cov_cal, err_test_alt, cov_test_alt)

    for name in CANDIDATES:
        assert out_alt[name]["causal_scale"] == out[name]["causal_scale"]
        assert out_alt[name]["threshold"] == out[name]["threshold"]


def test_scores_are_independent_of_calibration_and_test_row_order():
    pop = _make_pop(seed=106)
    R = _random_orth(17)
    gamma = 0.37
    err_cal, cov_cal, err_test, cov_test = _target_data(seed=206)
    out = _call(pop, R, gamma, err_cal, cov_cal, err_test, cov_test)

    rng = np.random.default_rng(506)
    perm_cal = rng.permutation(err_cal.shape[0])
    perm_test = rng.permutation(err_test.shape[0])
    out_perm = _call(
        pop,
        R,
        gamma,
        err_cal[perm_cal],
        cov_cal[perm_cal],
        err_test[perm_test],
        cov_test[perm_test],
    )

    for name in CANDIDATES:
        for key in REQUIRED_KEYS:
            assert abs(out_perm[name][key] - out[name][key]) < 1e-12


def test_popcov_scores_use_supplied_test_errors_verbatim():
    pop = _make_pop(seed=107)
    R = _random_orth(19)
    gamma = 0.37
    err_cal, cov_cal, err_test, cov_test = _target_data(seed=207)
    out = _call(pop, R, gamma, err_cal, cov_cal, err_test, cov_test)

    scale = out["PopCov_Shrink"]["causal_scale"]
    threshold = out["PopCov_Shrink"]["threshold"]
    cov_test_pop = np.stack(
        [pop.shrink_covariance(cov_test[i], R, gamma=gamma) for i in range(cov_test.shape[0])],
        axis=0,
    )
    direct = pop.score_9d_predictions(err_test, cov_test_pop * scale, threshold)
    for key, value in direct.items():
        assert abs(out["PopCov_Shrink"][key] - value) < 1e-12

