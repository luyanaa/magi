from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

REPO_ROOT = Path(__file__).resolve().parents[1]
ROUND_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_c22_calibration as c22


def _all_masks(n: int) -> dict[str, np.ndarray]:
    all_true = np.ones(n, dtype=bool)
    return {
        "all": all_true,
        "onset_kept": all_true,
        "onset_seen": all_true,
        "onset_unseen": np.zeros(n, dtype=bool),
        "onset_mixed_or_unknown": np.zeros(n, dtype=bool),
        "quiet": all_true,
        "stim_active": np.zeros(n, dtype=bool),
        "early": all_true,
        "late": all_true,
    }


def _identity_residuals() -> np.ndarray:
    root_d = np.sqrt(9.0)
    eye = np.eye(9, dtype=np.float64)
    return np.vstack((root_d * eye, -root_d * eye))


def _one_window_record(
    *,
    errors: np.ndarray,
    fit: np.ndarray,
    cal: np.ndarray,
    stream: np.ndarray,
    origins: np.ndarray,
    cids: np.ndarray,
    cal_cids: np.ndarray,
    stream_origins: np.ndarray,
    cal_cycles: tuple[int, int] = (0, 2),
    masks: dict[str, np.ndarray] | None = None,
    window: str = "W_24",
    arm: str = "NoDriver",
) -> dict:
    return c22.audit_probabilistic_record(
        origins=origins,
        cids=cids,
        H_step=1,
        cycle_frames=1,
        cal_cycles=cal_cycles,
        cal_cids=cal_cids,
        stream_origins=stream_origins,
        masks=masks if masks is not None else _all_masks(origins.size),
        windows={window: {arm: (fit, cal, stream, errors)}},
        record_id="fixture",
    )["summary"]["windows"][window]["mean_arms"][arm]


def test_correlated_covariance_has_distinct_marginal_and_joint_coverage() -> None:
    rho = 0.35
    covariance = (1.0 - rho) * np.eye(9) + rho * np.ones((9, 9))
    chol = np.linalg.cholesky(covariance)
    fit = np.vstack((np.sqrt(9.0) * chol.T, -np.sqrt(9.0) * chol.T))
    assert np.allclose(fit.T @ fit / fit.shape[0], covariance)
    signs = np.array([1.0, -1.0] * 4 + [1.0])
    test_error = (1.5 * signs).reshape(1, 9)
    mahalanobis2 = float(test_error[0] @ np.linalg.solve(covariance, test_error[0]))
    assert mahalanobis2 > float(chi2.ppf(0.90, 9))

    empty_masks = _all_masks(1)
    empty_masks["onset_kept"] = np.zeros(1, dtype=bool)
    empty_masks["quiet"] = np.zeros(1, dtype=bool)
    result = _one_window_record(
        errors=test_error,
        fit=fit,
        cal=np.empty((0, 9)),
        stream=np.empty((0, 9)),
        origins=np.array([100]),
        cids=np.array([0]),
        cal_cids=np.empty(0, dtype=np.int64),
        stream_origins=np.empty(0, dtype=np.int64),
        masks=empty_masks,
    )
    coverage = result["layers"]["all"]["modes"]["Static"]["block_origin_weighted"]
    assert coverage["marginal_cov90"] == 1.0
    assert coverage["joint_cov90_chi2_9d"] == 0.0
    assert coverage["marginal_cov90_by_axis"] == [1.0] * 9

    empty_layer = result["layers"]["quiet"]
    assert empty_layer["n_origins"] == 0
    assert empty_layer["n_blocks"] == 0
    assert empty_layer["modes"]["Static"]["block_origin_weighted"]["marginal_cov90"] is None
    kept_archive = result["layers"]["onset_kept"]["archive_origin_weighted"]
    assert kept_archive["OnlineScale"]["joint_cov90_chi2_9d"] is None


def test_online_scale_prefix_ignores_unmatured_suffix_and_window_masks_stay_scoped() -> None:
    fit = _identity_residuals()
    cal_cids = np.repeat(np.array([0, 1]), 9)
    cal = fit.copy()
    stream_origins = np.array([0, 2, 4, 6, 8])
    stream = np.zeros((5, 9), dtype=np.float64)
    stream[2] = 2.0
    changed_stream = stream.copy()
    changed_stream[4] = 1000.0
    origins = np.array([10, 12])
    cids = np.array([0, 1])
    masks = {
        "all": np.array([True, False]),
        "W_24:early": np.array([True, False]),
        "W_46:late": np.array([False, True]),
    }

    def run(stream_values: np.ndarray) -> dict:
        return c22.audit_probabilistic_record(
            origins=origins,
            cids=cids,
            H_step=1,
            cycle_frames=1,
            cal_cycles=(0, 2),
            cal_cids=cal_cids,
            stream_origins=stream_origins,
            masks=masks,
            windows={
                "W_24": {"IsoKnown": (fit, cal, stream_values, np.zeros((2, 9)))},
                "W_46": {"IsoKnown": (fit, cal, stream_values, np.zeros((2, 9)))}
            },
            record_id="future-suffix",
        )["summary"]["windows"]

    base = run(stream)
    perturbed = run(changed_stream)
    prefix_scale = base["W_24"]["mean_arms"]["IsoKnown"]["layers"]["all"]["modes"]["OnlineScale"]["block_origin_weighted"]["scale_mean"]
    changed_prefix_scale = perturbed["W_24"]["mean_arms"]["IsoKnown"]["layers"]["all"]["modes"]["OnlineScale"]["block_origin_weighted"]["scale_mean"]
    assert prefix_scale > 1.0
    assert prefix_scale == changed_prefix_scale
    assert "W_24:early" in base["W_24"]["mean_arms"]["IsoKnown"]["layers"]
    assert "W_46:late" not in base["W_24"]["mean_arms"]["IsoKnown"]["layers"]
    assert "W_46:late" in base["W_46"]["mean_arms"]["IsoKnown"]["layers"]


def test_constant_risk_has_undefined_rank_correlation_and_quintile_ratio() -> None:
    metrics = c22._risk_metrics(
        np.ones(10, dtype=np.float64),
        np.arange(10, dtype=np.float64),
        cal_p90_err2=5.0,
    )
    assert metrics["spearman_risk_vs_error2"] is None
    assert metrics["top_quintile_over_bottom_quintile_error2_ratio"] is None
    assert metrics["auroc_error2_exceeds_cal_p90"] == 0.5

    fit = _identity_residuals()
    record = _one_window_record(
        errors=np.array([0.1, 0.2, 1.5, 2.0])[:, None] * np.ones((1, 9)),
        fit=fit,
        cal=fit.copy(),
        stream=np.zeros((4, 9)),
        origins=np.array([6, 8, 10, 12]),
        cids=np.arange(4, dtype=np.int64),
        cal_cids=np.repeat(np.array([0, 1]), 9),
        stream_origins=np.array([0, 2, 4, 6]),
        arm="IsoKnown",
    )
    static_risk = record["risk"]["all"]["static_scale_s1"]
    assert record["risk"]["all"]["n"] == 4
    assert static_risk["spearman_risk_vs_error2"] is None
    assert static_risk["top_quintile_over_bottom_quintile_error2_ratio"] is None
    assert static_risk["auroc_error2_exceeds_cal_p90"] == 0.5


def test_nonfinite_residuals_raise_instead_of_changing_common_support() -> None:
    fit = _identity_residuals()
    cal = fit.copy()
    stream = np.zeros((2, 9), dtype=np.float64)
    errors = np.zeros((1, 9), dtype=np.float64)
    arrays = (fit, cal, stream, errors)
    for bad_index in range(4):
        changed = [values.copy() for values in arrays]
        changed[bad_index][0, 0] = np.nan
        with pytest.raises(ValueError, match="contains non-finite residuals"):
            c22.audit_probabilistic_record(
                origins=np.array([6]),
                cids=np.array([0]),
                H_step=1,
                cycle_frames=1,
                cal_cycles=(0, 2),
                cal_cids=np.repeat(np.array([0, 1]), 9),
                stream_origins=np.array([0, 2]),
                masks=_all_masks(1),
                windows={"W_24": {"IsoKnown": tuple(changed)}},
                record_id="nonfinite",
            )


def test_static_scores_align_with_c20_for_same_calibration_and_seed() -> None:
    rng = np.random.default_rng(2201)
    fit = rng.normal(0.0, 0.8, size=(60, 9))
    cal = rng.normal(0.0, 0.8, size=(18, 9))
    cal_cids = np.repeat(np.arange(3, dtype=np.int64), 6)
    stream_origins = np.arange(200, 260, dtype=np.int64)
    stream = rng.normal(0.0, 0.8, size=(60, 9))
    origins = np.arange(260, 284, dtype=np.int64)
    cids = np.repeat(np.arange(3, dtype=np.int64), 8)
    errors = rng.normal(0.1, 0.9, size=(24, 9))
    sigma0, _, chol = c22.c20.fit_base_cov_and_temp(
        e_fit=fit,
        e_cal=cal,
        cal_cids=cal_cids,
        cal_cycles=(0, 3),
    )
    actual = _one_window_record(
        errors=errors,
        fit=fit,
        cal=cal,
        stream=stream,
        origins=origins,
        cids=cids,
        cal_cids=cal_cids,
        stream_origins=stream_origins,
        cal_cycles=(0, 3),
    )
    expected = c22.c20.score_probabilistic_w46(
        pred_9d=np.zeros_like(errors),
        tgt_9d=errors,
        chol_sigma0=chol,
        scale_u=np.ones(errors.shape[0]),
        cids=cids,
        cycle_range=(0, 3),
        seed_key="C21B:randi_top26:fixture:W_24",
    )["cycle_equal"]
    actual_static = actual["layers"]["all"]["modes"]["Static"]["block_equal"]
    comparisons = {
        "mse_9d": "mse",
        "nll_9d": "nll_9d",
        "es_9d": "es_9d",
        "es_mcse": "es_mcse",
        "marginal_cov50": "cov50",
        "marginal_cov80": "cov80",
        "marginal_cov90": "cov90",
        "width90": "width90",
    }
    assert actual["calibration"]["sigma0_9x9"] == sigma0.tolist()
    for actual_key, expected_key in comparisons.items():
        assert np.isclose(actual_static[actual_key], expected[expected_key], rtol=1e-12, atol=1e-12)
