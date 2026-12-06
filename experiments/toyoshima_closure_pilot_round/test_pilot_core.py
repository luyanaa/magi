import unittest

import numpy as np
from scipy.linalg import cholesky

from pilot_core import (
    GaussianRidge,
    Schedule,
    _particle_episode,
    _persistence_episode,
    compose_joint_gaussian,
    eligible_origins,
    fit_gaussian_ridge,
    gaussian_logpdf_one,
)


class FrozenBoundaryTests(unittest.TestCase):
    def test_joint_targets_stay_strictly_inside_chronological_cutoff(self):
        origins = eligible_origins(target_start=10, target_stop=20, target_width=2, minimum_origin=1, cutoff=20)
        np.testing.assert_array_equal(origins, np.arange(9, 18))
        self.assertTrue(np.all(origins + 1 >= 10))
        self.assertTrue(np.all(origins + 2 < 20))
        self.assertNotIn(18, origins)

    def test_composed_two_frame_gaussian_matches_chain_factorization(self):
        first_mean = np.asarray([0.2, -0.4])
        second_base = np.asarray([0.5, 0.1])
        h = np.asarray([[0.3, -0.1], [0.2, 0.4]])
        v1 = np.asarray([[1.2, 0.2], [0.2, 0.8]])
        v2 = np.asarray([[0.6, 0.1], [0.1, 0.9]])
        y1 = np.asarray([0.9, -0.3])
        y2 = np.asarray([0.1, 0.2])
        joint_mean, joint_covariance = compose_joint_gaussian(first_mean, second_base, h, v1, v2)
        chain_log_density = gaussian_logpdf_one(y1, first_mean, cholesky(v1, lower=True))
        chain_log_density += gaussian_logpdf_one(y2, second_base + h @ y1, cholesky(v2, lower=True))
        joint_log_density = gaussian_logpdf_one(
            np.concatenate((y1, y2)), joint_mean, cholesky(joint_covariance, lower=True)
        )
        self.assertAlmostEqual(chain_log_density, joint_log_density, places=11)
        np.testing.assert_allclose(joint_covariance[:2, 2:], v1 @ h.T, rtol=0.0, atol=1e-14)

    def test_masked_truth_never_enters_particle_state_or_return_score(self):
        frames = 240
        stimulus = np.sign(np.sin(2.0 * np.pi * np.arange(frames) / 25.0))
        schedule = Schedule(
            fps=1.0,
            first_frame=0.0,
            half_period_frames=12.5,
            stimulus=stimulus,
            full_cycle_frames=25.0,
        )
        rng = np.random.default_rng(431)
        y = np.zeros((frames, 2), dtype=np.float64)
        for frame in range(1, frames):
            phase = 2.0 * np.pi * frame / 25.0
            y[frame] = 0.55 * y[frame - 1] + np.asarray([0.08 * np.sin(phase), 0.06 * np.cos(phase)])
            y[frame] += rng.normal(0.0, 0.2, size=2)
        fit_origins = np.arange(60, 120, dtype=np.int64)
        calibration_origins = np.arange(120, 170, dtype=np.int64)
        model = fit_gaussian_ridge(
            y,
            kind="history_arx",
            width=1,
            alpha=0.1,
            fit_origins=fit_origins,
            calibration_origins=calibration_origins,
            schedule=schedule,
            lags=np.asarray([0, 1], dtype=np.int64),
        )
        mask_start, mask_stop = 181, 186
        changed = y.copy()
        changed[mask_start:mask_stop] = 50.0
        kwargs = dict(
            schedule=schedule,
            model=model,
            origin_before_mask=mask_start - 1,
            mask_start=mask_start,
            mask_stop=mask_stop,
            block_stop=frames,
            seed=9917,
        )
        original_result = _particle_episode(y, **kwargs)
        changed_result = _particle_episode(changed, **kwargs)
        self.assertNotEqual(
            original_result["masked_prior_predictive_all_frame_scores"]["mean_prior_predictive_log_score"],
            changed_result["masked_prior_predictive_all_frame_scores"]["mean_prior_predictive_log_score"],
        )
        self.assertEqual(
            original_result["return_prior_predictive_score_before_assimilation"],
            changed_result["return_prior_predictive_score_before_assimilation"],
        )
        self.assertEqual(
            original_result["return_particle_update_after_score"],
            changed_result["return_particle_update_after_score"],
        )
        self.assertEqual(
            original_result["recovery_one_step_prior_scores_before_each_frame_assimilation"],
            changed_result["recovery_one_step_prior_scores_before_each_frame_assimilation"],
        )

    def test_first_native_recovery_score_conditions_on_return_observation(self):
        frames = 240
        schedule = Schedule(
            fps=2.0,
            first_frame=0.0,
            half_period_frames=60.0,
            stimulus=np.zeros(frames, dtype=np.float64),
            full_cycle_frames=120.0,
        )
        transition = np.asarray([[0.55, 0.1], [-0.2, 0.35]], dtype=np.float64)
        covariance = np.asarray([[0.4, 0.1], [0.1, 0.3]], dtype=np.float64)
        lower = cholesky(covariance, lower=True)
        feature_count = 2 + 1 + 2 * 4
        beta = np.zeros((feature_count + 1, 2), dtype=np.float64)
        beta[1:3] = transition
        model = GaussianRidge(
            kind="current_phase",
            width=1,
            alpha=0.0,
            x_mean=np.zeros(feature_count, dtype=np.float64),
            x_scale=np.ones(feature_count, dtype=np.float64),
            beta=beta,
            covariance=covariance,
            cholesky=lower,
            buffer_length=schedule.buffer_length,
            lags=np.asarray([0], dtype=np.int64),
            fit_rows=1,
            calibration_rows=1,
        )
        y = np.zeros((frames, 2), dtype=np.float64)
        y[150] = [0.9, -0.6]
        y[151:156] = [[2.0, -1.0], [-0.8, 1.4], [1.1, 0.3], [-1.3, -0.5], [0.4, 1.8]]
        mask_start, mask_stop = 151, 156
        y[mask_stop] = [-0.4, 0.8]
        y[mask_stop + 1] = [0.75, -0.35]
        result = _particle_episode(
            y,
            schedule,
            model,
            origin_before_mask=mask_start - 1,
            mask_start=mask_start,
            mask_stop=mask_stop,
            block_stop=frames,
            seed=9917,
        )
        native = next(
            row
            for row in result["recovery_one_step_prior_scores_before_each_frame_assimilation"]
            if row["offset_from_return_frames"] == 1
        )
        returned_mean = y[mask_stop] @ transition
        expected_log_score = gaussian_logpdf_one(y[mask_stop + 1], returned_mean, lower)
        stale_mean = y[mask_start - 1] @ transition
        stale_log_score = gaussian_logpdf_one(y[mask_stop + 1], stale_mean, lower)
        self.assertAlmostEqual(native["log_score"], expected_log_score, places=9)
        self.assertGreater(abs(expected_log_score - stale_log_score), 0.1)

        persistence = _persistence_episode(y, mask_start, mask_stop, frames, schedule.fps)
        persistence_native = next(
            row for row in persistence["recovery_point_scores"] if row["offset_from_return_frames"] == 1
        )
        error = y[mask_stop + 1] - y[mask_stop]
        np.testing.assert_allclose(persistence_native["mae"], np.mean(np.abs(error)), rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(persistence_native["degenerate_energy_score"], np.linalg.norm(error), rtol=0.0, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
