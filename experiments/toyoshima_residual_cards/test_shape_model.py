"""Permanent regressions for the frozen H_shape mixture.

Expected values for the M-step, RMS and clip benches are the reviewer's
hand-computed literals; nothing here is regenerated from this module's helpers.
"""

from __future__ import annotations

import json
import math
import unittest

import numpy as np

from experiments.toyoshima_residual_cards.shape import model as sm

X_Z = np.array([[0.0], [2.0], [4.0]])
E_Z = np.array([[1.0, 2.0], [3.0, 0.0], [5.0, 4.0]])
W = np.array([1.0 / 6.0, 1.0 / 3.0, 0.5])
GAMMA = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
ETA = 0.25
PI = np.array([1.0 / 3.0, 2.0 / 3.0])
MU = np.array([[1.0], [3.5]])
COV_XX = np.array([[[1.0]], [[0.8125]]])
COV_EE = np.array([[[4.0, 0.75], [0.75, 1.75]],
                   [[16.0, 11.25], [11.25, 9.25]]])
RMS = np.array([math.sqrt(47.0 / 3.0), math.sqrt(26.0 / 3.0)])
POP_SD = np.array([math.sqrt(20.0) / 3.0, math.sqrt(29.0) / 3.0])
WEIGHTED_MEAN = np.array([11.0 / 3.0, 7.0 / 3.0])


class MStepBenchTest(unittest.TestCase):
    def test_forced_zero_second_moment_matches_hand_values(self):
        pi, mu, cov_xx, cov_ee = sm._m_step(
            PI, MU, COV_XX, COV_EE, GAMMA, X_Z, E_Z, W, ETA)
        np.testing.assert_allclose(pi, PI, atol=1e-15)
        np.testing.assert_allclose(mu, MU, atol=1e-14)
        np.testing.assert_allclose(cov_xx, COV_XX, atol=1e-14)
        np.testing.assert_allclose(cov_ee, COV_EE, atol=1e-13)

    def test_mass_is_the_unclipped_responsibility_mass(self):
        # Two rows with weights 0.01 / 0.99 and hard responsibilities: raw mass is
        # [0.01, 0.99], pi clips to [0.05, 0.95], yet every denominator keeps the
        # raw mass, so mu is [0.0, 4.0] rather than a clipped reweighting.
        gamma = np.array([[1.0, 0.0], [0.0, 1.0]])
        w = np.array([0.01, 0.99])
        x = np.array([[0.0], [4.0]])
        e = np.array([[1.0, 2.0], [3.0, 4.0]])
        pi, mu, _, _ = sm._m_step(
            np.array([0.5, 0.5]), np.zeros((2, 1)), np.eye(1)[None].repeat(2, 0),
            np.eye(2)[None].repeat(2, 0), gamma, x, e, w, 150.0)
        np.testing.assert_allclose(pi, [0.05, 0.95], atol=1e-12)
        np.testing.assert_allclose(mu, [[0.0], [4.0]], atol=1e-12)

    def test_mean_centered_covariance_would_be_wrong(self):
        mean = np.sum(E_Z * W[:, None], axis=0)
        np.testing.assert_allclose(mean, WEIGHTED_MEAN, atol=1e-14)
        self.assertGreater(float(np.max(np.abs(mean))), 1.0)


class RmsBenchTest(unittest.TestCase):
    def test_shared_rms_is_about_zero_not_the_centered_sd(self):
        rms = sm.zero_centered_rms(E_Z, W)
        np.testing.assert_allclose(rms, RMS, atol=1e-14)
        centered_sd = np.sqrt(np.sum(W[:, None] * (E_Z - WEIGHTED_MEAN[None, :]) ** 2, axis=0))
        np.testing.assert_allclose(centered_sd, POP_SD, atol=1e-14)
        self.assertFalse(np.allclose(rms, centered_sd))
