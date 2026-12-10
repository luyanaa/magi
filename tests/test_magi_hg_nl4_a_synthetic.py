"""Numerical checks on the common NL4-A prediction and probe interface."""
import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist

from experiments.magi_hg_round.launch_contract import pinned_json
from experiments.magi_hg_round.nl4_0_synthetic_equivalence import _variogram_moment
from experiments.magi_hg_round.nl4_a_models import Model, filtered_next
from experiments.magi_hg_round.nl4_a_scoring import (ChartPath, ProbeMap, SharedEnergy, cross_variogram,
                                                    projected_nll)
from experiments.magi_hg_round.nl4_a_synthetic import PROTOCOL, run


def _fixture():
    rng = np.random.default_rng(31)
    frames, d, p = 5, 2, 6
    b = rng.normal(size=(frames*d, frames*d)) / 4
    path = ChartPath(rng.normal(size=(frames, d)), b @ b.T + 0.13*np.eye(frames*d))
    probes = ProbeMap.from_parameters(rng.normal(size=(d, p)), np.zeros(p), np.zeros(p),
                                      np.ones(p), np.linspace(0.3, 0.8, p))
    return path, probes, rng.normal(size=(frames, p))


def _dense(path, probes):
    transform = np.kron(np.eye(len(path.mean)), probes.slope.T)
    cov = transform @ path.cov @ transform.T + np.diag(np.tile(probes.sd**2, len(path.mean)))
    return (path.mean @ probes.slope).ravel(), cov


def test_joint_probe_qr_matches_dense_for_each_prefix():
    path, probes, target = _fixture()
    got, _ = projected_nll(path, probes, target, [1, 3, 5])
    mean, cov = _dense(path, probes)
    for frames in (1, 3, 5):
        k = frames * target.shape[1]
        r = target.ravel()[:k] - mean[:k]
        c = cov[:k, :k]
        expected = (k*np.log(2*np.pi) + np.linalg.slogdet(c)[1] + r @ np.linalg.solve(c, r)) / (2*k)
        assert got[str(frames)] == pytest.approx(expected, abs=1e-12)


def test_shared_energy_chart_gram_matches_full_probe_ensemble():
    path, probes, target = _fixture()
    draws, seed = 13, 73
    got = SharedEnergy.prepare(target, probes, draws, np.random.default_rng(seed)).score(path, probes)
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((draws, path.mean.size)) @ np.linalg.cholesky(path.cov).T).reshape(
        draws, *path.mean.shape) + path.mean
    y = (x @ probes.slope + rng.standard_normal((draws, *target.shape))*probes.sd).reshape(draws, -1)
    expected = (cdist(y, target.reshape(1, -1)).mean() - 0.5*pdist(y).mean()) / np.sqrt(target.size)
    assert got == pytest.approx(expected, abs=1e-12)


def test_shared_innovation_filter_matches_joint_gaussian_conditioning():
    def scalar(x):
        return np.array([[x]])

    model = Model(scalar(0.6), np.array([0.1]), scalar(1), scalar(0.3), scalar(0.2))
    mu, cov = filtered_next(model, np.array([[0.8]]))
    p = 0.3**2 / (1-0.6**2)
    cross = 0.6*p + 0.3*0.2
    assert mu[0, 0] == pytest.approx(0.25 + cross/(p+0.2**2) * (0.8-0.25))
    assert cov[0, 0, 0] == pytest.approx(p - cross**2/(p+0.2**2))


def test_cross_variogram_matches_dense_probe_pairwise_moments():
    path, probes, target = _fixture()
    mean, cov = _dense(path, probes)
    flat = target.ravel()
    h, p = target.shape
    scores = []
    for lag in (1, 3):
        for shift in (1, -1):
            pairs = [(t*p+i, (t+lag)*p + (i+shift) % p) for t in range(h-lag) for i in range(p)]
            i, j = np.asarray(pairs).T
            scores.append(np.mean((_variogram_moment(mean, cov, pairs) - np.abs(flat[i]-flat[j]))**2))
    assert cross_variogram(path, probes, target, [1, 3]) == pytest.approx(np.mean(scores), abs=1e-12)


def test_scaled_synthetic_acceptance_keeps_causal_laws_for_all_arms():
    cfg = pinned_json(PROTOCOL)
    cfg.update(probes=24, fit_frames=448, score_frames=160, warmup_frames=32,
               worlds=['coupled_memory'], replicates_per_world=1)
    cfg['training']['em']['max_iterations'] = 2
    cfg['evaluation'].update(horizon=12, nll_prefixes=[1, 4, 12], windows=3, paired_draws=8)
    trial = run(cfg)['trials'][0]
    assert max(trial['prefix_max_error'].values()) <= cfg['evaluation']['causality_tolerance']
    assert trial['fit']['augmented']['state_dimension'] == 12
    assert trial['fit']['arma']['ma_radius'] < 1
    arms = trial['anchor_margins']['ar2']
    assert arms['iid']['joint_nll_gain_per_projection_dim_frame']['12'] < 0.0
