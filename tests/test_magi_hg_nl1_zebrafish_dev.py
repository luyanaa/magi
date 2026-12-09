"""Synthetic NL1 execution checks; empirical trace paths are not opened.

Scale reductions vs the sealed protocol are test-only: shorter phases, latent dim 3,
rank 1, fewer EM iterations, 18 probes.  Generation frames stay above the maximum
ACF lag (18) because the PG2 metric definitions require it.  Mechanism-world
parameters are synthetic tuning knobs explicitly allowed by the protocol preflight;
the implementation under test is byte-identical to the sealed run.
"""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import nl1_zebrafish_dev as runner
from experiments.magi_hg_round import nl1_comparison as cmp
from experiments.magi_hg_round import nl1_generation as gen
from experiments.magi_hg_round import nl1_models as M
from experiments.magi_hg_round import nl1_zebrafish_io as io
from experiments.magi_hg_round.nl1_chart import decode_rollout, fit_chart
from experiments.magi_hg_round.nl0_residual_diagnostics import DiagnosticError

from experiments.magi_hg_round.nl0_zebrafish_io import _panel_digest


def em_cfg(max_iterations=20):
    return dict(covariance_eigenvalue_floor=1e-6, regime_covariance_shrinkage_to_linear=0.08,
                regression_ridge=0.001, initial_transition_pseudocount=1.0,
                max_iterations=max_iterations, relative_loglik_tolerance=1e-7,
                mean_offset_ridge=0.001, recurrent_transition_l2=0.01)


@pytest.fixture
def trial():
    p = contract.pinned_json(runner.PROTOCOL)
    p['data']['cache_root_relative_to_home'] = 'synthetic-nl1-cache'
    p['information'].update(fit_frames=[0, 260], embargo_frames=[[260, 268], [308, 316]],
                            calibration_frames=[268, 308], score_frames=[316, 436],
                            calibration_prediction_origins=[276, 307],
                            score_prediction_origins=[324, 435],
                            score_origin_halves=[[324, 379], [379, 435]],
                            first_eligible_generation_origin=324,
                            primary_horizon_frames=1, descriptive_horizons_frames=[2, 4])
    p['chart']['latent_dimension'] = 3
    p['models']['smooth_nonlinear']['rank'] = 1
    p['models']['switch_mean']['regime_grid'] = [2, 3]
    p['estimation']['switching_em']['max_iterations'] = 20
    p['generation_scoring'].update(draws=4, conditional_frames=20, conditional_origins_per_fish=4,
                                   stationary_frames=24, stationary_burnin_frames=4)
    p['execution_preflight']['prefix_cuts_relative_to_calibration_or_score'] = [19, 36, 55]
    p['panels'].update(context_size=10, hidden_probe_size=18)
    return p


def switching_mean_world(rng, n, d, delta=1.1, noise=0.04, sticky=0.97, slope=0.6):
    A = slope * np.eye(d)
    P = np.array([[sticky, 1 - sticky], [1 - sticky, sticky]])
    z = np.zeros(n - 1, dtype=int)
    for t in range(1, n - 1):
        z[t] = rng.choice(2, p=P[z[t - 1]])
    x = np.zeros((n, d))
    chol = np.sqrt(noise) * np.eye(d)
    for t in range(n - 1):
        x[t + 1] = A @ x[t] + delta * (1 if z[t] else -1) + chol @ rng.standard_normal(d)
    return x, z, A, P


def _fit_linear_model(x):
    return M.fit_linear(x, 0.001, 1e-6)


# ---------------------------------------------------------------- exact math

def test_forward_backward_matches_bruteforce_enumeration():
    rng = np.random.default_rng(3)
    x, z, A, P = switching_mean_world(rng, 60, 3)
    lin = _fit_linear_model(x)
    model = M.fit_switching('switch_mean', x, 2, lin, em_cfg(8))
    gamma, xi, ll, L = M.forward_backward(model, x)
    assert np.abs(gamma.sum(axis=1) - 1).max() < 1e-12
    assert np.abs(xi.sum(axis=(1, 2)) - 1).max() < 1e-12
    assert np.abs(xi.sum(axis=2) - gamma[:len(xi)]).max() < 1e-12
    xs = x[:6]
    g2, x2, ll2, _ = M.forward_backward(model, xs)
    import itertools
    K = model.K
    m = len(xs) - 1
    Tt = model.transition_tensor(xs[:-2])
    Lt = model.emission_logpdf(xs[1:], xs[:-1])
    tot, post, pair = 0.0, np.zeros((m, K)), np.zeros((m - 1, K, K))
    for zseq in itertools.product(range(K), repeat=m):
        lp = -np.log(K) + Lt[0, zseq[0]]
        for t in range(m - 1):
            lp += np.log(Tt[t, zseq[t], zseq[t + 1]]) + Lt[t + 1, zseq[t + 1]]
        w = np.exp(lp)
        tot += w
        for t in range(m):
            post[t, zseq[t]] += w
        for t in range(m - 1):
            pair[t, zseq[t], zseq[t + 1]] += w
    assert abs(np.log(tot) - ll2) < 1e-9
    assert np.abs(post / tot - g2).max() < 1e-9
    assert np.abs(pair / tot - x2).max() < 1e-9


def test_recurrent_objective_gradient_matches_finite_difference():
    rng = np.random.default_rng(4)
    K, d, rows = 2, 3, 120
    xi = rng.random((rows, K, K)) + 0.05
    xtrans = rng.standard_normal((rows, d))
    params = rng.standard_normal((K, K - 1, d + 1)) * 0.3
    xa = np.column_stack((xtrans, np.ones(rows)))
    l2 = 0.01

    def objective(theta):
        prm = theta.reshape(K, K - 1, d + 1)
        value = 0.0
        for i in range(K):
            wrow = xi[:, i, :]
            logits = np.column_stack((xa @ prm[i].T, np.zeros(rows)))
            from scipy.special import logsumexp
            logp = logits - logsumexp(logits, axis=1, keepdims=True)
            value -= float((wrow * logp).sum())
        pen = prm[:, :, :d]
        return value + l2 * float((pen ** 2).sum())

    # numeric gradient of the objective assembled as in _fit_recurrent
    theta = params.reshape(-1)
    eps = 1e-6
    numeric = np.zeros_like(theta)
    for i in range(len(theta)):
        step = np.zeros_like(theta)
        step[i] = eps
        numeric[i] = (objective(theta + step) - objective(theta - step)) / (2 * eps)
    # analytic gradient reimplemented from the module docstring identity
    grad = np.zeros_like(params)
    from scipy.special import logsumexp
    for i in range(K):
        wrow = xi[:, i, :]
        W = wrow.sum(axis=1)
        logits = np.column_stack((xa @ params[i].T, np.zeros(rows)))
        probs = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        coeff = probs[:, :K - 1] * W[:, None] - wrow[:, :K - 1]
        grad[i] = coeff.T @ xa
    grad[:, :, :d] += 2.0 * l2 * params[:, :, :d]
    assert np.abs(grad.reshape(-1) - numeric).max() < 1e-5


def test_covariance_floors_stay_positive_definite():
    rng = np.random.default_rng(5)
    d = 3
    degenerate = np.zeros((d, d))
    degenerate[0, 0] = 1.0
    floored = M.floor_spd(degenerate, 1e-6)
    eig = np.linalg.eigvalsh(floored)
    assert eig.min() >= 1e-6 - 1e-12
    np.linalg.cholesky(floored)
    em = M.make_emission('switch_cov', np.eye(d) * 0.5, np.zeros(d),
                         np.stack([degenerate, degenerate]), 1e-6)
    assert all(np.linalg.eigvalsh(em.Q[k]).min() >= 1e-6 - 1e-12 for k in range(2))


def test_rollout_seeds_bitwise_deterministic_and_data_independent():
    rng = np.random.default_rng(6)
    x, z, A, P = switching_mean_world(rng, 80, 3)
    lin = _fit_linear_model(x)
    model = M.fit_switching('switch_mean', x, 2, lin, em_cfg(6))
    init_x = np.zeros((4, 3))
    init_p = np.full((4, 2), 0.5)
    r1 = np.random.default_rng(np.random.SeedSequence([1, 0, 1, 0, 100]))
    r2 = np.random.default_rng(np.random.SeedSequence([1, 0, 1, 0, 100]))
    p1, z1 = M.rollout(model, init_x, init_p, 10, r1)
    p2, z2 = M.rollout(model, init_x, init_p, 10, r2)
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(z1, z2)
    r3 = np.random.default_rng(np.random.SeedSequence([1, 0, 1, 0, 101]))
    p3, _ = M.rollout(model, init_x, init_p, 10, r3)
    assert not np.array_equal(p1, p3)


def test_predictive_moment_matches_manual_mixture():
    rng = np.random.default_rng(7)
    x, z, A, P = switching_mean_world(rng, 100, 3)
    lin = _fit_linear_model(x)
    model = M.fit_switching('switch_mean', x, 2, lin, em_cfg(6))
    rows = x[10:14]
    probs = np.full((4, 2), 0.5)
    mean, cov = M.predictive_moment(model, rows, probs)
    means = model.emission_means(rows)
    manual = 0.5 * (means[:, 0] + means[:, 1])
    assert np.abs(mean - manual).max() < 1e-12
    assert cov.shape == (4, 3, 3)
    for i in range(4):
        assert np.linalg.eigvalsh(cov[i]).min() > 0


# ---------------------------------------------------------------- mechanism worlds

def test_switching_mean_world_recovers_offsets_and_beats_linear():
    rng = np.random.default_rng(10)
    # delta/noise chosen for EM identifiability; matched-design shrinkage (fitted A absorbs
    # part of the persistent offset) caps fitted deltas below truth, so assertions use > 0.7.
    x, z, A, P = switching_mean_world(rng, 900, 3, delta=2.0, noise=0.04)
    lin = _fit_linear_model(x)
    model = M.fit_switching('switch_mean', x, 2, lin, em_cfg(30))
    assert model.support.min() > 0.2 * (len(x) - 1)
    ordered = model.emission.delta[np.argsort(model.emission.delta.mean(axis=1))]
    means = ordered.mean(axis=1)
    assert means[0] < -0.7 and means[1] > 0.7
    assert np.diag(model.transition).min() > 0.8
    linear_model = M.make_linear_model(lin, 1e-6)
    _, _, ll_lin, _ = M.forward_backward(linear_model, x)
    assert model.loglik > ll_lin + 50
    gamma, _, _, _ = M.forward_backward(model, x)
    hard = gamma.argmax(axis=1)
    acc = max((hard == z).mean(), (hard != z).mean())
    assert acc > 0.85


def test_switching_covariance_world_recovers_scales_and_beats_linear():
    rng = np.random.default_rng(11)
    n, d = 900, 3
    sticky = 0.97
    P = np.array([[sticky, 1 - sticky], [1 - sticky, sticky]])
    z = np.zeros(n - 1, dtype=int)
    for t in range(1, n - 1):
        z[t] = rng.choice(2, p=P[z[t - 1]])
    x = np.zeros((n, d))
    qs = [0.02, 0.5]
    for t in range(n - 1):
        x[t + 1] = 0.6 * x[t] + np.sqrt(qs[z[t]]) * rng.standard_normal(d)
    lin = _fit_linear_model(x)
    model = M.fit_switching('switch_cov', x, 2, lin, em_cfg(30))
    assert model.support.min() > 0.15 * (n - 1)
    traces = sorted(float(np.trace(model.emission.Q[k])) for k in range(2))
    assert traces[0] < 0.12 * d and traces[1] > 0.3 * d
    assert traces[1] / traces[0] > 4.0
    gamma, _, _, _ = M.forward_backward(model, x)
    hard = gamma.argmax(axis=1)
    acc = max((hard == z).mean(), (hard != z).mean())
    assert acc > 0.8
    linear_model = M.make_linear_model(lin, 1e-6)
    _, _, ll_lin, _ = M.forward_backward(linear_model, x)
    assert model.loglik > ll_lin + 50


def recurrent_gating_world(rng, n, d, noise=0.03, delta=0.5):
    """Shared moderate mean offsets plus strongly state-dependent gating."""
    z = np.zeros(n - 1, dtype=int)
    x = np.zeros((n, d))
    chol = np.sqrt(noise) * np.eye(d)
    for t in range(n - 1):
        x[t + 1] = 0.6 * x[t] + delta * (1 if z[t] else -1) + chol @ rng.standard_normal(d)
        if t < n - 2:
            gate = 4.0 * x[t + 1, 0]
            p_stay = 1.0 / (1.0 + np.exp(-(gate if z[t] == 0 else -gate)))
            z[t + 1] = z[t] if rng.random() < p_stay else 1 - z[t]
    return x, z


def test_recurrent_gating_world_rslds_beats_matched_slds():
    rng = np.random.default_rng(12)
    x, z = recurrent_gating_world(rng, 700, 3)
    lin = _fit_linear_model(x)
    slds = M.fit_switching('slds', x, 2, lin, em_cfg(25))
    rslds = M.fit_rslds(x, slds, em_cfg(15))
    nll_s = M.mean_prediction_log_nll(slds, x, np.arange(400, 698))
    nll_r = M.mean_prediction_log_nll(rslds, x, np.arange(400, 698))
    assert nll_r < nll_s - 0.02
    assert rslds.support.min() > 0.15 * (len(x) - 1)


def test_smooth_nonlinear_world_recovers_nonlinearity_and_beats_linear():
    rng = np.random.default_rng(13)
    n, d, rank = 800, 3, 1
    # Flip-sustained saturating oscillator: negative U makes tanh feedback compete with the
    # negative linear slope, so every half-cycle crosses the curved tanh region at high
    # amplitude.  This strength is required because the locked objective's ridge penalty
    # on U/V otherwise makes collapse to the linear solution preferable (verified: weak
    # worlds converge to |U|,|V| ~ 0.01 and learn nothing).
    e = np.array([0.8, -0.6, 0.5])
    e = e / np.linalg.norm(e)
    U_true = -2.0 * e[:, None]
    V_true = 1.5 * e[None, :]
    x = np.zeros((n, d))
    for t in range(n - 1):
        x[t + 1] = -0.8 * x[t] + U_true @ np.tanh(V_true @ x[t]) + 0.01 * rng.standard_normal(d)
    lin = _fit_linear_model(x)
    model = M.fit_smooth_nonlinear(x, lin, rank, 0.001, 1e-6)
    assert model.converged
    nl = model.nonlinear
    residual_nl = x[1:] - (x[:-1] @ nl['A'].T + nl['b'] + np.tanh(x[:-1] @ nl['V'].T) @ nl['U'].T)
    lin_resid_var = float((lin['residual'] ** 2).mean())
    nl_resid_var = float((residual_nl ** 2).mean())
    assert nl_resid_var < 0.5 * lin_resid_var
    nll_lin = M.mean_prediction_log_nll(M.make_linear_model(lin, 1e-6), x, np.arange(400, 798))
    nll_nl = M.mean_prediction_log_nll(model, x, np.arange(400, 798))
    assert nll_nl < nll_lin - 0.1


# ---------------------------------------------------------------- generation metrics

def test_generation_metrics_replicate_pg2_definitions():
    rng = np.random.default_rng(14)
    frames, probes, draws = 20, 18, 4
    truth = rng.standard_normal((frames, probes)) + np.sin(np.arange(frames))[:, None] * 0.2
    paths = truth[None] + 0.05 * rng.standard_normal((draws, frames, probes))
    ref = gen.reference_of(truth)
    ens = gen.ensemble(paths)
    row = gen.score(ens, truth, ref)
    assert set(('amplitude', 'spatial_cov', 'temporal_cov', 'acf', 'path_es', 'psd_tv',
                'tail_rate', 'reference_tail_rate', 'mse', 'mean_draw_mse')) <= set(row)
    assert row['mse'] < 0.01
    assert row['mean_draw_mse'] < 0.01
    assert row['acf'] < 0.3
    assert row['path_es'] < 0.2
    # exact PG2 replication spot-checks
    centered = paths - paths.mean(axis=1, keepdims=True)
    variance = np.einsum('mtc,mtc->c', centered, centered) / (draws * frames)
    lag2 = np.einsum('mtc,mtc->c', centered[:, 2:], centered[:, :-2]) / (draws * (frames - 2))
    np.testing.assert_allclose(ens.statistics['acf'][0], lag2 / np.maximum(variance, 1e-12))
    centered_t = truth - truth.mean(axis=0, keepdims=True)
    assert np.abs(ref['tail'] - float(np.mean(np.abs(truth) > 5.0))) < 1e-12


# ---------------------------------------------------------------- pipeline fixture

def _fixture_file(root, p, index, rng_seed=991):
    rng = np.random.default_rng(rng_seed + index)
    nframes = 436
    x, z, A, P = switching_mean_world(rng, nframes, 10, delta=0.5, noise=0.05)
    readout = rng.standard_normal((10, 18)) * 0.7
    y = x @ readout + 0.3 * rng.standard_normal((nframes, 18))
    for a, b in p['information']['embargo_frames']:
        x[a:b] = y[a:b] = np.nan
    source = p['data']['fish'][index]
    source['shape'] = [28, nframes]
    path = root / source['file']
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as h:
        h['traces'] = np.column_stack((x, y)).T.astype(np.float32)
    source['traces_sha256'] = sha256(path.read_bytes()).hexdigest()
    panels = {'context': list(range(10)), 'probe': list(range(10, 28))}
    for role, ids in panels.items():
        source[f'{role}_panel_sha256'] = _panel_digest(ids)
    return source, panels


def test_full_replay_slice_ledger_freeze_order_and_audits(tmp_path, monkeypatch, trial):
    monkeypatch.setattr(cmp, 'SUPPORT_MIN', 5.0)
    home = tmp_path.resolve()
    root = home / trial['data']['cache_root_relative_to_home']
    fixtures = [_fixture_file(root, trial, i) for i in range(2)]
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    results, ledger = {}, []
    decision = runner._execute(trial, {s['id']: ids for s, ids in fixtures}, results, ledger)
    freeze = next(i for i, e in enumerate(ledger) if e['event'] == 'all_predictions_and_generation_ensembles_frozen')
    assert all(e['event'] == 'trace_admitted' for e in ledger[:2])
    expected = {('fit', 'context'): [0, 260], ('fit', 'probe'): [0, 260],
                ('calibration', 'context'): [268, 308], ('score', 'context'): [316, 436],
                ('score', 'probe'): [316, 436]}
    for fish, result in results.items():
        read = [(i, e) for i, e in enumerate(ledger) if e.get('fish') == fish and e['event'] == 'decode_slice']
        assert {(e['phase'], e['role']): e['frames_half_open'] for _, e in read} == expected
        assert len(read) == 5
        # every probe decode happens strictly after the freeze event
        probe_reads = [i for i, e in read if e['role'] == 'probe' and e['phase'] == 'score']
        assert all(i > freeze for i in probe_reads)
        fit_reads = [i for i, e in read if e['phase'] == 'fit' or e['role'] == 'context']
        assert all(i < freeze for i in fit_reads)
        for arm, arow in result['arms'].items():
            if arow is None:
                continue
            audit = arow['audit']
            assert audit['bitwise_causal'], f'{fish}/{arm} failed bitwise causality'
            assert len(audit['cuts']) == 3
            assert all(c['predictions_compared'] > 0 and c['generations_compared'] > 0 for c in audit['cuts'])
    assert 'rows' in decision and len(decision['rows']) == 7
    assert set(decision['equal_fish_mean_gains']) == set(M.ARM_ORDER)


def _frozen_linear(trial, root):
    source, panels = _fixture_file(root, trial, 0)
    info = trial['information']
    with io.admit(root, trial['data'], source, panels, info, []) as stream:
        context_fit, probe_fit = stream.read_fit()
        score_context = stream.read_context('score')
        stream.read_context('calibration')
    fit = cmp.fit_all(context_fit, probe_fit, trial)
    latent = fit.chart.latent(score_context)
    gen_origins = cmp.generation_origins(trial)
    frozen = cmp.freeze_arm(fit.linear_model, fit, latent, trial, 0, 0, gen_origins)
    return fit, latent, frozen, gen_origins, info


@pytest.mark.parametrize('poison', [100000.0, 0.5])
def test_finite_future_context_corruption_leaves_prefix_bitwise(tmp_path, trial, poison):
    """Finite corruption of future context frames must not alter any frozen output whose
    origin precedes the corruption boundary, even when it is large enough to garbage the
    later predictions (K=1 linear normalization cannot fail closed for finite values)."""
    fit, latent, frozen_clean, gen_origins, info = _frozen_linear(trial, tmp_path.resolve() / 'cache')
    score_start = info['score_frames'][0]
    cut = 60
    poisoned = latent.copy()
    poisoned[cut:] = poison
    frozen_bad = cmp.freeze_arm(fit.linear_model, fit, poisoned, trial, 0, 0, gen_origins)
    pred_rel = frozen_clean['pred_rel']
    compared = 0
    for i, t in enumerate(pred_rel):
        if t + 1 <= cut:
            compared += 1
            assert np.array_equal(frozen_clean['mean_latent'][i], frozen_bad['mean_latent'][i])
            assert np.array_equal(frozen_clean['beta'][t], frozen_bad['beta'][t])
    assert compared > 20
    gen_compared = 0
    for a, b in zip(frozen_clean['conditional'], frozen_bad['conditional']):
        if a['origin'] - score_start + 1 <= cut:
            gen_compared += 1
            assert np.array_equal(a['paths'], b['paths'])
    assert gen_compared > 0
    changed = [i for i, t in enumerate(pred_rel)
               if t + 1 > cut and not np.array_equal(frozen_clean['mean_latent'][i], frozen_bad['mean_latent'][i])]
    assert changed, 'corruption never bites: the test cannot prove causality sensitivity'


@pytest.mark.parametrize('poison', [np.nan])
def test_hard_poisoned_future_context_fails_closed(tmp_path, trial, poison):
    fit, latent, frozen_clean, gen_origins, info = _frozen_linear(trial, tmp_path.resolve() / 'cache')
    poisoned = latent.copy()
    poisoned[60:] = poison
    with pytest.raises((DiagnosticError, np.linalg.LinAlgError, ValueError)):
        cmp.freeze_arm(fit.linear_model, fit, poisoned, trial, 0, 0, gen_origins)



def test_nan_poison_in_future_context_is_rejected_but_prefix_stays_causal(tmp_path, trial):
    root = tmp_path.resolve() / 'cache'
    source, panels = _fixture_file(root, trial, 0)
    with io.admit(root, trial['data'], source, panels, trial['information'], []) as stream:
        context_fit, probe_fit = stream.read_fit()
        score_context = stream.read_context('score')
        stream.read_context('calibration')
    fit = cmp.fit_all(context_fit, probe_fit, trial)
    latent = fit.chart.latent(score_context)
    poisoned = latent.copy()
    poisoned[60:] = np.nan
    with pytest.raises((DiagnosticError, np.linalg.LinAlgError, ValueError)):
        M.forward_filter(fit.linear_model, poisoned)
    # prefix up to the poison remains a valid causal computation
    _, beta, _ = M.forward_filter(fit.linear_model, latent)
    _, beta_pre, _ = M.forward_filter(fit.linear_model, latent[:60])
    assert np.array_equal(beta[:60], beta_pre)


# ---------------------------------------------------------------- admission discipline

def test_admission_denials(tmp_path, trial):
    root = tmp_path.resolve() / 'cache'
    source, panels = _fixture_file(root, trial, 0)
    info = trial['information']
    # embargo/overlap denial inside a valid phase
    with io.admit(root, trial['data'], source, panels, info, []) as stream:
        stream.read_fit()
        with pytest.raises(DiagnosticError):
            stream._read('calibration', 'context', 268, 312)
        with pytest.raises(DiagnosticError):
            stream.read_targets('score')
        with pytest.raises(DiagnosticError):
            stream.read_probe_phase('score')
        stream.read_context('calibration')
        stream.read_context('score')
        with pytest.raises(DiagnosticError, match='repeated|unauthorized'):
            stream.read_context('score')
        stream.release_targets()
        probes = stream.read_probe_phase('score')
        assert probes.shape == (120, 18)


def test_repeated_slice_denied_and_release_ordering(tmp_path, trial):
    root = tmp_path.resolve() / 'cache'
    source, panels = _fixture_file(root, trial, 0)
    info = trial['information']
    with io.admit(root, trial['data'], source, panels, info, []) as stream:
        stream.read_fit()
        stream.read_context('calibration')
        stream.read_context('score')
        stream.release_targets()
        stream.read_probe_phase('score')
        with pytest.raises(DiagnosticError):
            stream.read_probe_phase('score')
        with pytest.raises(DiagnosticError):
            stream.read_targets('score')


def test_admission_rejects_layout_violations(tmp_path, trial):
    root = tmp_path.resolve() / 'cache'
    source, panels = _fixture_file(root, trial, 0)
    info = trial['information']
    data = deepcopy(trial['data'])
    # wrong shape
    bad = deepcopy(source)
    bad['shape'] = [28, 435]
    with pytest.raises(DiagnosticError):
        with io.admit(root, data, bad, panels, info, []):
            pass
    # sha mismatch
    bad2 = deepcopy(source)
    bad2['traces_sha256'] = '0' * 64
    with pytest.raises(DiagnosticError):
        with io.admit(root, data, bad2, panels, info, []):
            pass
    # external link
    source3, _ = _fixture_file(root, trial, 1)
    path3 = root / source3['file']
    with h5py.File(path3, 'a') as h:
        del h['traces']
        h['traces'] = h5py.ExternalLink('other.h5', 'traces')
    source3['traces_sha256'] = sha256(path3.read_bytes()).hexdigest()
    with pytest.raises(DiagnosticError):
        with io.admit(root, data, source3, panels, info, []):
            pass


def test_overlapping_panels_denied(trial):
    receipt = {'fish': {}}
    for entry in trial['data']['fish']:
        ids_c = list(range(10))
        ids_p = list(range(8, 26))  # overlaps context
        receipt['fish'][entry['id']] = {
            'traces_sha256': entry['traces_sha256'],
            'context_roi_indices': ids_c, 'probe_roi_indices': ids_p,
        }
        entry['context_panel_sha256'] = _panel_digest(ids_c)
        entry['probe_panel_sha256'] = _panel_digest(ids_p)
    with pytest.raises(DiagnosticError, match='overlap'):
        io.validate_panels(trial, receipt)
