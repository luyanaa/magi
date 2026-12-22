"""M6-3 alpha-free PEM refit audit runner (protocol results/magi_hg/m6_3_alpha_free_protocol.json).

Pure-simulation k=1 sibling of m6_audit_run.py. Frozen modules are imported
read-only; this module adds:
  - matched-PEM-alpha-free tier: x = [a_total, d] fitted per inference machine,
    ridge penalizes d only, dual starts [linp_A, 0] and [0.95, 0];
  - restricted LINfit-d0-alphafree: d = 0, a_total free, dual starts;
  - E3 alpha-parameterized operator error;
  - bitwise panel-reuse gate vs v2 archive;
  - grid filter normalization gate.

CLI:
  python -m experiments.magi_hg_round.m6_audit_run_af gate-b <out_json>
  python -m experiments.magi_hg_round.m6_audit_run_af cell <seed> <linear|nonlinear> <outdir> [--ridges 1,10,100]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import m6_pem, m6_plds as lin
from .m6_audit_grid import (make_grid, transition_matrix, emission_loglik,
                            mu0_scalar, v0_scalar, filter_exact,
                            _pem_filter_core_numba)
from .m6_audit_run import (T_SIM, FIT_SPLIT, N_SIM, DT, HORIZON_BINS, N_ORIGINS,
                           ORIGIN_SPACING_BINS, N_GRID_MAX, GRID_ZMAX, GRID_M,
                           RIDGES, SIM_SEED_LINFIT, VAR_FLOOR,
                           make_truth_k1, simulate_regime_checked_k1,
                           fit_linear_base_k1, score_pair, score_pair_mc,
                           operator_error, with_d, lin_of, stationary_measure,
                           score_grid_exact)
from .m6_pem_fast_ad import pem_predll_fast_ad

ROOT = Path(__file__).resolve().parent.parent.parent
PROTOCOL_PATH = ROOT / "results/magi_hg/m6_3_alpha_free_protocol.json"
PROTOCOL_SHA256 = json.loads(PROTOCOL_PATH.read_text()) and hashlib.sha256(
    PROTOCOL_PATH.read_bytes()).hexdigest()
ARCHIVE_CELLS = ROOT / "artifacts/magi_hg/m6_audit/cells"
STARTS = ((None, 0.0), (0.95, 0.0))  # None -> linp['A'][0,0]
LBFGS_OPTS = {'maxiter': 200, 'ftol': 1e-9, 'gtol': 1e-5, 'maxfun': 6000, 'eps': 1e-6}


# ----------------------------- panel / gates -----------------------------

def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def make_panel(seed, nonlinear):
    rng = np.random.default_rng(seed)
    truep, Y, zt, regime = simulate_regime_checked_k1(rng, nonlinear)
    Yfit = np.ascontiguousarray(Y[:FIT_SPLIT])
    Yev = np.ascontiguousarray(Y[FIT_SPLIT:])
    z, dz = make_grid(GRID_ZMAX, GRID_M)
    return truep, Y, zt, regime, Yfit, Yev, z, dz


def truth_params_dict(truep):
    return {'a': float(truep['A'][0, 0]), 'd': float(truep['D'][0, 0]),
            'Q': float(truep['Q'][0, 0]),
            'C': truep['C'].reshape(-1).tolist(),
            'b': truep['b'].reshape(-1).tolist()}


def linfit_dict(linp):
    return {'a': float(linp['A'][0, 0]), 'Q': float(linp['Q'][0, 0]),
            'C': linp['C'].reshape(-1).tolist(),
            'b': linp['b'].reshape(-1).tolist()}


def exact_equal(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(exact_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(exact_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return float(a) == float(b)
    return a == b


def max_abs_diff(a, b):
    if isinstance(a, dict):
        return max(max_abs_diff(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return max(max_abs_diff(x, y) for x, y in zip(a, b))
    return abs(float(a) - float(b))


def verify_panel_against_archive(seed, nonlinear, truep, regime, Yfit, Yev, linp):
    truth = 'nonlinear' if nonlinear else 'linear'
    arc_path = ARCHIVE_CELLS / f"cell_s{seed}_{truth}.json"
    arc = json.loads(arc_path.read_text())
    tp = truth_params_dict(truep)
    lf = linfit_dict(linp)
    tp_exact = exact_equal(tp, arc['truth_params'])
    regime_exact = exact_equal(regime, arc['regime'])
    lf_exact = exact_equal(lf, arc['linfit'])
    res = {
        'archive_cell': str(arc_path.relative_to(ROOT)),
        'yfit_sha256': sha256_array(Yfit),
        'yev_sha256': sha256_array(Yev),
        'yfit_shape': list(Yfit.shape), 'yev_shape': list(Yev.shape),
        'yfit_dtype': str(Yfit.dtype), 'yev_dtype': str(Yev.dtype),
        'truth_params_exact_match': bool(tp_exact),
        'regime_exact_match': bool(regime_exact),
        'linfit_exact_match': bool(lf_exact),
        'truth_params_max_abs_diff': float(max_abs_diff(tp, arc['truth_params'])),
        'linfit_max_abs_diff': float(max_abs_diff(lf, arc['linfit'])),
        'archive_protocol_sha256': arc.get('protocol_sha256'),
        'panel_sha256_note': (
            "v2 cell archive stores no raw Y arrays; equivalence to the v2 panel is pinned "
            "by exact equality of the deterministic seed-stream outputs truth_params + regime "
            "(including n_draws) and of linfit = fit_plds(Yfit) (float-exact), which is a "
            "deterministic function of Yfit"
        ),
        'pass': bool(tp_exact and regime_exact and lf_exact),
    }
    return res


def check_norm_errors(Yfit, Yev, params, dt, z, dz, ll_tab=None, prior=None, do_filter_exact=True):
    """Return max deviations from unit normalization for grid filter paths."""
    a = float(params['A'][0, 0])
    d = float(params['D'][0, 0]) if 'D' in params else 0.0
    q = float(params['Q'][0, 0])
    Tmat = transition_matrix(a, d, q, z, dz)
    row_err = float(np.max(np.abs(Tmat.sum(axis=1) - 1.0)))
    if ll_tab is None:
        ll_tab = np.ascontiguousarray(emission_loglik(Yfit, params['C'], params['b'], dt, z))
    if prior is None:
        mu0 = mu0_scalar(params['mu0'])
        V0 = v0_scalar(params['V0'])
        prior = np.exp(-0.5 * (z - mu0) ** 2 / V0) / np.sqrt(2 * np.pi * V0) * dz
        prior = np.ascontiguousarray(prior / prior.sum())
    Tn, M = ll_tab.shape
    p = prior.copy()
    core_err = float(abs(p.sum() - 1.0))
    for t in range(Tn):
        if t > 0:
            p = p @ Tmat
        row = ll_tab[t]
        mx = row.max()
        w = p * np.exp(row - mx)
        s = w.sum()
        if s <= 0.0:
            s = 1e-300
        p = w / s
        e = abs(float(p.sum()) - 1.0)
        if e > core_err:
            core_err = e
    out = {'transition_row_sum_error': row_err,
           'pem_filter_core_posterior_sum_error': core_err,
           'max_error': max(row_err, core_err)}
    if do_filter_exact:
        Tfit = Yfit.shape[0]
        max_r0 = min(ORIGIN_SPACING_BINS * (N_ORIGINS - 1), Yev.shape[0] - HORIZON_BINS)
        hist = np.vstack([Yfit, Yev[:max_r0]]).astype(np.float64)
        _, _, posts = filter_exact(hist, Tmat, params['C'], params['b'], dt, z, dz,
                                   params['mu0'], params['V0'])
        fe_err = float(np.max(np.abs(posts.sum(axis=1) - 1.0)))
        out['filter_exact_posterior_sum_error'] = fe_err
        out['max_error'] = max(out['max_error'], fe_err)
    out['pass'] = bool(out['max_error'] < 1e-9)
    return out


# ----------------------------- fitting (alpha-free) -----------------------------

def with_ad(base_params, a_total, d):
    p = dict(base_params)
    p['A'] = np.array([[float(a_total)]])
    p['D'] = np.array([[float(d)]])
    return p


def _lap_fun_ad(x, base_params, Yfit, dt, ridge_d):
    a_total = float(x[0])
    d = float(x[1])
    # Numerical guard: with unconstrained a_total the L-BFGS-B line search can
    # probe unstable regions (e.g. a_total > 1 with tiny linear-fit Q), where
    # the UKF covariance overflows and numba raises LinAlgError. Return a large
    # finite penalty so the line search backtracks; valid-domain objective is
    # unchanged.
    try:
        pll = pem_predll_fast_ad(a_total, d, base_params, Yfit, dt, (1, 1))
        val = -(pll - ridge_d * d * d)
        if not np.isfinite(val):
            return 1e12
        return float(val)
    except Exception:
        return 1e12


def _lap_exact_eval(base_params, Yfit, dt, a_total, d, ridge_d):
    params = with_ad(base_params, a_total, d)
    _, _, pll = m6_pem.filter_history_nl(Yfit, params, dt, return_pred_ll=True)
    pem_loglik = float(pll.sum())
    return pem_loglik, float(-(pem_loglik - ridge_d * d * d))


def _starts_2d(linp_a):
    return [[float(linp_a), 0.0], [0.95, 0.0]]


def fit_pem_lap_ad(base_params, Yfit, dt, ridge_d, maxiter=200, ftol=1e-9, gtol=1e-5):
    """Fit x=[a_total,d] by L-BFGS-B on Laplace PEM objective; ridge on d only.
    Dual starts [linp_A,0] and [0.95,0]; keep smaller objective."""
    from scipy.optimize import minimize
    linp_a = float(base_params['A'][0, 0])
    opts = dict(LBFGS_OPTS)
    opts.update({'maxiter': int(maxiter), 'ftol': float(ftol), 'gtol': float(gtol),
                 'maxfun': int(30 * maxiter)})
    t0 = time.time()
    run_details = []
    best = None
    for x0 in _starts_2d(linp_a):
        t1 = time.time()
        res = minimize(lambda x: _lap_fun_ad(x, base_params, Yfit, dt, ridge_d),
                       np.array(x0, dtype=np.float64), method='L-BFGS-B', options=opts)
        run_details.append({
            'x0': [float(v) for v in x0],
            'x': [float(v) for v in res.x],
            'negobjective_opt': float(res.fun),
            'nfev': int(res.nfev), 'nit': int(res.nit),
            'converged': bool(res.status == 0), 'message': str(res.message),
            'start_seconds': time.time() - t1,
        })
        if best is None or float(res.fun) < best['negobjective_opt']:
            best = run_details[-1]
    a_hat, d_hat = float(best['x'][0]), float(best['x'][1])
    pem_loglik, negobj_exact = _lap_exact_eval(base_params, Yfit, dt, a_hat, d_hat, ridge_d)
    return {
        'a_total': a_hat, 'd': d_hat, 'alpha': a_hat + d_hat,
        'negobjective': negobj_exact, 'negobjective_opt': float(best['negobjective_opt']),
        'pem_loglik': pem_loglik,
        'converged': bool(best['converged']), 'nit': int(best['nit']),
        'nfev': int(best['nfev']), 'message': str(best['message']),
        'starts': run_details, 'fit_seconds': time.time() - t0,
    }


def fit_pem_lap_ad_restricted(base_params, Yfit, dt, maxiter=200, ftol=1e-9, gtol=1e-5):
    """Fit d=0 restricted model: scalar a_total free, no ridge, dual starts."""
    from scipy.optimize import minimize
    linp_a = float(base_params['A'][0, 0])
    opts = dict(LBFGS_OPTS)
    opts.update({'maxiter': int(maxiter), 'ftol': float(ftol), 'gtol': float(gtol),
                 'maxfun': int(30 * maxiter)})
    t0 = time.time()
    run_details = []
    best = None
    for a0 in (float(linp_a), 0.95):
        t1 = time.time()
        res = minimize(
            lambda x: _lap_fun_ad(np.array([float(x[0]), 0.0]), base_params, Yfit, dt, 0.0),
            np.array([a0], dtype=np.float64), method='L-BFGS-B', options=opts)
        run_details.append({
            'x0': [a0], 'x': [float(res.x[0])],
            'negobjective_opt': float(res.fun),
            'nfev': int(res.nfev), 'nit': int(res.nit),
            'converged': bool(res.status == 0), 'message': str(res.message),
            'start_seconds': time.time() - t1,
        })
        if best is None or float(res.fun) < best['negobjective_opt']:
            best = run_details[-1]
    a_hat = float(best['x'][0])
    pem_loglik, negobj_exact = _lap_exact_eval(base_params, Yfit, dt, a_hat, 0.0, 0.0)
    return {
        'a_total': a_hat, 'd': 0.0, 'alpha': a_hat,
        'negobjective': negobj_exact, 'negobjective_opt': float(best['negobjective_opt']),
        'pem_loglik': pem_loglik,
        'converged': bool(best['converged']), 'nit': int(best['nit']),
        'nfev': int(best['nfev']), 'message': str(best['message']),
        'starts': run_details, 'fit_seconds': time.time() - t0,
    }


def pem_predll_grid_ad(a_total, d, base_params, Yfit, dt, z, dz, ridge,
                       ll_tab=None, prior=None):
    """Grid alpha-free PEM objective: -(predll(a_total,d) - ridge*d^2)."""
    Q = float(np.asarray(base_params['Q']).reshape(-1)[0])
    # Numerical guard: unconstrained a_total line search can probe rows where
    # exp(-diff^2/(2Q)) underflows to zero -> 0/0 row normalization in the
    # frozen transition_matrix; return a large finite penalty instead.
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        Tmat = transition_matrix(float(a_total), float(d), Q, z, dz)
    if not np.all(np.isfinite(Tmat)):
        return 1e12
    if ll_tab is None:
        ll_tab = np.ascontiguousarray(emission_loglik(Yfit, base_params['C'],
                                                      base_params['b'], dt, z))
    if prior is None:
        mu0 = mu0_scalar(base_params['mu0'])
        V0 = v0_scalar(base_params['V0'])
        prior = np.exp(-0.5 * (z - mu0) ** 2 / V0) / np.sqrt(2 * np.pi * V0) * dz
        prior = np.ascontiguousarray(prior / prior.sum())
    predll = _pem_filter_core_numba(np.ascontiguousarray(ll_tab), Tmat,
                                    np.ascontiguousarray(prior))
    return -(float(predll) - ridge * float(d) ** 2)


def _grid_prep(base_params, Yfit, dt, z, dz):
    ll_tab = np.ascontiguousarray(emission_loglik(Yfit, base_params['C'],
                                                  base_params['b'], dt, z))
    mu0 = mu0_scalar(base_params['mu0'])
    V0 = v0_scalar(base_params['V0'])
    prior = np.exp(-0.5 * (z - mu0) ** 2 / V0) / np.sqrt(2 * np.pi * V0) * dz
    prior = np.ascontiguousarray(prior / prior.sum())
    return ll_tab, prior


def fit_pem_grid_ad(base_params, Yfit, dt, ridge, z, dz, maxiter=200,
                    ll_tab=None, prior=None):
    """Fit x=[a_total,d] on exact-grid PEM predictive likelihood; ridge on d only.
    Dual starts [linp_A,0] and [0.95,0]; keep smaller objective."""
    from scipy.optimize import minimize
    if ll_tab is None or prior is None:
        ll_tab, prior = _grid_prep(base_params, Yfit, dt, z, dz)
    linp_a = float(base_params['A'][0, 0])
    opts = dict(LBFGS_OPTS)
    opts.update({'maxiter': int(maxiter), 'maxfun': int(30 * maxiter)})
    t0 = time.time()
    run_details = []
    best = None
    for x0 in _starts_2d(linp_a):
        t1 = time.time()
        res = minimize(
            lambda x: pem_predll_grid_ad(x[0], x[1], base_params, Yfit, dt, z, dz,
                                         ridge, ll_tab=ll_tab, prior=prior),
            np.array(x0, dtype=np.float64), method='L-BFGS-B', options=opts)
        run_details.append({
            'x0': [float(v) for v in x0],
            'x': [float(v) for v in res.x],
            'negobjective_opt': float(res.fun),
            'nfev': int(res.nfev), 'nit': int(res.nit),
            'converged': bool(res.status == 0), 'message': str(res.message),
            'start_seconds': time.time() - t1,
        })
        if best is None or float(res.fun) < best['negobjective_opt']:
            best = run_details[-1]
    a_hat, d_hat = float(best['x'][0]), float(best['x'][1])
    return {
        'a_total': a_hat, 'd': d_hat, 'alpha': a_hat + d_hat,
        'negobjective': float(best['negobjective_opt']),
        'converged': bool(best['converged']), 'nit': int(best['nit']),
        'nfev': int(best['nfev']), 'message': str(best['message']),
        'starts': run_details, 'fit_seconds': time.time() - t0,
    }


def fit_pem_grid_ad_restricted(base_params, Yfit, dt, z, dz, maxiter=200,
                               ll_tab=None, prior=None):
    """Fit d=0 restricted model: scalar a_total free, no ridge, dual starts."""
    from scipy.optimize import minimize
    if ll_tab is None or prior is None:
        ll_tab, prior = _grid_prep(base_params, Yfit, dt, z, dz)
    linp_a = float(base_params['A'][0, 0])
    opts = dict(LBFGS_OPTS)
    opts.update({'maxiter': int(maxiter), 'maxfun': int(30 * maxiter)})
    t0 = time.time()
    run_details = []
    best = None
    for a0 in (linp_a, 0.95):
        t1 = time.time()
        res = minimize(
            lambda x: pem_predll_grid_ad(x[0], 0.0, base_params, Yfit, dt, z, dz,
                                         0.0, ll_tab=ll_tab, prior=prior),
            np.array([a0], dtype=np.float64), method='L-BFGS-B', options=opts)
        run_details.append({
            'x0': [float(a0)], 'x': [float(res.x[0])],
            'negobjective_opt': float(res.fun),
            'nfev': int(res.nfev), 'nit': int(res.nit),
            'converged': bool(res.status == 0), 'message': str(res.message),
            'start_seconds': time.time() - t1,
        })
        if best is None or float(res.fun) < best['negobjective_opt']:
            best = run_details[-1]
    a_hat = float(best['x'][0])
    return {
        'a_total': a_hat, 'd': 0.0, 'alpha': a_hat,
        'negobjective': float(best['negobjective_opt']),
        'converged': bool(best['converged']), 'nit': int(best['nit']),
        'nfev': int(best['nfev']), 'message': str(best['message']),
        'starts': run_details, 'fit_seconds': time.time() - t0,
    }


def operator_error_alpha(truep, a_total_hat, d_hat, z, dz):
    base = operator_error(truep, a_total_hat, d_hat, z, dz)
    a_t = float(truep['A'][0, 0])
    d_t = float(truep['D'][0, 0])
    alpha_t = a_t + d_t
    alpha_h = float(a_total_hat) + float(d_hat)
    alpha_err = alpha_h - alpha_t
    ident_err = abs((base['a_err'] + base['d_err']) - alpha_err)
    out = dict(base)
    out.update({
        'alpha_hat': alpha_h, 'alpha_true': alpha_t, 'alpha_err': alpha_err,
        'a_total_hat': float(a_total_hat), 'a_err': float(a_total_hat) - a_t,
        'd_hat': float(d_hat), 'd_err': float(d_hat) - d_t,
        'alpha_identity_abs_error': ident_err,
    })
    return out


# ----------------------------- cell runner -----------------------------

def run_cell_af(seed, nonlinear, outdir, ridges=RIDGES, do_mc=True):
    tcell0 = time.time()
    truth = 'nonlinear' if nonlinear else 'linear'
    truep, Y, zt, regime, Yfit, Yev, z, dz = make_panel(seed, nonlinear)
    t_panel = time.time() - tcell0

    t0 = time.time()
    linp = fit_linear_base_k1(Yfit)
    t_linfit = time.time() - t0
    linp_nopd = lin_of(linp)

    gate_b = verify_panel_against_archive(seed, nonlinear, truep, regime, Yfit, Yev, linp)
    if not gate_b['pass']:
        raise RuntimeError(f"GATE_B_FAILED seed={seed} truth={truth}: {gate_b}")

    out = {'seed': int(seed), 'truth': truth, 'regime': regime,
           'protocol_sha256': PROTOCOL_SHA256,
           'protocol_file_sha256': hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest(),
           'truth_params': truth_params_dict(truep),
           'linfit': linfit_dict(linp),
           'panel_sha256': {'yfit': gate_b['yfit_sha256'], 'yev': gate_b['yev_sha256'],
                            'yfit_shape': gate_b['yfit_shape'], 'yev_shape': gate_b['yev_shape'],
                            'yfit_dtype': gate_b['yfit_dtype'], 'yev_dtype': gate_b['yev_dtype']},
           'archive_bitwise_check': gate_b,
           'ridges': [float(r) for r in ridges],
           'timing': {'panel_seconds': t_panel, 'linfit_seconds': t_linfit}}

    # ---------- oracle tier (unchanged) ----------
    t0 = time.time()
    oracle_nl = truep if nonlinear else truep
    oracle_lin = dict(truep)
    oracle_lin['D'] = np.array([[0.0]])
    oracle_lin_nopd = lin_of(oracle_lin)
    oracle = {}
    for inference in ('laplace', 'grid'):
        key_nl = dict(oracle_nl) if 'D' in oracle_nl else with_d(oracle_nl, 0.0)
        if not nonlinear:
            key_nl = with_d(oracle_lin, 0.0)
        sc = score_pair(Yfit, Yev, key_nl, oracle_lin_nopd, DT, z, dz, inference)
        oracle[inference] = sc
    oracle_mc = score_pair_mc(Yfit, Yev, with_d(oracle_lin, float(truep['D'][0, 0])),
                              oracle_lin_nopd)
    out['oracle'] = {'grid_exact': oracle, 'mc_reference': oracle_mc}

    if not nonlinear:
        model_e4 = oracle_lin_nopd
        d_e4 = 0.0
    else:
        model_e4 = with_d(oracle_nl, float(truep['D'][0, 0]))
        d_e4 = float(truep['D'][0, 0])
    a_e4 = float(model_e4['A'][0, 0])
    q_e4 = float(model_e4['Q'][0, 0])
    Te4 = transition_matrix(a_e4, d_e4, q_e4, z, dz)
    nll_e4_grid = score_grid_exact(Yfit, Yev, model_e4, DT, z, dz, Te4, 'grid')
    nll_e4_lap = score_grid_exact(Yfit, Yev, model_e4, DT, z, dz, Te4, 'laplace')
    out['e4_oracle_noise_floor'] = {
        'model': 'LIN-oracle' if not nonlinear else 'NL-oracle',
        'nll_grid': nll_e4_grid, 'nll_laplace': nll_e4_lap,
        'diff_grid_minus_laplace': nll_e4_grid - nll_e4_lap,
    }
    out['timing']['oracle_seconds'] = time.time() - t0

    # ---------- matched-PEM-alpha-free tier ----------
    ll_tab, prior = _grid_prep(linp, Yfit, DT, z, dz)
    pem = {}
    e3 = {}
    norm_checks = {}
    finite_flags = []
    t_fit_lap = t_fit_grid = t_score = 0.0
    for ridge in ridges:
        rkey = str(float(ridge))
        t0 = time.time()
        res_lap = fit_pem_lap_ad(linp, Yfit, DT, float(ridge))
        res_lap_res = fit_pem_lap_ad_restricted(linp, Yfit, DT)
        t_fit_lap += time.time() - t0

        t0 = time.time()
        res_grid = fit_pem_grid_ad(linp, Yfit, DT, float(ridge), z, dz,
                                   ll_tab=ll_tab, prior=prior)
        res_grid_res = fit_pem_grid_ad_restricted(linp, Yfit, DT, z, dz,
                                                  ll_tab=ll_tab, prior=prior)
        t_fit_grid += time.time() - t0

        # normalization diagnostics for grid machine models
        nc_full = check_norm_errors(Yfit, Yev, with_ad(linp, res_grid['a_total'], res_grid['d']),
                                    DT, z, dz, ll_tab=ll_tab, prior=prior)
        nc_res = check_norm_errors(Yfit, Yev, with_ad(linp, res_grid_res['a_total'], 0.0),
                                   DT, z, dz, ll_tab=ll_tab, prior=prior)
        nc_lap_full = check_norm_errors(Yfit, Yev, with_ad(linp, res_lap['a_total'], res_lap['d']),
                                        DT, z, dz, ll_tab=ll_tab, prior=prior, do_filter_exact=False)
        nc_lap_res = check_norm_errors(Yfit, Yev, with_ad(linp, res_lap_res['a_total'], 0.0),
                                       DT, z, dz, ll_tab=ll_tab, prior=prior, do_filter_exact=False)
        nc = {'grid_full': nc_full, 'grid_restricted': nc_res,
              'laplace_full_transition': nc_lap_full, 'laplace_restricted_transition': nc_lap_res,
              'pass': bool(nc_full['pass'] and nc_res['pass'])}
        norm_checks[rkey] = nc
        if not nc['pass']:
            raise RuntimeError(f"GATE_C_FAILED seed={seed} truth={truth} ridge={ridge}: {nc}")

        pem[rkey] = {}
        e3.setdefault(rkey, {})
        for inference in ('laplace', 'grid'):
            fit_full = res_lap if inference == 'laplace' else res_grid
            fit_res = res_lap_res if inference == 'laplace' else res_grid_res
            t0 = time.time()
            nl_params = with_ad(linp, fit_full['a_total'], fit_full['d'])
            lin_params = lin_of(with_ad(linp, fit_res['a_total'], 0.0))
            sc = score_pair(Yfit, Yev, nl_params, lin_params, DT, z, dz, inference)
            sc_mc = score_pair_mc(Yfit, Yev, nl_params, lin_params) if do_mc else None
            t_score += time.time() - t0
            e3_full = operator_error_alpha(truep, fit_full['a_total'], fit_full['d'], z, dz)
            e3_res = operator_error_alpha(truep, fit_res['a_total'], 0.0, z, dz)
            e3[rkey][inference] = {'full': e3_full, 'restricted': e3_res}
            pem[rkey][inference] = {
                'fit': fit_full,
                'restricted_fit': fit_res,
                'scoring_grid_exact': sc,
                'scoring_mc_reference': sc_mc,
                'e3_operator_error_full': e3_full,
                'e3_operator_error_restricted': e3_res,
            }
            finite_flags.extend([np.isfinite(sc['nll_nl']), np.isfinite(sc['nll_lin']),
                                 np.isfinite(sc['delta'])])
            if sc_mc is not None:
                finite_flags.extend([np.isfinite(sc_mc['nll_nl']),
                                     np.isfinite(sc_mc['nll_lin']),
                                     np.isfinite(sc_mc['delta'])])
    finite_flags.extend([np.isfinite(oracle['laplace']['delta']), np.isfinite(oracle['grid']['delta']),
                         np.isfinite(oracle_mc['delta']),
                         np.isfinite(out['e4_oracle_noise_floor']['diff_grid_minus_laplace'])])
    finite_ok = bool(all(finite_flags))
    if not finite_ok:
        raise RuntimeError(f"NONFINITE_SCORE seed={seed} truth={truth}")
    out['pem'] = pem
    out['e3_operator_error'] = e3
    out['norm_checks'] = norm_checks
    out['finite_check_pass'] = finite_ok
    out['timing'].update({'fit_laplace_seconds': t_fit_lap, 'fit_grid_seconds': t_fit_grid,
                          'scoring_seconds': t_score})
    out['cell_seconds'] = time.time() - tcell0

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    outp = outdir / f"cell_s{seed}_{truth}.json"
    outp.write_text(json.dumps(out, indent=1) + "\n")
    print('wrote', outp, f'({out["cell_seconds"]:.1f}s)', flush=True)
    return out


# ----------------------------- gates CLI -----------------------------

def run_gate_b(out_json):
    t0 = time.time()
    rows = []
    ok = True
    for seed in [101, 202, 303, 404, 505]:
        for nonlinear in (False, True):
            truth = 'nonlinear' if nonlinear else 'linear'
            truep, Y, zt, regime, Yfit, Yev, z, dz = make_panel(seed, nonlinear)
            linp = fit_linear_base_k1(Yfit)
            r = verify_panel_against_archive(seed, nonlinear, truep, regime, Yfit, Yev, linp)
            r['seed'] = seed
            r['truth'] = truth
            rows.append(r)
            ok = ok and r['pass']
            print(seed, truth, 'PASS' if r['pass'] else 'FAIL',
                  'yfit', r['yfit_sha256'][:16], 'yev', r['yev_sha256'][:16],
                  'tp_diff', r['truth_params_max_abs_diff'],
                  'lf_diff', r['linfit_max_abs_diff'], flush=True)
    res = {'schema': 'magi_hg.m6_3_alpha_free.gate_b.v1',
           'protocol_sha256': PROTOCOL_SHA256,
           'gate': 'b_bitwise_panel_reuse',
           'pass': bool(ok), 'cells': rows, 'seconds': time.time() - t0}
    outp = Path(out_json)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1) + "\n")
    print('GATE_B_PASS =', ok, '->', outp)
    if not ok:
        raise SystemExit(2)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'cell'
    if cmd == 'gate-b':
        out_json = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / 'results/magi_hg/m6_3_alpha_free_gate_b.json')
        run_gate_b(out_json)
        return
    if cmd == 'cell':
        seed = int(sys.argv[2])
        nonlinear = sys.argv[3] == 'nonlinear'
        outdir = sys.argv[4]
        ridges = RIDGES
        if '--ridges' in sys.argv:
            val = sys.argv[sys.argv.index('--ridges') + 1]
            ridges = tuple(float(v) for v in val.split(','))
        run_cell_af(seed, nonlinear, outdir, ridges=ridges)
        return
    raise SystemExit(f'unknown cmd {cmd}')


if __name__ == '__main__':
    main()
