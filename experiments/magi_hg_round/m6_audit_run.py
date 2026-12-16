"""M6 specificity audit runner (protocol v1, results/magi_hg/m6_audit_v1_protocol.json).

Pure-simulation k=1 audit: is the M6-2/M6-3 phantom nonlinear advantage
inference-induced (Laplace) or model-class-intrinsic (survives exact grid
Bayesian inference)?

Cell structure per (seed, truth):
  truth family  : z' = a z + d tanh(z) + eps, scalar; regime rejection per protocol
  tiers         : oracle (params = truth; LIN comparator = truth with d = 0) and
                  matched-PEM (linear base fit -> ridge PEM fit of scalar d,
                  separately per inference machine; LIN comparator = linear base fit)
  inference     : laplace (m6_pem.filter_history_nl as-is) vs grid (exact Bayesian)
  integration   : PRIMARY both arms scored with exact grid rollout (inference-only
                  attribution); SECONDARY MC reference replicating the M6-3
                  production configuration via m6_3_pem.gate_scoring

CLI:
  python -m experiments.magi_hg_round.m6_audit_run cell <seed> <linear|nonlinear> <outdir>
  python -m experiments.magi_hg_round.m6_audit_run density <outdir>   # G2 M=481 substudy, seed 101 linear
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from . import m6_pem, m6_plds as lin, m6_nlplds as nlsim, m6_3_pem
from .m6_audit_grid import (make_grid, transition_matrix, filter_exact,
                            predictive_count_pmf_exact, pem_predll_grid)

# frozen protocol pins
T_SIM = 2600
FIT_SPLIT = 2200
N_SIM = 20
DT = 0.05
HORIZON_BINS = 20
N_ORIGINS = 9
ORIGIN_SPACING_BINS = 40
N_GRID_MAX = 200
GRID_ZMAX = 6.0
GRID_M = 241
RIDGES = (1.0, 10.0, 100.0)
SIM_SEED_LINFIT = 20261216
VAR_FLOOR = 1e-6


# truth family pins (protocol v2, pilot-calibrated pre-scoring amendment)
TRUTH_A_LO, TRUTH_A_HI = 0.93, 0.97
TRUTH_Q = 0.15
TRUTH_C_SCALE = 1.0
REGIME_ZMAX_LO, REGIME_ZMAX_HI = 3.0, 6.0
REGIME_YMAX_LO, REGIME_YMAX_HI = 8, 150


def make_truth_k1(rng, nonlinear):
    """Scalar truth family per protocol v2 (pilot-calibrated).

    The v1 family (a in [0.80,0.93], Q=0.06, C-scale 0.5) was infeasible at k=1:
    stationary zstd ~ 0.5 makes the frozen regime window zmax in [3,6] a >= 5.8-sigma
    event (acceptance rate 0/20 in machine-development pilot) — the k=4 archive's
    excitation statistics are dimensional (max over 4 components) and cannot be
    reproduced by a scalar chain at those parameter scales.  Pilot calibration
    (seeds 11/22/33/44, machine-development artifacts, never part of any chain)
    selected the F7 family: dimensionless excitation matching (C scaled by the
    k=4 multi-component excitation), near-critical a range restoring the
    cohort-like latent persistence, and Q restoring the stationary variance.
    """
    a = float(rng.uniform(TRUTH_A_LO, TRUTH_A_HI))
    d = 0.0
    if nonlinear:
        d = float(rng.uniform(0.15, 0.30) * (1.0 if rng.random() < 0.5 else -1.0))
    C = TRUTH_C_SCALE * rng.standard_normal((N_SIM, 1))
    b = -1.3 + 0.3 * rng.standard_normal(N_SIM)
    return {'A': np.array([[a]]), 'D': np.array([[d]]), 'Q': np.array([[TRUTH_Q]]),
            'C': C, 'b': b, 'mu0': np.zeros(1), 'V0': 0.1 * np.eye(1)}


def simulate_regime_checked_k1(rng, nonlinear):
    """Draw truth + simulate with protocol regime rejection (scalar version)."""
    n_draws = 0
    while True:
        n_draws += 1
        truep = make_truth_k1(rng, nonlinear)
        Y, zt = nlsim.simulate_counts_nl(truep, T_SIM, DT, rng, arm='poisson')
        zmax = float(np.abs(zt).max())
        ymax = int(Y.max())
        if (REGIME_ZMAX_LO <= zmax <= REGIME_ZMAX_HI
                and REGIME_YMAX_LO <= ymax <= REGIME_YMAX_HI):
            return truep, Y, zt, {'zmax': zmax, 'ymax': ymax, 'n_draws': n_draws}


def fit_linear_base_k1(Yfit):
    res = lin.fit_plds(Yfit, 1, DT, 'poisson',
                       cfg={'max_iterations': 50, 'rel_tol': 1e-5},
                       rng_init=np.random.default_rng(SIM_SEED_LINFIT))
    return {kk: np.asarray(vv, np.float64) for kk, vv in res.params.items()}


def fit_pem_grid(base_params, Yfit, dt, ridge, z, dz, maxiter=200):
    """L-BFGS-B fit of scalar d on the exact-grid PEM predictive likelihood."""
    from scipy.optimize import minimize
    from .m6_audit_grid import emission_loglik, mu0_scalar, v0_scalar
    ll_tab = np.ascontiguousarray(emission_loglik(Yfit, base_params['C'], base_params['b'], dt, z))
    mu0 = mu0_scalar(base_params['mu0'])
    V0 = v0_scalar(base_params['V0'])
    prior = np.exp(-0.5 * (z - mu0) ** 2 / V0) / np.sqrt(2 * np.pi * V0) * dz
    prior = np.ascontiguousarray(prior / prior.sum())

    def fun(x):
        return pem_predll_grid(float(x[0]), base_params, Yfit, dt, z, dz, ridge,
                               ll_tab=ll_tab, prior=prior)

    t0 = time.time()
    res = minimize(fun, np.zeros(1), method='L-BFGS-B',
                   options={'maxiter': int(maxiter), 'ftol': 1e-9, 'gtol': 1e-5,
                            'maxfun': int(30 * maxiter), 'eps': 1e-6})
    return {'d': float(res.x[0]), 'negobjective': float(res.fun),
            'nfev': int(res.nfev), 'nit': int(res.nit),
            'converged': bool(res.status == 0), 'message': str(res.message),
            'fit_seconds': time.time() - t0}


def moment_match_post(m_scalar, v_scalar, z, dz):
    v = max(float(v_scalar), VAR_FLOOR)
    w = np.exp(-0.5 * (z - float(m_scalar)) ** 2 / v) * dz
    s = w.sum()
    if s <= 0:
        return np.full(z.shape[0], 1.0 / z.shape[0])
    return w / s


def score_grid_exact(Yfit, Yev, params, dt, z, dz, Tmat, inference,
                     n_origins=N_ORIGINS, horizon=HORIZON_BINS,
                     n_grid_max=N_GRID_MAX, spacing=ORIGIN_SPACING_BINS):
    """Score one model with exact-grid rollout integration.

    inference='grid': exact Bayesian filter posteriors at origins.
    inference='laplace': causal Laplace filter (m6_pem for NL / linear machine
    for LIN), posterior moment-matched onto the grid at each origin.
    Rollout is identical either way: inference-only attribution.
    """
    Tfit = Yfit.shape[0]
    n = Yev.shape[1]
    max_r0 = min(spacing * (n_origins - 1), Yev.shape[0] - horizon)
    hist = np.vstack([Yfit, Yev[:max_r0]]).astype(np.float64)
    if inference == 'grid':
        _, _, posts = filter_exact(hist, Tmat, params['C'], params['b'], dt, z, dz,
                                   params['mu0'], params['V0'])
    else:
        if 'D' in params:
            out = m6_pem.filter_history_nl(hist, params, dt, return_series=True)
            sm, sP = out[2], out[3]
        else:
            _, _, sm, sP = lin._filter_history(hist, params, 'poisson', dt,
                                               return_series=True)
    nll = np.zeros(n)
    n_used = 0
    for oi in range(n_origins):
        r0 = oi * spacing
        if r0 + horizon > Yev.shape[0]:
            break
        n_used += 1
        state_idx = Tfit + r0 - 1
        if inference == 'grid':
            post = posts[state_idx]
        else:
            post = moment_match_post(sm[state_idx][0], sP[state_idx][0, 0], z, dz)
        pmf_seq = predictive_count_pmf_exact(post, Tmat, params['C'], params['b'],
                                             dt, z, dz, horizon, n_grid_max)
        for bb in range(horizon):
            obs = Yev[r0 + bb]
            capped = np.minimum(obs, n_grid_max).astype(np.int64)
            nll += -np.log(np.maximum(pmf_seq[bb][np.arange(n), capped], 1e-300))
    return float(nll.sum() / (n * horizon * max(n_used, 1)))


def stationary_measure(Tmat):
    """Stationary distribution of the grid chain: left eigenvector for eigenvalue 1."""
    w, v = np.linalg.eig(Tmat.T)
    idx = int(np.argmax(w.real))
    pi = np.abs(v[:, idx].real)
    s = pi.sum()
    return pi / s if s > 0 else np.full(Tmat.shape[0], 1.0 / Tmat.shape[0])


def operator_error(truep, a_hat, d_hat, z, dz):
    """E3: stationary-measure-weighted MSE of (f_hat - f_true), sign-aligned.

    Gauge: scalar sign s in {+1,-1} of f_hat chosen to maximize correlation with
    f_true under the true stationary measure (both operators are odd functions;
    the measure is symmetric). Standardized by the stationary variance of z.
    Returns components for separate reading of a- and d-recovery.
    """
    a_t = float(truep['A'][0, 0])
    d_t = float(truep['D'][0, 0])
    q_t = float(truep['Q'][0, 0])
    Ttrue = transition_matrix(a_t, d_t, q_t, z, dz)
    pi = stationary_measure(Ttrue)
    f_t = a_t * z + d_t * np.tanh(z)
    f_h = float(a_hat) * z + float(d_hat) * np.tanh(z)
    inner = float((pi * f_h * f_t).sum())
    s = 1.0 if inner >= 0 else -1.0
    diff = s * f_h - f_t
    wmse = float((pi * diff ** 2).sum())
    zvar = float((pi * z ** 2).sum() - (pi * z).sum() ** 2)
    return {'wmse': wmse, 'wmse_standardized': wmse / max(zvar, 1e-12),
            'sign_flip': bool(s < 0), 'a_hat': float(a_hat), 'd_hat': float(d_hat),
            'a_true': a_t, 'd_true': d_t,
            'a_err': float(a_hat) - a_t, 'd_err': float(d_hat) - d_t,
            'stationary_zvar': zvar}


def with_d(base_params, d):
    p = dict(base_params)
    p['D'] = np.array([[float(d)]])
    return p


def lin_of(base_params):
    return {kk: vv for kk, vv in base_params.items() if kk != 'D'}


def score_pair(Yfit, Yev, nl_params, lin_params, dt, z, dz, inference):
    """NL and LIN NLL under exact-grid integration for one inference machine."""
    a_nl = float(nl_params['A'][0, 0])
    d_nl = float(nl_params['D'][0, 0])
    q_nl = float(nl_params['Q'][0, 0])
    Tnl = transition_matrix(a_nl, d_nl, q_nl, z, dz)
    a_ln = float(lin_params['A'][0, 0])
    q_ln = float(lin_params['Q'][0, 0])
    Tln = transition_matrix(a_ln, 0.0, q_ln, z, dz)
    nll_nl = score_grid_exact(Yfit, Yev, nl_params, dt, z, dz, Tnl, inference)
    nll_lin = score_grid_exact(Yfit, Yev, lin_params, dt, z, dz, Tln, inference)
    return {'nll_nl': nll_nl, 'nll_lin': nll_lin, 'delta': nll_nl - nll_lin}


def score_pair_mc(Yfit, Yev, nl_params, lin_params):
    """Secondary reference: M6-3 production configuration (Laplace/MC rollouts)."""
    nll_nl = m6_3_pem.gate_scoring(Yfit, Yev, nl_params, DT)
    nll_lin = m6_3_pem.gate_scoring(Yfit, Yev, lin_params, DT)
    return {'nll_nl': nll_nl, 'nll_lin': nll_lin, 'delta': nll_nl - nll_lin}


def run_cell(seed, nonlinear, outdir):
    tcell0 = time.time()
    truth = 'nonlinear' if nonlinear else 'linear'
    rng = np.random.default_rng(seed)
    truep, Y, zt, regime = simulate_regime_checked_k1(rng, nonlinear)
    # counts stay integer-typed as produced by the simulator (production dtype):
    # frozen m6_3_pem.gate_scoring indexes pmf tables with them directly
    Yfit = np.ascontiguousarray(Y[:FIT_SPLIT])
    Yev = np.ascontiguousarray(Y[FIT_SPLIT:])
    z, dz = make_grid(GRID_ZMAX, GRID_M)

    out = {'seed': int(seed), 'truth': truth, 'regime': regime,
           'protocol_sha256': '1650352006351795cf432727624ce596a32310e46b13f3d378dd3d638754ef38',
           'truth_params': {'a': float(truep['A'][0, 0]), 'd': float(truep['D'][0, 0]),
                            'Q': float(truep['Q'][0, 0]),
                            'C': truep['C'].reshape(-1).tolist(),
                            'b': truep['b'].reshape(-1).tolist()}}

    # ---------- oracle tier ----------
    oracle_nl = truep if nonlinear else truep  # linear truth: d already 0
    oracle_lin = dict(truep)
    oracle_lin['D'] = np.array([[0.0]])
    oracle_lin_nopd = lin_of(oracle_lin)
    oracle = {}
    for inference in ('laplace', 'grid'):
        # NL-oracle scoring (for linear truth NL==LIN models; still scored once)
        key_nl = dict(oracle_nl) if 'D' in oracle_nl else with_d(oracle_nl, 0.0)
        if not nonlinear:
            key_nl = with_d(oracle_lin, 0.0)
        sc = score_pair(Yfit, Yev, key_nl, oracle_lin_nopd, DT, z, dz, inference)
        oracle[inference] = sc
    oracle_mc = score_pair_mc(Yfit, Yev, with_d(oracle_lin, float(truep['D'][0, 0])), oracle_lin_nopd)
    out['oracle'] = {'grid_exact': oracle, 'mc_reference': oracle_mc}

    # E4 oracle noise floor: same model, laplace-filter vs grid-filter scoring diff
    # (linear truth: LIN-oracle model; nonlinear truth: NL-oracle model)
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
    e4 = {'model': 'LIN-oracle' if not nonlinear else 'NL-oracle',
          'nll_grid': nll_e4_grid, 'nll_laplace': nll_e4_lap,
          'diff_grid_minus_laplace': nll_e4_grid - nll_e4_lap}
    out['e4_oracle_noise_floor'] = e4

    # ---------- matched-PEM tier ----------
    linp = fit_linear_base_k1(Yfit)
    out['linfit'] = {'a': float(linp['A'][0, 0]), 'Q': float(linp['Q'][0, 0]),
                     'C': linp['C'].reshape(-1).tolist(),
                     'b': linp['b'].reshape(-1).tolist()}
    linp_nopd = lin_of(linp)
    pem = {}
    e3 = {}
    for ridge in RIDGES:
        rkey = str(ridge)
        pem[rkey] = {}
        # laplace PEM fit (production path as-is)
        res_lap = m6_pem.fit_pem_nl(linp, Yfit, DT, ridge)
        d_lap = float(res_lap['D'][0, 0])
        pem[rkey]['laplace'] = {'d': d_lap,
                                'pem_loglik': res_lap['pem_loglik'],
                                'converged': res_lap['converged'], 'nit': res_lap['nit'],
                                'nfev': res_lap['nfev'], 'message': res_lap['message']}
        # grid PEM fit
        res_grid = fit_pem_grid(linp, Yfit, DT, ridge, z, dz)
        d_grid = float(res_grid['d'])
        pem[rkey]['grid'] = {kk: res_grid[kk] for kk in
                             ('d', 'converged', 'nit', 'nfev', 'message', 'fit_seconds')}
        # scoring per inference machine, exact-grid integration
        for inference, d_hat in (('laplace', d_lap), ('grid', d_grid)):
            nl_params = with_d(linp, d_hat)
            sc = score_pair(Yfit, Yev, nl_params, linp_nopd, DT, z, dz, inference)
            pem[rkey][inference]['scoring_grid_exact'] = sc
            # secondary MC reference (production configuration); differs per
            # inference label through that arm's own fitted d
            pem[rkey][inference]['scoring_mc_reference'] = score_pair_mc(
                Yfit, Yev, nl_params, linp_nopd)
            # E3 operator error
            e3.setdefault(rkey, {})[inference] = operator_error(
                truep, float(linp['A'][0, 0]), d_hat, z, dz)
    out['pem'] = pem
    out['e3_operator_error'] = e3
    out['cell_seconds'] = time.time() - tcell0

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    outp = outdir / f"cell_s{seed}_{truth}.json"
    outp.write_text(json.dumps(out, indent=1) + "\n")
    print('wrote', outp, flush=True)
    return out


def run_density_substudy(outdir):
    """G2: grid-density sensitivity, seed 101 linear truth, matched-PEM ridge=10,
    M=481 vs M=241. Rebuilds the identical panel (same rng stream)."""
    seed = 101
    rng = np.random.default_rng(seed)
    truep, Y, zt, regime = simulate_regime_checked_k1(rng, False)
    # counts stay integer-typed as produced by the simulator (production dtype):
    # frozen m6_3_pem.gate_scoring indexes pmf tables with them directly
    Yfit = np.ascontiguousarray(Y[:FIT_SPLIT])
    Yev = np.ascontiguousarray(Y[FIT_SPLIT:])
    linp = fit_linear_base_k1(Yfit)
    linp_nopd = lin_of(linp)
    res = {}
    for M in (GRID_M, 481):
        z, dz = make_grid(GRID_ZMAX, M)
        fit = fit_pem_grid(linp, Yfit, DT, 10.0, z, dz)
        nl_params = with_d(linp, fit['d'])
        sc = score_pair(Yfit, Yev, nl_params, linp_nopd, DT, z, dz, 'grid')
        res[str(M)] = {'d': fit['d'], 'scoring': sc, 'converged': fit['converged']}
    res['delta_shift'] = res['481']['scoring']['delta'] - res[str(GRID_M)]['scoring']['delta']
    res['protocol_sha256'] = '1650352006351795cf432727624ce596a32310e46b13f3d378dd3d638754ef38'
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    outp = outdir / 'density_g2_s101_linear.json'
    outp.write_text(json.dumps(res, indent=1) + "\n")
    print('wrote', outp, flush=True)
    return res


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'cell'
    if cmd == 'cell':
        seed = int(sys.argv[2])
        nonlinear = sys.argv[3] == 'nonlinear'
        run_cell(seed, nonlinear, sys.argv[4])
    elif cmd == 'density':
        run_density_substudy(sys.argv[2])
    else:
        raise SystemExit(f'unknown cmd {cmd}')
