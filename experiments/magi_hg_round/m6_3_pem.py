"""M6-3 PEM-route nonlinear latent dynamics runner (pre-protocol prototype harness).

Subcommands
-----------
gates        : S1 (power, nonlinear ground truth) + S2 (specificity, linear ground
               truth) simulation gates — small-scale replica of the v3 scoring
               pipeline, PEM fits on simulated panels.
bitexact     : D=0 bit-identity checks vs the linear machine on simulated data.
"""
import json
import sys
import time

import numpy as np

from . import m6_pem, m6_plds as lin, m6_nlplds as nlsim

SIM_SEED_TRUTH = 7
SIM_SEED_LINFIT = 20261216
GATE_SEED_BASE = 90601
T_SIM = 2600
FIT_SPLIT = 2200
K_SIM = 4
N_SIM = 20
DT = 0.05
HORIZON_BINS = 20
N_ORIGINS = 9
ORIGIN_SPACING_BINS = 40
N_GRID = 200
MC_DRAWS = 256


def make_truth(rng, nonlinear):
    """Simulation ground truth matched to the cohort's real posterior regime.

    The linear part is spectrally capped at 0.99: the machine caps fitted
    spectral radius at 0.995 and the cohort's fitted radii span 0.67-0.99
    (median ~0.96). Uncapped random draws give sr > 1 at some seeds
    (exploding latents, int32 count overflow), and even sr ~0.99 inflates
    stationary variance ~50x beyond the real posterior latent scales
    (std 0.7-0.9, |z|max 3.3). The cap 0.95 keeps the simulated regime
    inside the cohort's dominant range while remaining inactive for the
    pilot seeds (sr 0.925/0.948/0.944), preserving the pilot chain.
    """
    k, n = K_SIM, N_SIM
    A = np.diag([0.93, 0.90, 0.85, 0.8]) + 0.05 * rng.standard_normal((k, k))
    sr = float(np.abs(np.linalg.eigvals(A)).max())
    if sr > 0.95:
        A = A * (0.95 / sr)
    D = np.zeros((k, k))
    if nonlinear:
        D[0, 1] = 0.25
        D[2, 2] = -0.2
        D[1, 3] = 0.2
        D[3, 0] = 0.15
    Q = 0.06 * np.eye(k)
    C = 0.5 * rng.standard_normal((n, k))
    b = -1.3 + 0.3 * rng.standard_normal(n)
    return {'A': A, 'D': D, 'Q': Q, 'C': C, 'b': b,
            'mu0': np.zeros(k), 'V0': 0.1 * np.eye(k)}


def simulate_regime_checked(truep_maker_rng, nonlinear):
    """Draw ground truth + simulate with regime rejection.

    The gate measures whether PEM recovers predictive value of nonlinear
    dynamics in the regime the experiment cares about. Panels whose latent
    excursions never leave the near-linear zone (|z|max < 3: tanh curvature
    negligible at the frozen D magnitudes) or whose firing is too sparse to
    inform (ymax < 10) carry no power by construction — including them
    dilutes the gate with zero-information cells. Rejection criteria are
    fixed from the PILOT regime measurements (zmax 2.2-7.2 across pilot
    seeds; real posterior |z|max 3.3) BEFORE frozen-gate outcomes were
    examined for rep3/rep4, and documented in execution_revisions.
    """
    from . import m6_nlplds as nlsim
    rng = truep_maker_rng
    while True:
        truep = make_truth(rng, nonlinear)
        Y, zt = nlsim.simulate_counts_nl(truep, T_SIM, DT, rng, arm='poisson')
        zmax = float(np.abs(zt).max())
        ymax = int(Y.max())
        if 3.0 <= zmax <= 6.0 and ymax >= 10:
            return truep, Y, zt, {'zmax': zmax, 'ymax': ymax}


def gate_scoring(Yfit, Yev, params, dt, n_origins=N_ORIGINS, horizon=HORIZON_BINS,
                 n_grid=N_GRID, mc=MC_DRAWS, seedbase=GATE_SEED_BASE, spacing=ORIGIN_SPACING_BINS):
    """Small-scale replica of the frozen v3 causal scoring pipeline.

    One memoized strictly-causal filter pass over the longest history; at each
    origin the posterior state is the same bitwise object a fresh causal
    refiltering would produce (v3 memoization equivalence); open-loop rollout
    of horizon bins; per-bin predictive count NLL summed over all units,
    origins, horizon bins. Returns mean NLL per unit per bin.
    """
    Tfit = Yfit.shape[0]
    n = Yev.shape[1]
    max_r0 = min(spacing * (n_origins - 1), Yev.shape[0] - horizon)
    hist = np.vstack([Yfit, Yev[:max_r0]]).astype(np.float64)
    if 'D' in params:
        out = m6_pem.filter_history_nl(hist, params, dt, return_series=True)
        sm, sP = out[2], out[3]
    else:
        _, _, sm, sP = lin._filter_history(hist, params, 'poisson', dt, return_series=True)
    nll = np.zeros(n)
    n_orig_used = 0
    for oi in range(n_origins):
        r0 = oi * spacing
        if r0 + horizon > Yev.shape[0]:
            break
        n_orig_used += 1
        state_idx = Tfit + r0 - 1
        m0o, P0o = sm[state_idx], sP[state_idx]
        seed = int(seedbase) + oi * 7919
        if 'D' in params:
            pmf_seq = m6_pem.predictive_count_pmf_nl(params, m0o, P0o, horizon, n_grid, seed, mc, dt)
        else:
            pmf_seq = lin.predictive_count_pmf(
                {"params": params, "z_mean": m0o[None, :], "z_var": P0o[None, :, :],
                 "arm": 'poisson', "dt": dt},
                None, horizon, n_grid, seed, mc)
        for b in range(horizon):
            obs = Yev[r0 + b]
            capped = np.minimum(obs, n_grid)
            nll += -np.log(np.maximum(pmf_seq[b][np.arange(n), capped], 1e-300))
    return float(nll.sum() / (n * horizon * max(n_orig_used, 1)))


def fit_linear_base(Yfit, seed=SIM_SEED_LINFIT):
    res = lin.fit_plds(Yfit, K_SIM, DT, 'poisson',
                       cfg={'max_iterations': 50, 'rel_tol': 1e-5},
                       rng_init=np.random.default_rng(seed))
    return {kk: np.asarray(vv, np.float64) for kk, vv in res.params.items()}


def run_gate_cell(Yfit, Yev, linp, ridge_d):
    """One gate cell: PEM fit from the linear fit, then NL vs LIN held-out scoring."""
    t0 = time.time()
    res = m6_pem.fit_pem_nl(linp, Yfit, DT, ridge_d)
    fit_s = time.time() - t0
    pnlp = dict(linp)
    pnlp['D'] = res['D']
    nll_nl = gate_scoring(Yfit, Yev, pnlp, DT)
    nll_lin = gate_scoring(Yfit, Yev, linp, DT)
    return {'pem': {kk: res[kk] for kk in ('pem_loglik', 'negobjective', 'nfev', 'nit', 'converged', 'message')},
            'D': res['D'], 'fit_seconds': fit_s,
            'heldout_nll_nl': nll_nl, 'heldout_nll_lin': nll_lin,
            'delta_nl_minus_lin': nll_nl - nll_lin}


def cmd_bitexact():
    rng = np.random.default_rng(SIM_SEED_TRUTH)
    truep = make_truth(rng, nonlinear=False)
    Y, _ = nlsim.simulate_counts_nl(truep, 300, DT, rng, arm='poisson')
    linp = {kk: truep[kk].copy() for kk in ('A', 'Q', 'C', 'b', 'mu0', 'V0')}
    p0 = dict(linp)
    p0['D'] = np.zeros((K_SIM, K_SIM))
    m_nl, P_nl, sm_nl, sP_nl, pll = m6_pem.filter_history_nl(
        Y.astype(np.float64), p0, DT, return_series=True, return_pred_ll=True)
    m_l, P_l, sm_l, sP_l = lin._filter_history(Y.astype(np.float64), linp, 'poisson', DT, return_series=True)
    filt_exact = bool(np.array_equal(m_nl, m_l) and np.array_equal(P_nl, P_l)
                      and np.array_equal(sm_nl, sm_l) and np.array_equal(sP_nl, sP_l))
    seed = GATE_SEED_BASE
    pmf_lin = lin.predictive_count_pmf(
        {"params": linp, "z_mean": m_l[None, :], "z_var": P_l[None, :, :], "arm": 'poisson', "dt": DT},
        None, HORIZON_BINS, N_GRID, seed, MC_DRAWS)
    pmf_nl0 = m6_pem.predictive_count_pmf_nl(p0, m_l, P_l, HORIZON_BINS, N_GRID, seed, MC_DRAWS, DT)
    pmf_exact = bool(np.array_equal(pmf_lin, pmf_nl0))
    out = {'filter_bit_exact': filt_exact, 'pmf_bit_exact': pmf_exact}
    print(json.dumps(out))
    return out


def cmd_gates(ridges=(1.0, 10.0, 100.0), n_rep=3):
    report = {'S1_power': [], 'S2_specificity': [], 'config': {
        'T_sim': T_SIM, 'fit_split': FIT_SPLIT, 'k': K_SIM, 'n': N_SIM, 'dt': DT,
        'horizon_bins': HORIZON_BINS, 'n_origins': N_ORIGINS, 'spacing_bins': ORIGIN_SPACING_BINS,
        'n_grid': N_GRID, 'mc_draws': MC_DRAWS, 'seed_truth': SIM_SEED_TRUTH,
        'seed_linfit': SIM_SEED_LINFIT, 'ridges': list(ridges), 'n_rep': n_rep}}
    for rep in range(n_rep):
        for nonlinear, key in ((True, 'S1_power'), (False, 'S2_specificity')):
            rng = np.random.default_rng(SIM_SEED_TRUTH + rep * 1000)
            truep = make_truth(rng, nonlinear)
            Y, zt = nlsim.simulate_counts_nl(truep, T_SIM, DT, rng, arm='poisson')
            Yfit, Yev = Y[:FIT_SPLIT].astype(np.float64), Y[FIT_SPLIT:]
            linp = fit_linear_base(Yfit)
            for ridge_d in ridges:
                cell = run_gate_cell(Yfit, Yev, linp, ridge_d)
                entry = {'rep': rep, 'ridge_d': ridge_d,
                         'delta_nl_minus_lin': cell['delta_nl_minus_lin'],
                         'heldout_nll_nl': cell['heldout_nll_nl'],
                         'heldout_nll_lin': cell['heldout_nll_lin'],
                         'D_maxabs': float(np.abs(cell['D']).max()),
                         'D_meanabs': float(np.abs(cell['D']).mean()),
                         'fit_seconds': cell['fit_seconds'],
                         'nfev': cell['pem']['nfev'], 'nit': cell['pem']['nit'],
                         'converged': cell['pem']['converged']}
                if nonlinear:
                    entry['D_recovery_corr'] = float(np.corrcoef(cell['D'].flatten(), truep['D'].flatten())[0, 1])
                report[key].append(entry)
                print(f"[{key}] rep{rep} ridge{ridge_d:g}: dNL-LIN {entry['delta_nl_minus_lin']:+.4f} "
                      f"|D|max {entry['D_maxabs']:.3f} corr {entry.get('D_recovery_corr', float('nan')):.3f} "
                      f"({entry['fit_seconds']:.0f}s, nfev {entry['nfev']})", flush=True)
    return report


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'bitexact'
    if cmd == 'bitexact':
        cmd_bitexact()
    elif cmd == 'gates':
        rep = cmd_gates()
        outp = 'results/magi_hg/m6_3_pem_gate_pilot.json'
        with open(outp, 'w') as f:
            json.dump(rep, f, indent=1, default=float)
        print('wrote', outp)
