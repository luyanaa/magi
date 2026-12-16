"""Execution-before timing for the M6-3 alpha-free audit (design §8).

Measures seed 101 linear truth ridge=10 both machines: full alpha-free fit,
restricted d=0 fit, dual starts, scoring, normalization check; separates numba
first-compile from steady state; extrapolates full-run CPU and applies the
pre-frozen load-shed rule (>90 min CPU -> plan A ridge (1,10); if still over ->
stack plan B seeds [101,202,303]). Writes results/magi_hg/m6_3_alpha_free_timing.json.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from experiments.magi_hg_round import m6_audit_run_af as af
from experiments.magi_hg_round.m6_audit_run import (DT, GRID_ZMAX, GRID_M, RIDGES,
                                                    score_pair, score_pair_mc,
                                                    with_d, lin_of, make_grid,
                                                    score_grid_exact)
from experiments.magi_hg_round.m6_audit_grid import transition_matrix
from experiments.magi_hg_round.m6_pem_fast_ad import pem_predll_fast_ad

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/magi_hg/m6_3_alpha_free_timing.json"


def main():
    t_all = time.time()
    seed, nonlinear, ridge = 101, False, 10.0
    t0 = time.time()
    truep, Y, zt, regime, Yfit, Yev, z, dz = af.make_panel(seed, nonlinear)
    t_panel = time.time() - t0

    t0 = time.time()
    linp = af.fit_linear_base_k1(Yfit)
    t_linfit = time.time() - t0
    gate_b = af.verify_panel_against_archive(seed, nonlinear, truep, regime, Yfit, Yev, linp)
    if not gate_b['pass']:
        raise RuntimeError('gate b failed in timing cell')

    # numba first-compile vs steady (single objective evaluation)
    t0 = time.time()
    v1 = pem_predll_fast_ad(linp['A'][0, 0], 0.0, linp, Yfit, DT, (1, 1))
    t_numba_first_call = time.time() - t0
    t0 = time.time()
    v2 = pem_predll_fast_ad(linp['A'][0, 0], 0.05, linp, Yfit, DT, (1, 1))
    t_numba_steady_call = time.time() - t0

    # oracle tier
    t0 = time.time()
    oracle_lin = dict(truep)
    oracle_lin['D'] = np.array([[0.0]])
    oracle_lin_nopd = lin_of(oracle_lin)
    oracle = {}
    for inference in ('laplace', 'grid'):
        sc = score_pair(Yfit, Yev, with_d(oracle_lin, 0.0), oracle_lin_nopd, DT, z, dz, inference)
        oracle[inference] = sc
    oracle_mc = score_pair_mc(Yfit, Yev, with_d(oracle_lin, 0.0), oracle_lin_nopd)
    a_e4 = float(oracle_lin_nopd['A'][0, 0])
    Te4 = transition_matrix(a_e4, 0.0, float(oracle_lin_nopd['Q'][0, 0]), z, dz)
    nll_e4_grid = score_grid_exact(Yfit, Yev, oracle_lin_nopd, DT, z, dz, Te4, 'grid')
    nll_e4_lap = score_grid_exact(Yfit, Yev, oracle_lin_nopd, DT, z, dz, Te4, 'laplace')
    t_oracle = time.time() - t0

    ll_tab, prior = af._grid_prep(linp, Yfit, DT, z, dz)

    # laplace fits
    t0 = time.time()
    rl_full = af.fit_pem_lap_ad(linp, Yfit, DT, ridge)
    t_lap_full = time.time() - t0
    t0 = time.time()
    rl_res = af.fit_pem_lap_ad_restricted(linp, Yfit, DT)
    t_lap_res = time.time() - t0

    # grid fits
    t0 = time.time()
    rg_full = af.fit_pem_grid_ad(linp, Yfit, DT, ridge, z, dz, ll_tab=ll_tab, prior=prior)
    t_grid_full = time.time() - t0
    t0 = time.time()
    rg_res = af.fit_pem_grid_ad_restricted(linp, Yfit, DT, z, dz, ll_tab=ll_tab, prior=prior)
    t_grid_res = time.time() - t0

    # normalization checks
    t0 = time.time()
    nc_full = af.check_norm_errors(Yfit, Yev, af.with_ad(linp, rg_full['a_total'], rg_full['d']),
                                   DT, z, dz, ll_tab=ll_tab, prior=prior)
    nc_res = af.check_norm_errors(Yfit, Yev, af.with_ad(linp, rg_res['a_total'], 0.0),
                                  DT, z, dz, ll_tab=ll_tab, prior=prior)
    t_norm = time.time() - t0

    # scoring per inference machine (grid-exact primary + MC secondary)
    scoring = {}
    t_score_total = 0.0
    for inference, fit_full, fit_res in (('laplace', rl_full, rl_res),
                                         ('grid', rg_full, rg_res)):
        t0 = time.time()
        nl_params = af.with_ad(linp, fit_full['a_total'], fit_full['d'])
        lin_params = lin_of(af.with_ad(linp, fit_res['a_total'], 0.0))
        sc = score_pair(Yfit, Yev, nl_params, lin_params, DT, z, dz, inference)
        sc_mc = score_pair_mc(Yfit, Yev, nl_params, lin_params)
        dt_sc = time.time() - t0
        t_score_total += dt_sc
        scoring[inference] = {'seconds': dt_sc, 'delta_grid_exact': sc['delta'],
                              'delta_mc_reference': sc_mc['delta']}

    per_ridge_seconds = (t_lap_full + t_lap_res + t_grid_full + t_grid_res
                         + t_norm + t_score_total)

    # extrapolation constants: 10 cells (5 seeds x 2 truths), 3 ridges
    n_cells, n_ridges = 10, len(RIDGES)
    full_cpu = n_cells * (t_panel + t_linfit + t_oracle) + n_cells * n_ridges * per_ridge_seconds
    threshold = 90.0 * 60.0
    triggered = bool(full_cpu > threshold)
    decision = 'none'
    plan_A_cpu = None
    plan_AB_cpu = None
    if triggered:
        plan_A_cpu = n_cells * (t_panel + t_linfit + t_oracle) + n_cells * 2 * per_ridge_seconds
        if plan_A_cpu <= threshold:
            decision = 'A'
        else:
            plan_AB_cpu = 6 * (t_panel + t_linfit + t_oracle) + 6 * 2 * per_ridge_seconds
            decision = 'AB'

    res = {
        'schema': 'magi_hg.m6_3_alpha_free.timing.v1',
        'protocol_sha256': af.PROTOCOL_SHA256,
        'timing_cell': {'seed': seed, 'truth': 'linear', 'ridge': ridge},
        'timings_seconds': {
            'panel': t_panel, 'linfit': t_linfit,
            'numba_first_call_compile_included': t_numba_first_call,
            'numba_steady_call': t_numba_steady_call,
            'oracle_tier': t_oracle,
            'laplace_full_fit': t_lap_full, 'laplace_restricted_fit': t_lap_res,
            'laplace_starts': rl_full['starts'],
            'grid_full_fit': t_grid_full, 'grid_restricted_fit': t_grid_res,
            'grid_starts': rg_full['starts'],
            'norm_check': t_norm, 'scoring_both_inferences': t_score_total,
            'per_ridge_seconds': per_ridge_seconds,
            'whole_timing_script_seconds': time.time() - t_all,
        },
        'cardinality': {'cells': n_cells, 'ridges_full': n_ridges,
                        'cell_ridges_full': n_cells * n_ridges},
        'extrapolated_full_cpu_seconds': full_cpu,
        'extrapolated_full_cpu_minutes': full_cpu / 60.0,
        'threshold_cpuminutes': 90.0,
        'load_shed_triggered': triggered,
        'plan_A_extrapolated_cpu_seconds': plan_A_cpu,
        'plan_AB_extrapolated_cpu_seconds': plan_AB_cpu,
        'decision': decision,
        'decision_rule': ('plan A ridge=(1,10); if A still > 90 min stack '
                          'plan B seeds=[101,202,303]'),
        'scoring_quick_values': scoring,
        'norm_check_pass': bool(nc_full['pass'] and nc_res['pass']),
        'norm_check_max_errors': {'grid_full': nc_full['max_error'],
                                  'grid_restricted': nc_res['max_error']},
        'gate_b_pass': gate_b['pass'],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in (
        'timings_seconds', 'extrapolated_full_cpu_seconds',
        'extrapolated_full_cpu_minutes', 'load_shed_triggered',
        'plan_A_extrapolated_cpu_seconds', 'plan_AB_extrapolated_cpu_seconds',
        'decision', 'norm_check_pass')}, indent=1))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
