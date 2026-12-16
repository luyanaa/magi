"""M6 specificity audit aggregation: endpoints E1-E4, gates G0/G1/G2.

Reads cell JSONs from artifacts/magi_hg/m6_audit/cells/ and the density substudy,
writes results/magi_hg/m6_audit_v2_analysis.json. Pure read-only aggregation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
CELLS = ROOT / 'artifacts/magi_hg/m6_audit/cells'
OUT = ROOT / 'results/magi_hg/m6_audit_v2_analysis.json'
SEEDS = [101, 202, 303, 404, 505]
RIDGES = [1.0, 10.0, 100.0]
RIDGE_PRIMARY = '10.0'

G0_MEDIAN_THRESHOLD = -5e-4
G0_SEED_THRESHOLD = -2e-4
G0_MIN_SEEDS = 3
G1_THRESHOLD = 1e-4
G2_THRESHOLD = 1e-4
E1_VANISH_THRESHOLD = -2e-4
E1_SHRINK_FRAC = 0.8


def load_cells():
    cells = {}
    for seed in SEEDS:
        for truth in ('linear', 'nonlinear'):
            p = CELLS / f'cell_s{seed}_{truth}.json'
            if not p.exists():
                raise SystemExit(f'missing cell {p}')
            cells[(seed, truth)] = json.loads(p.read_text())
    return cells


def med(x):
    return float(np.median(np.asarray(x, dtype=float)))


def main():
    cells = load_cells()
    out = {'protocol_sha256': '1650352006351795cf432727624ce596a32310e46b13f3d378dd3d638754ef38',
           'seeds': SEEDS, 'ridges': RIDGES}

    # ---------- per-seed delta table (primary integration: grid-exact) ----------
    table = {}
    for ridge in RIDGES:
        rk = str(ridge)
        for truth in ('linear', 'nonlinear'):
            for inference in ('laplace', 'grid'):
                key = f'{truth}/pem/ridge{rk}/{inference}'
                table[key] = {}
                for seed in SEEDS:
                    c = cells[(seed, truth)]
                    sc = c['pem'][rk][inference]['scoring_grid_exact']
                    table[key][str(seed)] = {'delta': sc['delta'], 'nll_nl': sc['nll_nl'],
                                             'nll_lin': sc['nll_lin']}
    # oracle + mc-reference deltas
    for truth in ('linear', 'nonlinear'):
        for inference in ('laplace', 'grid'):
            key = f'{truth}/oracle/{inference}'
            table[key] = {str(s): {'delta': cells[(s, truth)]['oracle']['grid_exact'][inference]['delta']}
                          for s in SEEDS}
        table[f'{truth}/oracle/mc_reference'] = {
            str(s): {'delta': cells[(s, truth)]['oracle']['mc_reference']['delta']} for s in SEEDS}
        for ridge in RIDGES:
            rk = str(ridge)
            for inference in ('laplace', 'grid'):
                key = f'{truth}/pem/ridge{rk}/{inference}/mc_reference'
                table[key] = {str(s): {'delta': cells[(s, truth)]['pem'][rk][inference]
                                       ['scoring_mc_reference']['delta']} for s in SEEDS}
    out['delta_table'] = table

    def series(key):
        return np.array([table[key][str(s)]['delta'] for s in SEEDS])

    # ---------- G0 comparability gate ----------
    g0_series = series(f'linear/pem/ridge{RIDGE_PRIMARY}/laplace')
    g0_pass_count = int((g0_series < G0_SEED_THRESHOLD).sum())
    out['gate_G0'] = {
        'series': g0_series.tolist(), 'median': med(g0_series),
        'median_threshold': G0_MEDIAN_THRESHOLD, 'seed_threshold': G0_SEED_THRESHOLD,
        'seeds_below': g0_pass_count, 'required': G0_MIN_SEEDS,
        'pass': bool(med(g0_series) < G0_MEDIAN_THRESHOLD and g0_pass_count >= G0_MIN_SEEDS)}

    # ---------- G1 machine sanity ----------
    e4_linear = np.array([cells[(s, 'linear')]['e4_oracle_noise_floor']['diff_grid_minus_laplace']
                          for s in SEEDS])
    out['gate_G1'] = {
        'e4_linear_series': e4_linear.tolist(), 'median': med(e4_linear),
        'threshold': G1_THRESHOLD,
        'pass': bool(med(e4_linear) <= G1_THRESHOLD)}
    e4_nl = np.array([cells[(s, 'nonlinear')]['e4_oracle_noise_floor']['diff_grid_minus_laplace']
                      for s in SEEDS])
    out['e4_oracle_noise_floor'] = {
        'linear': {'series': e4_linear.tolist(), 'median': med(e4_linear)},
        'nonlinear': {'series': e4_nl.tolist(), 'median': med(e4_nl)}}

    # ---------- G2 grid density ----------
    dens_p = CELLS / 'density_g2_s101_linear.json'
    if dens_p.exists():
        dens = json.loads(dens_p.read_text())
        out['gate_G2'] = {'delta_shift_M481_minus_M241': dens['delta_shift'],
                          'threshold': G2_THRESHOLD,
                          'pass': bool(abs(dens['delta_shift']) < G2_THRESHOLD),
                          'detail': dens}
    else:
        out['gate_G2'] = {'pass': None, 'detail': 'density substudy not run'}

    # ---------- E1 primary phantom endpoint ----------
    e1 = {}
    for ridge in RIDGES:
        rk = str(ridge)
        lap = series(f'linear/pem/ridge{rk}/laplace')
        grd = series(f'linear/pem/ridge{rk}/grid')
        shrink = 1.0 - abs(med(grd)) / abs(med(lap)) if abs(med(lap)) > 0 else float('nan')
        e1[rk] = {
            'laplace': {'series': lap.tolist(), 'median': med(lap),
                        'n_negative': int((lap < 0).sum())},
            'grid': {'series': grd.tolist(), 'median': med(grd),
                     'n_negative': int((grd < 0).sum())},
            'shrinkage_fraction': float(shrink),
            'vanishes': bool(med(grd) >= E1_VANISH_THRESHOLD or shrink >= E1_SHRINK_FRAC)}
    e1['oracle_reference'] = {
        'laplace': med(series('linear/oracle/laplace')),
        'grid': med(series('linear/oracle/grid')),
        'mc_reference_laplace_pem': med(series(f'linear/pem/ridge{RIDGE_PRIMARY}/laplace/mc_reference'))}
    out['E1_phantom_linear_truth'] = e1

    # ---------- E2 power endpoint ----------
    e2 = {}
    for ridge in RIDGES:
        rk = str(ridge)
        lap = series(f'nonlinear/pem/ridge{rk}/laplace')
        grd = series(f'nonlinear/pem/ridge{rk}/grid')
        e2[rk] = {
            'laplace': {'series': lap.tolist(), 'median': med(lap),
                        'n_negative': int((lap < 0).sum())},
            'grid': {'series': grd.tolist(), 'median': med(grd),
                     'n_negative': int((grd < 0).sum())}}
    e2['oracle_reference'] = {
        'laplace': med(series('nonlinear/oracle/laplace')),
        'grid': med(series('nonlinear/oracle/grid'))}
    out['E2_power_nonlinear_truth'] = e2

    # ---------- E3 operator error ----------
    e3 = {}
    for ridge in RIDGES:
        rk = str(ridge)
        for truth in ('linear', 'nonlinear'):
            for inference in ('laplace', 'grid'):
                arr = [cells[(s, truth)]['e3_operator_error'][rk][inference] for s in SEEDS]
                e3[f'{truth}/{rk}/{inference}'] = {
                    'wmse_standardized_median': med([a['wmse_standardized'] for a in arr]),
                    'd_err_median': med([a['d_err'] for a in arr]),
                    'd_hat_series': [a['d_hat'] for a in arr],
                    'a_err_median': med([a['a_err'] for a in arr]),
                    'wmse_series': [a['wmse_standardized'] for a in arr]}
    out['E3_operator_error'] = e3

    # ---------- verdict ----------
    prim = e1[RIDGE_PRIMARY]
    phantom_removed = prim['vanishes']
    power_nl_grid = e2[RIDGE_PRIMARY]['grid']['median']
    power_nl_lap = e2[RIDGE_PRIMARY]['laplace']['median']
    # tiered power decomposition (documented interpretation note, 2026-12-16):
    # protocol decision_rule says "true advantage survives" without naming the tier.
    # the tiers were built exactly for this fork: oracle-tier nonlinear-truth power is the
    # clean inference-blindness test (parameters fixed at truth, isolating inference);
    # the matched-PEM tier confounds parameter identification with inference.
    oracle_power_lap = med([cells[(s, 'nonlinear')]['oracle']['grid_exact']['laplace']['delta'] for s in SEEDS])
    oracle_power_grid = med([cells[(s, 'nonlinear')]['oracle']['grid_exact']['grid']['delta'] for s in SEEDS])
    true_adv_survives_grid = oracle_power_grid < -2e-3
    pem_identification_broken = med([abs(cells[(s, 'nonlinear')]['pem'][str(RIDGE_PRIMARY)]['grid']['d'])
                                     for s in SEEDS]) < 0.3 * med([abs(cells[(s, 'nonlinear')]['truth_params']['d'])
                                                                   for s in SEEDS])
    if not out['gate_G0']['pass']:
        verdict = 'incommensurate-scale negative: laplace phantom did not reproduce at k=1'
    elif not out['gate_G1']['pass']:
        verdict = 'machine-suspect: G1 grid sanity failed, endpoints uninterpretable'
    elif phantom_removed and true_adv_survives_grid:
        verdict = 'inference-induced: phantom vanishes under exact inference while oracle-tier true advantage survives'
    elif phantom_removed and not true_adv_survives_grid:
        verdict = 'blindness-cost: exact inference removes phantom AND true advantage'
    else:
        verdict = 'model-class-intrinsic: phantom persists under exact inference'
    out['verdict'] = {
        'label': verdict,
        'tier_note': 'power read at oracle tier (parameters at truth) per the tiering rationale; '
                     'matched-PEM power reported separately',
        'e1_primary': {'laplace_median': prim['laplace']['median'],
                       'grid_median': prim['grid']['median'],
                       'shrinkage_fraction': prim['shrinkage_fraction'],
                       'vanishes': prim['vanishes']},
        'e2_primary': {'laplace_median': power_nl_lap, 'grid_median': power_nl_grid,
                       'oracle_laplace_median': oracle_power_lap, 'oracle_grid_median': oracle_power_grid},
        'pem_identification_broken': bool(pem_identification_broken),
        'consistency_note': 'all outcomes archived equally; scored=false; promotion=none'}

    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print('wrote', OUT)
    print('verdict:', verdict)
    print('G0 pass:', out['gate_G0']['pass'], 'median', out['gate_G0']['median'])
    print('G1 pass:', out['gate_G1']['pass'], 'median', out['gate_G1']['median'])
    print('E1 ridge10: laplace', prim['laplace']['median'], 'grid', prim['grid']['median'],
          'shrink', prim['shrinkage_fraction'])
    print('E2 ridge10: laplace', power_nl_lap, 'grid', power_nl_grid)


if __name__ == '__main__':
    sys.exit(main())
