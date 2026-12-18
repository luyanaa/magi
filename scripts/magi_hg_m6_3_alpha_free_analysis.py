"""Aggregate M6-3 alpha-free audit cells into endpoint analysis JSON.

Reads frozen protocol, timing, gate-b, per-cell JSONs and v2 d-only archive.
Writes results/magi_hg/m6_3_alpha_free_analysis.json.
All numbers reported; negative results archived equally; scored=false; promotion=none.
"""
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
CELLS_DIR = ROOT / "results/magi_hg/m6_3_alpha_free_cells"
OUT = ROOT / "results/magi_hg/m6_3_alpha_free_analysis.json"
PROTOCOL = ROOT / "results/magi_hg/m6_3_alpha_free_protocol.json"
TIMING = ROOT / "results/magi_hg/m6_3_alpha_free_timing.json"
GATE_B = ROOT / "results/magi_hg/m6_3_alpha_free_gate_b.json"
V2 = ROOT / "results/magi_hg/m6_audit_v2_analysis.json"

SEEDS = [101, 202, 303, 404, 505]
RIDGES = ['1.0', '10.0', '100.0']
INFERENCES = ['laplace', 'grid']


def med(xs):
    return float(np.median(np.asarray(xs, dtype=float)))


def series_stats(xs):
    xs = [float(x) for x in xs]
    return {'series': xs, 'median': float(np.median(xs)),
            'n_negative': int(sum(x < 0 for x in xs)),
            'n_positive': int(sum(x > 0 for x in xs)), 'n_seeds': len(xs)}


def load_cells():
    cells = {}
    for f in sorted(CELLS_DIR.glob('cell_s*_*.json')):
        c = json.loads(f.read_text())
        cells[(int(c['seed']), c['truth'])] = c
    return cells


def main():
    proto_bytes = PROTOCOL.read_bytes()
    proto_sha = hashlib.sha256(proto_bytes).hexdigest()
    proto = json.loads(proto_bytes.decode())
    timing = json.loads(TIMING.read_text())
    gate_b_file = json.loads(GATE_B.read_text())
    v2 = json.loads(V2.read_text())
    cells = load_cells()
    assert len(cells) == 10

    # gates
    gate_b_cells = []
    for seed in SEEDS:
        for truth in ('linear', 'nonlinear'):
            c = cells[(seed, truth)]
            ab = c['archive_bitwise_check']
            gate_b_cells.append({
                'seed': seed, 'truth': truth,
                'yfit_sha256': ab['yfit_sha256'], 'yev_sha256': ab['yev_sha256'],
                'truth_params_exact_match': ab['truth_params_exact_match'],
                'regime_exact_match': ab['regime_exact_match'],
                'linfit_exact_match': ab['linfit_exact_match'],
                'truth_params_max_abs_diff': ab['truth_params_max_abs_diff'],
                'linfit_max_abs_diff': ab['linfit_max_abs_diff'],
                'pass': ab['pass'],
            })
    gate_b_pass = bool(gate_b_file['pass']) and all(r['pass'] for r in gate_b_cells)

    norm_vals = []
    norm_pass = True
    for c in cells.values():
        for r in c['ridges']:
            rkey = str(float(r))
            nc = c['norm_checks'][rkey]
            norm_pass = norm_pass and bool(nc['pass'])
            for k in ('grid_full', 'grid_restricted', 'laplace_full_transition',
                      'laplace_restricted_transition'):
                if 'max_error' in nc[k]:
                    norm_vals.append(float(nc[k]['max_error']))
    gate_c_pass = bool(norm_pass and all(c['finite_check_pass'] for c in cells.values()))
    gate_c = {'pass': gate_c_pass, 'max_normalization_error': float(max(norm_vals)),
              'threshold': 1e-9,
              'all_nll_finite': bool(all(c['finite_check_pass'] for c in cells.values()))}

    # sanity (a): restricted d=0 alpha_hat on linear truth vs linp A
    sanity = {}
    for inf in INFERENCES:
        sanity[inf] = {}
        for r in RIDGES:
            a_res = [cells[(s, 'linear')]['pem'][r][inf]['restricted_fit']['a_total'] for s in SEEDS]
            diffs = [cells[(s, 'linear')]['pem'][r][inf]['restricted_fit']['a_total']
                     - cells[(s, 'linear')]['linfit']['a'] for s in SEEDS]
            sanity[inf][r] = {
                'a_restricted': series_stats(a_res),
                'diff_vs_linp_A': series_stats(diffs),
                'median_abs_diff_vs_linp_A': float(np.median(np.abs(diffs))),
            }

    # E1af / E2af
    v2_e1 = v2['E1_phantom_linear_truth']['10.0']
    v2_e2 = v2['E2_power_nonlinear_truth']['10.0']
    e1 = {}
    e2 = {}
    for r in RIDGES:
        e1[r] = {}
        e2[r] = {}
        for inf in INFERENCES:
            e1[r][inf] = series_stats(
                [cells[(s, 'linear')]['pem'][r][inf]['scoring_grid_exact']['delta'] for s in SEEDS])
            e2[r][inf] = series_stats(
                [cells[(s, 'nonlinear')]['pem'][r][inf]['scoring_grid_exact']['delta'] for s in SEEDS])

    # oracle reference medians
    oracle_ref = {}
    for truth in ('linear', 'nonlinear'):
        oracle_ref[truth] = {}
        for r in RIDGES:
            oracle_ref[truth][r] = {}
            for inf in INFERENCES:
                oracle_ref[truth][r][inf] = series_stats(
                    [cells[(s, truth)]['oracle']['grid_exact'][inf]['delta'] for s in SEEDS])

    # E1af pre-frozen verdict: criterion on phantom-showing arm (v2 archive: laplace)
    v2_laplace_med = float(v2_e1['laplace']['median'])
    af_laplace_med = e1['10.0']['laplace']['median']
    shrink_frac = 1.0 - abs(af_laplace_med) / abs(v2_laplace_med)
    sign_flip = bool(af_laplace_med > 0.0)
    phantom_vanishes = bool(shrink_frac >= 0.80 or sign_flip)
    e1_verdict = {
        'phantom_showing_arm_v2': 'laplace',
        'v2_archive_laplace_median_ridge10': v2_laplace_med,
        'v2_archive_grid_median_ridge10': float(v2_e1['grid']['median']),
        'alpha_free_laplace_median_ridge10': af_laplace_med,
        'alpha_free_grid_median_ridge10': e1['10.0']['grid']['median'],
        'laplace_shrinkage_fraction_vs_v2': float(shrink_frac),
        'laplace_sign_flipped_positive': sign_flip,
        'criterion': ('phantom-showing arm (v2: laplace): shrink >= 80% vs d-only archive '
                      'OR sign flips positive'),
        'phantom_vanishes': phantom_vanishes,
        'verdict': ('support: phantom driven by alpha-fixing compensation'
                    if phantom_vanishes else
                    'phantom persists: unrelated to alpha fixing; narrow to filter residual'),
        'grid_control_note': ('grid arm had no phantom in v2 archive (+4.8e-4) and is reported '
                              'as inference control layer, not subject to the shrinkage verdict; '
                              'alpha-free grid linear-truth median is %.6g (n_negative=%d/5)'
                              % (e1['10.0']['grid']['median'], e1['10.0']['grid']['n_negative'])),
    }

    # E2af survival (>=3/5 negative and median <= -2e-4)
    e2_surv = {}
    for inf in INFERENCES:
        st = e2['10.0'][inf]
        e2_surv[inf] = bool(st['median'] <= -2e-4 and st['n_negative'] >= 3)
    # power linkage per pre-frozen text
    v2_e2_lap_neg = int(v2_e2['laplace']['n_negative'])
    v2_e2_grid_neg = int(v2_e2['grid']['n_negative'])
    v2_surv_lap = bool(v2_e2['laplace']['median'] <= -2e-4 and v2_e2_lap_neg >= 3)
    v2_surv_grid = bool(v2_e2['grid']['median'] <= -2e-4 and v2_e2_grid_neg >= 3)
    if phantom_vanishes and (e2_surv['laplace'] and not v2_surv_lap or
                             e2_surv['grid'] and not v2_surv_grid):
        linkage = ('phantom vanishes AND true-advantage survival rises vs d-only archive -> '
                   'alpha fixing explains both phantom and power failure')
    elif phantom_vanishes and not (e2_surv['laplace'] or e2_surv['grid']):
        linkage = ('phantom vanishes but true advantage still fails -> PEM identification '
                   'failure independent of alpha fixing (stronger conclusion)')
    else:
        linkage = ('phantom does not vanish (laplace arm) -> mechanism narrows to filter residual; '
                   'power observed: laplace_survives=%s grid_survives=%s'
                   % (e2_surv['laplace'], e2_surv['grid']))
    e2_verdict = {
        'criterion': 'per arm: seed median <= -2e-4 AND majority seeds negative (>=3/5)',
        'laplace_survives': e2_surv['laplace'],
        'grid_survives': e2_surv['grid'],
        'v2_donly_laplace': {'median': float(v2_e2['laplace']['median']),
                             'n_negative': v2_e2_lap_neg, 'survives': v2_surv_lap},
        'v2_donly_grid': {'median': float(v2_e2['grid']['median']),
                          'n_negative': v2_e2_grid_neg, 'survives': v2_surv_grid},
        'power_linkage_reading': linkage,
    }

    # E3af
    e3 = {}
    for truth in ('linear', 'nonlinear'):
        e3[truth] = {}
        for r in RIDGES:
            e3[truth][r] = {}
            for inf in INFERENCES:
                full = [cells[(s, truth)]['pem'][r][inf]['e3_operator_error_full'] for s in SEEDS]
                res = [cells[(s, truth)]['pem'][r][inf]['e3_operator_error_restricted'] for s in SEEDS]
                def pick(arr, key):
                    return series_stats([x[key] for x in arr])
                e3[truth][r][inf] = {
                    'full': {
                        'alpha_err': pick(full, 'alpha_err'),
                        'a_err': pick(full, 'a_err'),
                        'd_err': pick(full, 'd_err'),
                        'alpha_hat': pick(full, 'alpha_hat'),
                        'alpha_true': pick(full, 'alpha_true'),
                        'wmse_standardized': pick(full, 'wmse_standardized'),
                        'wmse': pick(full, 'wmse'),
                        'max_identity_abs_error': float(max(x['alpha_identity_abs_error'] for x in full)),
                    },
                    'restricted': {
                        'alpha_err': pick(res, 'alpha_err'),
                        'a_err': pick(res, 'a_err'),
                        'd_err': pick(res, 'd_err'),
                        'wmse_standardized': pick(res, 'wmse_standardized'),
                        'wmse': pick(res, 'wmse'),
                    },
                }

    # boundary LRT descriptive (fit window penalized objective), Self-Liang 50:50 mixture
    lrt = {}
    for truth in ('linear', 'nonlinear'):
        lrt[truth] = {}
        for r in RIDGES:
            lrt[truth][r] = {}
            for inf in INFERENCES:
                stats = []
                pvals = []
                for s in SEEDS:
                    p = cells[(s, truth)]['pem'][r][inf]
                    stat = float(2.0 * (p['restricted_fit']['negobjective'] - p['fit']['negobjective']))
                    pv = float(0.5 * chi2.sf(stat, 1)) if stat > 0 else 1.0
                    stats.append(stat)
                    pvals.append(pv)
                lrt[truth][r][inf] = {
                    'lrt_2delta_negative_objective_fit_window': series_stats(stats),
                    'self_liang_mixture_p_descriptive': series_stats(pvals),
                    'note': ('fit-window objective includes ridge penalty on d; descriptive only, '
                             'no formal test verdict; primary endpoint is held-out NLL difference'),
                }

    # comparison table vs d-only archive at primary ridge 10
    e1v2 = v2['E1_phantom_linear_truth']['10.0']
    e2v2 = v2['E2_power_nonlinear_truth']['10.0']
    e3v2_lin_lap = v2['E3_operator_error']['linear/10.0/laplace']
    e3v2_lin_grid = v2['E3_operator_error']['linear/10.0/grid']
    e3v2_nl_lap = v2['E3_operator_error']['nonlinear/10.0/laplace']
    e3v2_nl_grid = v2['E3_operator_error']['nonlinear/10.0/grid']
    comparison = {
        'E1_linear_ridge10': {
            'laplace': {'donly_v2_median': float(e1v2['laplace']['median']),
                        'donly_v2_n_negative': int(e1v2['laplace']['n_negative']),
                        'alphafree_median': e1['10.0']['laplace']['median'],
                        'alphafree_n_negative': e1['10.0']['laplace']['n_negative']},
            'grid': {'donly_v2_median': float(e1v2['grid']['median']),
                     'donly_v2_n_negative': int(e1v2['grid']['n_negative']),
                     'alphafree_median': e1['10.0']['grid']['median'],
                     'alphafree_n_negative': e1['10.0']['grid']['n_negative']},
        },
        'E2_nonlinear_ridge10': {
            'laplace': {'donly_v2_median': float(e2v2['laplace']['median']),
                        'donly_v2_n_negative': int(e2v2['laplace']['n_negative']),
                        'alphafree_median': e2['10.0']['laplace']['median'],
                        'alphafree_n_negative': e2['10.0']['laplace']['n_negative']},
            'grid': {'donly_v2_median': float(e2v2['grid']['median']),
                     'donly_v2_n_negative': int(e2v2['grid']['n_negative']),
                     'alphafree_median': e2['10.0']['grid']['median'],
                     'alphafree_n_negative': e2['10.0']['grid']['n_negative']},
        },
        'E3_linear_ridge10': {
            'laplace': {'donly_v2_a_err_median': float(e3v2_lin_lap['a_err_median']),
                        'donly_v2_d_err_median': float(e3v2_lin_lap['d_err_median']),
                        'donly_v2_wmse_std_median': float(e3v2_lin_lap['wmse_standardized_median']),
                        'alphafree_a_err_median': e3['linear']['10.0']['laplace']['full']['a_err']['median'],
                        'alphafree_alpha_err_median': e3['linear']['10.0']['laplace']['full']['alpha_err']['median'],
                        'alphafree_d_err_median': e3['linear']['10.0']['laplace']['full']['d_err']['median'],
                        'alphafree_wmse_std_median': e3['linear']['10.0']['laplace']['full']['wmse_standardized']['median']},
            'grid': {'donly_v2_a_err_median': float(e3v2_lin_grid['a_err_median']),
                     'donly_v2_d_err_median': float(e3v2_lin_grid['d_err_median']),
                     'donly_v2_wmse_std_median': float(e3v2_lin_grid['wmse_standardized_median']),
                     'alphafree_a_err_median': e3['linear']['10.0']['grid']['full']['a_err']['median'],
                     'alphafree_alpha_err_median': e3['linear']['10.0']['grid']['full']['alpha_err']['median'],
                     'alphafree_d_err_median': e3['linear']['10.0']['grid']['full']['d_err']['median'],
                     'alphafree_wmse_std_median': e3['linear']['10.0']['grid']['full']['wmse_standardized']['median']},
        },
        'E3_nonlinear_ridge10': {
            'laplace': {'donly_v2_a_err_median': float(e3v2_nl_lap['a_err_median']),
                        'donly_v2_d_err_median': float(e3v2_nl_lap['d_err_median']),
                        'donly_v2_wmse_std_median': float(e3v2_nl_lap['wmse_standardized_median']),
                        'alphafree_a_err_median': e3['nonlinear']['10.0']['laplace']['full']['a_err']['median'],
                        'alphafree_alpha_err_median': e3['nonlinear']['10.0']['laplace']['full']['alpha_err']['median'],
                        'alphafree_d_err_median': e3['nonlinear']['10.0']['laplace']['full']['d_err']['median'],
                        'alphafree_wmse_std_median': e3['nonlinear']['10.0']['laplace']['full']['wmse_standardized']['median']},
            'grid': {'donly_v2_a_err_median': float(e3v2_nl_grid['a_err_median']),
                     'donly_v2_d_err_median': float(e3v2_nl_grid['d_err_median']),
                     'donly_v2_wmse_std_median': float(e3v2_nl_grid['wmse_standardized_median']),
                     'alphafree_a_err_median': e3['nonlinear']['10.0']['grid']['full']['a_err']['median'],
                     'alphafree_alpha_err_median': e3['nonlinear']['10.0']['grid']['full']['alpha_err']['median'],
                     'alphafree_d_err_median': e3['nonlinear']['10.0']['grid']['full']['d_err']['median'],
                     'alphafree_wmse_std_median': e3['nonlinear']['10.0']['grid']['full']['wmse_standardized']['median']},
        },
    }

    analysis = {
        'schema': 'magi_hg.m6_3_alpha_free.analysis.v1',
        'protocol_sha256': proto_sha,
        'protocol_schema': proto.get('schema'),
        'scored': False,
        'promotion': 'none',
        'seeds': SEEDS,
        'ridges': [float(r) for r in RIDGES],
        'primary_ridge': 10.0,
        'timing': {
            'protocol_sha256_at_timing': timing.get('protocol_sha256'),
            'extrapolated_full_cpu_minutes': timing['extrapolated_full_cpu_minutes'],
            'load_shed_triggered': timing['load_shed_triggered'],
            'decision': timing['decision'],
            'per_ridge_seconds': timing['timings_seconds']['per_ridge_seconds'],
        },
        'gates': {
            'a_linear_sanity_report_only': sanity,
            'b_bitwise_panel_reuse': {'pass': gate_b_pass, 'cells': gate_b_cells},
            'c_normalization': gate_c,
        },
        'endpoints': {
            'E1af_linear_phantom': {
                'by_ridge_inference': e1,
                'verdict': e1_verdict,
            },
            'E2af_nonlinear_power': {
                'by_ridge_inference': e2,
                'verdict': e2_verdict,
            },
            'E3af_operator_error_alpha': e3,
            'oracle_reference_delta': oracle_ref,
            'boundary_lrt_descriptive': lrt,
        },
        'comparison_vs_donly_v2': comparison,
        'notes': [
            'all endpoints pre-frozen; primary delta = NLL(NLfit) - NLL(LINfit-d0-alphafree) on held-out eval, grid-exact rollouts',
            'numerical guard: L-BFGS-B line search probing unstable a_total (laplace UKF overflow or grid row underflow) returns 1e12 finite penalty; valid-domain objective unchanged',
            'G2 grid density not re-run; cites v2 gate_G2',
            'negative results archived equally; scored=false; promotion=none',
        ],
    }
    OUT.write_text(json.dumps(analysis, indent=1) + "\n")
    print('wrote', OUT)
    print('E1 ridge10 laplace med', e1['10.0']['laplace']['median'], 'grid', e1['10.0']['grid']['median'],
          'laplace shrink', shrink_frac, 'sign_flip', sign_flip)
    print('E2 ridge10 laplace med', e2['10.0']['laplace']['median'], 'surv', e2_surv['laplace'],
          'grid', e2['10.0']['grid']['median'], 'surv', e2_surv['grid'])
    print('linkage:', linkage)


if __name__ == '__main__':
    main()
