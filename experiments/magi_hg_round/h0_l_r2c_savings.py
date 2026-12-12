"""Offline audit: first attainment on the frozen H=4 grid, no fitting or transport."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2] / 'results/magi_hg'
SOURCE = 'h0_l_r2c_v1_results.json'
DIGEST = '0e0ee544c2fa89aedcc0c1ebfad68086ea4c0a04f385d9892ecf87bf85fd0c10'
BUDGET = {'1min': 27, '2min': 54, '5min': 136, '10min': 272}
BASE = ('M1P', 'M1LM', 'M2')
DEPTHS = (1, 2, 4)


def attainment(curve, threshold, sustained):
    hits = [t for t, r in curve.items() if r <= threshold]
    return next((t for t in hits if not sustained or all(u in hits for u in curve if u >= t)), None)


def contrast(today, history):
    # Null T* here means a complete curve with no hit, never an absent cell.
    if today is None and history is None:
        return {'status': 'both_censored'}
    if history is None:
        return {'status': 'history_censored', 'delta_tr_lt': today - 272}
    if today is None:
        return {'status': 'today_censored', 'delta_tr_gt': 272 - history}
    delta = today - history
    return {'status': 'saved' if delta > 0 else 'slower' if delta < 0 else 'tie', 'delta_tr': delta}


def daily(subject, target, grid):
    def curve(model, k):
        return {t: grid[model, k, t] for t in BUDGET.values()}

    ref = {model: grid[model, 0, 272] for model in BASE}
    rd = min(ref.values())
    arms = {'M2': curve('M2', 0)}
    for model in ('M3', 'M4'):
        for k in DEPTHS:
            arms[f'{model}_K{k}'] = curve(model, k)
    row = {'subject': subject, 'target': target, 'reference_272': ref, 'r_d': rd,
           'best': [m for m in BASE if ref[m] == rd],
           'hit_tr': {m: [t for t, r in c.items() if r <= rd] for m, c in arms.items()}}
    for mode in ('first', 'sustained'):
        times = {m: attainment(c, rd, mode == 'sustained') for m, c in arms.items()}
        row[mode] = {'t_star_tr': times, 'vs_M2': {m: contrast(times['M2'], t)
                                                 for m, t in times.items() if m != 'M2'}}
    return row


def summary(days, mode, arm):
    pairs = [d[mode]['vs_M2'][arm] for d in days]
    exact = [p['delta_tr'] for p in pairs if 'delta_tr' in p]
    return {'counts': dict(Counter(p['status'] for p in pairs)), 'n_exact': len(exact),
            'median_exact_only_tr': median(exact) if exact else None}


def audit():
    raw = (ROOT / SOURCE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('unrecognized results archive')
    results = json.loads(raw)
    protocol = (ROOT / 'h0_l_r2c_v1_protocol.json').read_bytes()
    if hashlib.sha256(protocol).hexdigest() != results['protocol']['sha256']:
        raise ValueError('protocol drift')
    evaluation = json.loads(protocol)['evaluation']
    if evaluation['adaptation_windows_tr'] != BUDGET:
        raise ValueError('budget drift')
    grids = {(f'sub-MSC0{s}', f'ses-func{d:02d}'): {} for s in (1, 2) for d in range(5, 11)}
    for cell in results['cells']:
        g = grids[cell['subject'], cell['target']]
        model, k, t = cell['model'], cell['K'], cell['T_tr']
        key = model, k, t
        r = cell['risk']['4']
        expected = model in BASE or k != 0
        if key in g or t != BUDGET[cell['T']] or cell['estimable'] != expected:
            raise ValueError(f'duplicate or inconsistent cell {key}')
        if (r is not None) != expected or (expected and not math.isfinite(r)):
            raise ValueError(f'missing or invalid risk {key}')
        g[key] = r
    full = {(m, k, t) for m in (*BASE, 'M3', 'M4') for k in (0, *DEPTHS) for t in BUDGET.values()}
    days = []
    for (subject, target), g in grids.items():
        if g.keys() != full or any(g[m, k, t] != g[m, 0, t] for m, k, t in full if m in BASE):
            raise ValueError(f'incomplete grid or history-dependent baseline: {subject} {target}')
        days.append(daily(subject, target, g))
    subjects = sorted({d['subject'] for d in days})
    groups = {s: [d for d in days if d['subject'] == s] for s in subjects}
    groups['all'] = days
    summaries = {}
    for mode in ('first', 'sustained'):
        summaries[mode] = {}
        for arm in days[0][mode]['vs_M2']:
            stats = {s: summary(group, mode, arm) for s, group in groups.items()}
            # Never impute censored magnitudes. Compare equally weighted fractions of known savings.
            def fraction(drop):
                rates = []
                for s in subjects:
                    group = [d for d in groups[s] if d is not drop]
                    rates.append(sum(d[mode]['vs_M2'][arm]['status'] in ('saved', 'today_censored')
                                     for d in group) / len(group))
                return sum(rates) / len(rates)
            loo = [fraction(d) for d in days]
            stats['equal_subject_known_savings_fraction'] = fraction(None)
            stats['drop_one_day_range'] = [min(loo), max(loo)]
            summaries[mode][arm] = stats
    return {'schema': 'magi_hg.h0_l_r2c.savings_audit.v1', 'scored': False, 'promotion': 'none',
            'retrospective': True, 'source': SOURCE, 'sha256': DIGEST, 'protocol': results['protocol'],
            'cells': len(results['cells']), 'threshold': evaluation['threshold'], 'horizon': 4,
            'budgets_tr': BUDGET, 'null_t_star': '>272 TR, complete grid',
            'days': days, 'summaries': summaries}


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, allow_nan=False))
