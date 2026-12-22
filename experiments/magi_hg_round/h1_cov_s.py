"""H1-Cov-S: fixed-library offline source swap. This is not the forward C4 arm."""
import argparse
from hashlib import sha256
import json
from statistics import fmean, median

import numpy as np

from . import h1_multivariate as h1

DATA = h1.ROOT
PROTOCOL = DATA / 'h1_cov_s_v1_protocol.json'
LOCK = DATA / 'h1_cov_s_v1_execution_lock.json'
OUTPUT = DATA / 'h1_cov_s_v1_results.json'
SUBJECTS = tuple(h1.PLAN['subjects'])
SESSIONS = tuple(f'ses-func{i:02d}' for i in h1.PLAN['target_sessions'])
GRID = tuple((s, t) for s in SUBJECTS for t in SESSIONS)
CONTRASTS = (('own', 'swap'), ('own', 'local'), ('own', 'shrink'),
             ('corr_own', 'corr_swap'), ('scale_own', 'scale_swap'))


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _project(correlation_source, variance_source):
    """Diagonal congruence preserves positive definiteness and source correlations."""
    ratio = np.sqrt(variance_source.diagonal() / correlation_source.diagonal())
    projected = correlation_source * np.outer(ratio, ratio)
    np.fill_diagonal(projected, variance_source.diagonal())
    return projected


def _forecasts(z, own, swap):
    mean, d, base = h1.covariance_forecasts(z, own)
    local = base['C1']
    x, y = swap
    _require(x.shape == y.shape == own[0].shape == own[1].shape == (832, 100), 'unmatched libraries')
    other = h1._regularize(y - x * d)[1]
    arms = {'local': local, 'shrink': (local + base['C0']) / 2,
            'own': base['C3'], 'swap': (local + other) / 2}
    for name, prior in [('own', base['C2']), ('swap', other)]:
        arms['corr_' + name] = (local + _project(prior, local)) / 2
        arms['scale_' + name] = (local + _project(local, prior)) / 2
    return mean, d, arms


def _score(day, index, own, swap):
    windows, gaps = [], {}
    for origin in h1.ORIGINS:
        z, center, sd = h1._context(day, origin)
        mean, d, arms = _forecasts(z, own, swap)
        truth = (day[origin:origin + h1.H] - center) / sd
        _require(truth.shape == mean.shape and np.isfinite(truth).all(), 'missing held-out data')
        normals = np.random.default_rng([h1.COV['seed'], index, origin]).standard_normal(
            (2, h1.COV['draw_pairs'], h1.H, len(d)))
        scores = {}
        for name, q in arms.items():
            scores[name], gap = h1.path_scores(truth, mean, d, q, normals)
            if name in gaps:
                gaps[name] += gap
            else:
                gaps[name] = gap
        for arm in ('shrink', 'corr_own', 'corr_swap'):
            for metric in ('coverage_90', 'variogram_time'):
                _require(scores[arm][metric] == scores['local'][metric], 'marginal mismatch')
        windows.append(scores)
    daily = {}
    for name, gap in gaps.items():
        daily[name] = {m: fmean(w[name][m] for w in windows) for m in windows[0][name]}
        daily[name]['covariance_rmse'] = float(np.sqrt(np.mean((gap / len(windows)) ** 2)))
    nll = [{'origin': t, **{k: v['joint_nll'] for k, v in w.items()}}
           for t, w in zip(h1.ORIGINS, windows, strict=True)]
    return daily, nll


def _screen(diffs):
    _require(set(diffs) == set(GRID) and all(map(np.isfinite, diffs.values())), 'incomplete contrasts')
    def centers(drop=()):
        return {s: median(diffs[s, t] for t in SESSIONS if (s, t) not in drop) for s in SUBJECTS}
    people = centers()
    single = [fmean(centers([k]).values()) for k in GRID]
    paired = [fmean(centers([(s, t) for s in SUBJECTS]).values()) for t in SESSIONS]
    balanced = fmean(diffs.values())
    return dict(medians=people, equal_person=fmean(people.values()), balanced_mean=balanced,
                wins={s: sum(diffs[s, t] < 0 for t in SESSIONS) for s in SUBJECTS},
                drop_day_range=[min(single), max(single)], drop_pair_range=[min(paired), max(paired)],
                support=max(*people.values(), *single, *paired, balanced) < 0)


def _order_bounds(diffs):
    # Under either within-person order, the earlier library's recipient can
    # contribute only a suffix after the later library closes. Deduplicate ties.
    sets = set()
    for early, late in (SUBJECTS, SUBJECTS[::-1]):
        orders = [SESSIONS]
        if early == 'sub-MSC02':
            orders.append(SESSIONS[:-2] + SESSIONS[-2:][::-1])
        for order in orders:
            for i in range(len(order) + 1):
                sets.add(frozenset([(late, t) for t in SESSIONS] + [(early, t) for t in order[i:]]))
    means = [fmean(diffs[k] for k in group) for group in sets]
    return dict(possible_subsets=len(sets), day_count_range=[min(map(len, sets)), max(map(len, sets))],
                conditional_mean_range=[min(means), max(means)], certified_donor_targets=0)


def summarize(days):
    rows = {(r['subject'], r['target']): r['scores'] for r in days}
    _require(len(days) == len(GRID) and set(rows) == set(GRID), 'missing or duplicate day')
    contrasts = {}
    for a, b in CONTRASTS:
        diffs = {k: v[a]['joint_nll'] - v[b]['joint_nll'] for k, v in rows.items()}
        contrasts[f'{a}_minus_{b}'] = _screen(diffs)
        if (a, b) == CONTRASTS[0]:
            bounds = _order_bounds(diffs)
    return dict(contrasts=contrasts, conditional_order_sensitivity=bounds,
                offline_source_advantage=contrasts['own_minus_swap']['support'],
                useful_increment=all(contrasts[f'{a}_minus_{b}']['support'] for a, b in CONTRASTS[:3]),
                prospective_specificity=None)


def _evaluate(libraries, load, dense):
    meta, banks, pairs, days = {}, {}, {}, []
    for person in SUBJECTS:
        banks[person] = []
        for session in libraries[person]:
            scan, meta[person + '_' + session] = load((person, session))
            banks[person].append(scan)
        pairs[person] = h1._history_pairs(banks[person])
    for index, (person, session) in enumerate(GRID):
        other = SUBJECTS[1 - SUBJECTS.index(person)]
        day, meta[person + '_' + session] = load((person, session))
        scores, windows = _score(day, index, pairs[person], pairs[other])
        errors = []
        for name, source in [('own', person), ('swap', other)]:
            # Reuse the independent 400-D calculation, not the C4 time gate.
            check = dense(day, banks[source])
            errors.extend(abs(w[name] - x['C3']) for w, x in zip(windows, check, strict=True))
        _require(all(e <= 1e-9 for e in errors), 'dense path discrepancy')
        days.append(dict(subject=person, target=session, other=other, scores=scores,
                         window_nll=windows, max_dense_error=max(errors)))
    return dict(scan_meta=meta, libraries=libraries, days=days, summary=summarize(days))


def main():
    from . import h1_cov as parent
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', metavar='SHA256')
    mode.add_argument('--execute-once', metavar='SHA256')
    args = parser.parse_args()
    pin = args.preflight or args.execute_once
    raw = LOCK.read_bytes()
    _require(sha256(raw).hexdigest() == pin, 'wrong lock')
    for filename, digest in json.loads(raw)['sha256'].items():
        _require(sha256((parent.ROOT / filename).read_bytes()).hexdigest() == digest, 'changed input')
    plan = json.loads(PROTOCOL.read_bytes())
    scans, targets, labels, binding = parent._inputs(plan['parent_lock_sha256'])
    history = json.loads((DATA / h1.PLAN['history']).read_bytes())
    libraries = history['initialization']
    _require(tuple(targets) == GRID and set(libraries) == set(SUBJECTS), 'unexpected roster')
    for person in SUBJECTS:
        _require(libraries[person] == targets[person, SESSIONS[0]] and not set(libraries[person]) & set(SESSIONS),
                 'library overlap or unauthorized session')
    if args.preflight:
        rng = np.random.default_rng(930)
        result = _evaluate(libraries, lambda key: (rng.normal(size=(814, 100)), {}), parent._dense_audit)
        print('Synthetic grid complete:', len(result['days']), 'target days, max dense error',
              max(d['max_dense_error'] for d in result['days']))
        return
    result = dict(schema='magi_hg.h1_cov_s.results.v1', lock_sha256=pin, status='aborted',
                  scored=False, promotion='none', offline_only=True, original_C4=plan['original_C4'], receipts=[])
    with OUTPUT.open('x') as out:
        try:
            def load(key):
                expected = binding['matrix_sha256']['_'.join(key)]
                return parent._scan(scans[key], labels, expected, result['receipts'])
            measured = _evaluate(libraries, load, parent._dense_audit)
            json.dumps(measured, allow_nan=False)
            result.update(measured, status='complete')
        except BaseException as error:
            result['failure'] = type(error).__name__
            raise
        finally:
            result['body_bytes'] = sum(r['body_bytes'] for r in result['receipts'])
            json.dump(result, out, indent=2, allow_nan=False)
            out.write('\n')


if __name__ == '__main__':
    main()
