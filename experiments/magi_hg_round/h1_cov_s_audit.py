"""Offline H1-Cov-S verification against prior receipts, scores and candidate calendars."""
from hashlib import sha256
import json
from math import isfinite
from statistics import fmean, median

from . import h1_cov_audit as previous
from . import h1_cov_s as study

PIN = '407fb23b53fffce5b49003294bb07904b69c130fab56de515e691a36d0403808'


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _history_sensitivity(calendar, daily):
    # Independently derive eligible tails from the published per-subject ranks.
    # At the later library close one subject necessarily has all six days left.
    subsets = set()
    for subject, items in calendar['candidate_histories'].items():
        for axis in (0, 1):
            ranks = {(subject, r['target']): r['candidate_ranks'][axis] for r in items}
            _check(sorted(ranks.values()) == list(range(5, 11)), 'wrong target calendar')
            for through in range(4, 11):
                subsets.add(frozenset(k for k in daily if k[0] != subject or ranks[k] > through))
    means = [fmean(daily[k] for k in subset) for subset in subsets]
    return len(subsets), [min(means), max(means)]


def _contrast(daily, screen):
    # Work from paired window differences instead of differences of arm means.
    def grouped(rows):
        return [median(x for (s, _), x in rows.items() if s == subject) for subject in study.SUBJECTS]
    centers = grouped(daily)
    drop = [fmean(grouped({k: v for k, v in daily.items() if k != key})) for key in daily]
    pair = [fmean(grouped({k: v for k, v in daily.items() if k[1] != t})) for t in study.SESSIONS]
    balanced = fmean(daily.values())
    wins = {s: sum(x < 0 for (person, _), x in daily.items() if person == s) for s in study.SUBJECTS}
    _check(wins == screen['wins'], 'win count mismatch')
    observed = centers + [fmean(centers), balanced, min(drop), max(drop), min(pair), max(pair)]
    stated = [screen['medians'][s] for s in study.SUBJECTS] + [screen['equal_person'], screen['balanced_mean'],
                                                              *screen['drop_day_range'], *screen['drop_pair_range']]
    _check(all(abs(x-y) <= 1e-12 for x, y in zip(observed, stated, strict=True)), 'contrast mismatch')
    _check((max(observed) < 0) == screen['support'], 'direction rule mismatch')


def audit():
    root = study.DATA
    seal = json.loads(previous._pinned(study.LOCK, PIN))
    for path, digest in seal['sha256'].items():
        previous._pinned(previous.ROOT / path, digest)
    plan = json.loads(study.PROTOCOL.read_bytes())
    old = json.loads(previous._pinned(root / 'h1_cov_v1_results.json', plan['parent_results_sha256']))
    calendar = json.loads(previous._pinned(root / 'h0_l_msc_chronology_v1_results.json', plan['calendar_sha256']))
    _check(previous.audit()['status'] == 'pass', 'prior archive failed')
    raw = study.OUTPUT.read_bytes()
    out = json.loads(raw)
    _check(out['lock_sha256'] == PIN and out['status'] == 'complete' and out['offline_only']
           and out['original_C4'] == plan['original_C4'] and not out['scored'] and out['promotion'] == 'none',
           'incomplete or wrong experiment')
    _check(out['body_bytes'] == old['body_bytes'] and out['scan_meta'] == old['scan_meta'], 'changed scans')
    for run in (old, out):
        _check(len(run['receipts']) == 80, 'wrong receipt count')
    def deliveries(run):
        return {(r['key'], r['method']): r for r in run['receipts']}
    _check(deliveries(out) == deliveries(old), 'version, bytes or checksums changed')
    hist = json.loads((root / study.h1.PLAN['history']).read_bytes())
    _check(out['libraries'] == hist['initialization'], 'non-initial library')
    _check(out['summary'] == study.summarize(out['days']), 'decision differs')
    arms = set(plan['arms'])
    metrics = {'joint_nll', *study.h1.COV['secondary']}
    anchors, daily = [], {name: {} for name in out['summary']['contrasts']}
    for row, ref in zip(out['days'], old['days'], strict=True):
        subject, target = row['subject'], row['target']
        _check((subject, target) == (ref['subject'], ref['target']) and {subject, row['other']} == set(study.SUBJECTS),
               'recipient or source identity')
        windows = row['window_nll']
        _check(row['max_dense_error'] <= 1e-9 and set(row['scores']) == arms, 'dense audit or arm missing')
        for w, prior in zip(windows, ref['dense_nll'], strict=True):
            _check(set(w) == arms | {'origin'} and w['origin'] == prior['origin'], 'changed origin or arm')
            anchors.append(abs(w['local'] - prior['C1']))
            if target == 'ses-func05':
                anchors.append(abs(w['own'] - prior['C3']))
        for arm, scores in row['scores'].items():
            _check(set(scores) == metrics and all(map(isfinite, scores.values())), 'missing endpoint')
            _check(abs(fmean(w[arm] for w in windows) - scores['joint_nll']) <= 1e-12, 'daily NLL mismatch')
        for k in ('coverage_90', 'variogram_time'):
            _check(len({row['scores'][a][k] for a in ('corr_own', 'corr_swap', 'local', 'shrink')}) == 1,
                   'unmatched marginal control')
        for a, b in study.CONTRASTS:
            daily[f'{a}_minus_{b}'][subject, target] = fmean(w[a] - w[b] for w in windows)
    _check(len(anchors) == 112 and max(anchors) <= 1e-9, 'prior score mismatch')
    for name, values in daily.items():
        _contrast(values, out['summary']['contrasts'][name])
    count, limits = _history_sensitivity(calendar, daily['own_minus_swap'])
    bound = out['summary']['conditional_order_sensitivity']
    _check(count == bound['possible_subsets'] and all(abs(a-b) <= 1e-12 for a, b in
           zip(limits, bound['conditional_mean_range'], strict=True)), 'conditional order bounds')
    averages = {a: {m: fmean(r['scores'][a][m] for r in out['days']) for m in sorted(metrics)} for a in sorted(arms)}
    return dict(status='pass', result_sha256=sha256(raw).hexdigest(), prior_score_checks=len(anchors),
                max_anchor_difference=max(anchors), max_dense_error=max(r['max_dense_error'] for r in out['days']),
                possible_subsets=count, conditional_mean_range=limits, descriptive_means=averages,
                scored=False, promotion='none')


if __name__ == '__main__':
    print(json.dumps(audit(), allow_nan=False, indent=2))
