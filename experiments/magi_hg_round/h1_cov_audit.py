"""Reconcile H1-Cov receipts, dense likelihoods and subject contrasts. No scan access."""
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, median

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'results/magi_hg'
ARMS = ('C0', 'C1', 'C2', 'C3')
LOCK = 'd962af2dc3853bb85d8be33a658adc0dd94eb45a418e50a0ce4bf1410cbd33ef'


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _pinned(path, digest):
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == digest, f'pin mismatch: {path.name}')
    return raw


def audit():
    lock = json.loads(_pinned(DATA / 'h1_cov_v1_execution_lock.json', LOCK))
    for name, digest in lock['sha256'].items():
        _pinned(ROOT / name, digest)
    old = json.loads(_pinned(DATA / 'h0_l_r2c_v1_results.json', lock['prior_archive_sha256']))
    objects = json.loads((DATA / 'h0_l_r2c_v1_protocol.json').read_bytes())['source']['objects']
    plan = json.loads((DATA / 'h1_multivariate_v1_protocol.json').read_bytes())
    targets = json.loads((DATA / plan['history']).read_bytes())['targets']
    raw = (DATA / 'h1_cov_v1_results.json').read_bytes()
    run = json.loads(raw)
    _require(run['execution_lock_sha256'] == LOCK and run['status'] == 'complete'
             and not run['scored'] and run['promotion'] == 'none'
             and run['donor_status'] == plan['cov']['donor_status'], 'not a complete descriptive run')
    receipts = run['receipts']
    _require(len(receipts) == 80 and run['body_bytes'] == sum(r['body_bytes'] for r in receipts)
             == 3085721295, 'transfer budget')
    expected = {o['key']: o for o in objects}
    for head, get in zip(receipts[::2], receipts[1::2], strict=True):
        obj = expected.pop(head['key'])
        for r in (head, get):
            _require(r['status'] == 200 and r['etag'] == '"' + obj['etag_md5'] + '"'
                     and int(r['length']) == obj['bytes'], 'object version')
        _require(head['key'] == get['key'] and head['method'] == 'HEAD' and not head['body_bytes']
                 and get['method'] == 'GET' and get['body_bytes'] == obj['bytes']
                 and get['md5'] == obj['etag_md5'] and len(bytes.fromhex(get['sha256'])) == 32, 'delivery')
    _require(not expected and run['scan_meta'].keys() == old['scan_meta'].keys(), 'missing scan')
    for key, scan in run['scan_meta'].items():
        ref = old['scan_meta'][key]
        _require(scan == dict(L=ref['L'], n_nss=ref['n_nss'], digest=ref['matrix_sha256']), 'parcel identity')

    errors, diffs = [], {}
    for day, permitted in zip(run['days'], targets, strict=True):
        key = day['subject'], day['target']
        _require(key == (permitted['subject'], permitted['target']) and day['history'] == permitted['history']['4'],
                 'target order or history')
        windows, scores = day['dense_nll'], day['scores']
        _require([w['origin'] for w in windows] == plan['origins_after_leading_nss'] and tuple(scores) == ARMS,
                 'incomplete grid')
        for arm in ARMS:
            _require(set(scores[arm]) == {'joint_nll', *plan['cov']['secondary']}
                     and all(map(isfinite, scores[arm].values())), 'missing or invalid endpoint')
            error = abs(fmean(w[arm] for w in windows) - scores[arm]['joint_nll'])
            _require(error <= 1e-9, 'joint score mismatch')
            errors.append(error)
        diffs[key] = fmean(w['C3'] - w['C1'] for w in windows)

    def by_person(drop=None):
        return {s: median(v for k, v in diffs.items() if k[0] == s and k != drop) for s in plan['subjects']}

    persons = by_person()
    deleted = {'_'.join(k): fmean(by_person(k).values()) for k in diffs}
    support = max(persons.values()) < 0 and max(deleted.values()) < 0
    primary = run['primary']
    pairs = [(persons[s], primary['medians'][s]) for s in persons]
    pairs.append((fmean(persons.values()), primary['equal_subject']))
    pairs.extend(zip((min(deleted.values()), max(deleted.values())), primary['drop_one_day_range'], strict=True))
    _require(len(diffs) == 12 and support == primary['support'] and
             all(isclose(x, y, abs_tol=1e-9, rel_tol=0) for x, y in pairs), 'paired decision mismatch')
    return dict(status='pass', result_sha256=sha256(raw).hexdigest(), body_bytes=run['body_bytes'],
                scans=len(run['scan_meta']), arm_days=len(errors), max_daily_nll_error=max(errors),
                dense_nll_medians=persons, equal_subject=fmean(persons.values()), leave_one_day_out=deleted,
                days_improved=sum(v < 0 for v in diffs.values()), support=support,
                descriptive_day_means={arm: {m: fmean(d['scores'][arm][m] for d in run['days'])
                                             for m in ('joint_nll', *plan['cov']['secondary'])} for arm in ARMS},
                scored=False, promotion='none')


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, allow_nan=False))
