"""Offline audit for H1-Dyn receipts, parcel digests, and primary contrasts. Zero network."""
from __future__ import annotations

from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, median

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'results/magi_hg'
LOCK_PATH = DATA / 'h1_dyn_v1_execution_lock.json'
RESULTS_PATH = DATA / 'h1_dyn_v1_results.json'
AUDIT_OUT = DATA / 'h1_dyn_v1_audit.json'


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _pinned(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == digest, f'pin mismatch: {path.name}')
    return raw


def audit(write_output: bool = True) -> dict:
    lock_raw = LOCK_PATH.read_bytes()
    lock_sha = sha256(lock_raw).hexdigest()
    lock = json.loads(lock_raw)
    for name, digest in lock['sha256'].items():
        _pinned(ROOT / name, digest)

    cov_lock = json.loads(_pinned(DATA / 'h1_cov_v1_execution_lock.json', lock['cov_execution_lock_sha256']))
    cov_res = json.loads((DATA / 'h1_cov_v1_results.json').read_bytes())
    objects = json.loads((DATA / 'h0_l_r2c_v1_protocol.json').read_bytes())['source']['objects']
    plan = json.loads((DATA / 'h1_multivariate_v1_protocol.json').read_bytes())
    targets = json.loads((DATA / plan['history']).read_bytes())['targets']

    raw = RESULTS_PATH.read_bytes()
    run = json.loads(raw)
    _require(
        run['execution_lock_sha256'] == lock_sha
        and run['status'] == 'complete'
        and not run['scored']
        and run['promotion'] == 'none',
        'not a complete descriptive H1-Dyn run',
    )

    atlas_proto = json.loads((DATA / 'h0_l_r2c_v1_protocol.json').read_bytes())['source']['atlas']
    atlas_rec = run['atlas_receipt']
    _require(
        atlas_rec['bytes'] == int(atlas_proto['bytes'])
        and atlas_rec['sha256'] == atlas_proto['sha256']
        and atlas_rec['status'] == 200,
        'atlas receipt mismatch',
    )

    receipts = run['receipts']
    _require(
        len(receipts) == 80 and run['body_bytes'] == sum(r['body_bytes'] for r in receipts) == 3085721295,
        'transfer budget mismatch',
    )
    cov_sha_by_key = {
        r['key']: r['sha256'] for r in cov_res['receipts'] if r['method'] == 'GET'
    }
    expected = {o['key']: o for o in objects}
    for head, get in zip(receipts[::2], receipts[1::2], strict=True):
        obj = expected.pop(head['key'])
        for r in (head, get):
            _require(
                r['status'] == 200
                and r['etag'] == '"' + obj['etag_md5'] + '"'
                and int(r['length']) == obj['bytes'],
                'object version mismatch',
            )
        _require(
            head['key'] == get['key']
            and head['method'] == 'HEAD'
            and not head['body_bytes']
            and get['method'] == 'GET'
            and get['body_bytes'] == obj['bytes']
            and get['md5'] == obj['etag_md5']
            and get['sha256'] == cov_sha_by_key[get['key']],
            'delivery or cross-run SHA-256 mismatch',
        )
    _require(not expected and set(run['scan_meta']) == set(cov_lock['matrix_sha256']), 'scan set mismatch')
    for key, scan in run['scan_meta'].items():
        _require(scan['digest'] == cov_lock['matrix_sha256'][key], f'parcel digest mismatch: {key}')

    ranks = [int(r) for r in plan['dyn']['ranks']]
    primary_rank = int(plan['dyn']['primary_rank'])
    expected_arms = {'diagonal'} | {
        f'{fam}_r{r}' for fam in ('local', 'frozen', 'shrink_only', 'adapted') for r in ranks
    }
    max_diff = 0.0
    diffs_by_control: dict[str, dict[tuple[str, str], float]] = {
        c: {} for c in (f'local_r{primary_rank}', 'diagonal', f'shrink_only_r{primary_rank}')
    }
    _require(len(run['days']) == len(targets) == 12, 'incomplete target days')
    for day, permitted in zip(run['days'], targets, strict=True):
        key = (day['subject'], day['target'])
        _require(key == (permitted['subject'], permitted['target']) and day['history'] == permitted['history']['4'],
                 'target order or history mismatch')
        scores, audit_scores = day['scores'], day['audit_scores']
        _require(set(scores) == expected_arms and set(audit_scores) == expected_arms, 'arm set mismatch')
        _require(all(isfinite(v) for v in scores.values()) and all(isfinite(v) for v in audit_scores.values()),
                 'nonfinite score')
        diff = max(abs(scores[arm] - audit_scores[arm]) for arm in expected_arms)
        _require(diff <= 1e-12, f'day audit mismatch: {diff}')
        max_diff = max(max_diff, diff)
        for ctrl in diffs_by_control:
            diffs_by_control[ctrl][key] = scores[f'adapted_r{primary_rank}'] - scores[ctrl]

    primary_out = run['primary']
    recomputed_controls = {}
    for ctrl, diffs in diffs_by_control.items():
        def by_person(drop=None):
            return {s: median(v for k, v in diffs.items() if k[0] == s and k != drop) for s in plan['subjects']}

        persons = by_person()
        deleted = {'_'.join(k): fmean(by_person(k).values()) for k in diffs}
        ctrl_support = max(persons.values()) < 0 and max(deleted.values()) < 0
        arch = primary_out['comparisons'][ctrl]
        pairs = [(persons[s], arch['medians'][s]) for s in persons]
        pairs.append((fmean(persons.values()), arch['equal_subject']))
        pairs.extend(zip((min(deleted.values()), max(deleted.values())), arch['drop_one_day_range'], strict=True))
        _require(
            ctrl_support == arch['support'] and all(isclose(x, y, abs_tol=1e-12, rel_tol=0) for x, y in pairs),
            f'primary summary mismatch for {ctrl}',
        )
        recomputed_controls[ctrl] = {
            'medians': persons,
            'equal_subject': fmean(persons.values()),
            'leave_one_day_out': deleted,
            'days_improved': sum(v < 0 for v in diffs.values()),
            'support': ctrl_support,
        }

    overall_support = all(c['support'] for c in recomputed_controls.values())
    _require(overall_support == primary_out['support'], 'overall support mismatch')
    arm_means = {
        arm: fmean(day['scores'][arm] for day in run['days']) for arm in sorted(expected_arms)
    }
    report = {
        'schema': 'magi_hg.h1_dyn.audit.v1',
        'status': 'pass',
        'result_sha256': sha256(raw).hexdigest(),
        'execution_lock_sha256': lock_sha,
        'body_bytes': run['body_bytes'],
        'scans': len(run['scan_meta']),
        'max_audit_diff': max_diff,
        'primary_rank': primary_rank,
        'controls': recomputed_controls,
        'support': overall_support,
        'descriptive_day_means': arm_means,
        'scored': False,
        'promotion': 'none',
    }
    if write_output:
        if AUDIT_OUT.exists() or AUDIT_OUT.is_symlink():
            raise FileExistsError(AUDIT_OUT.name)
        with AUDIT_OUT.open('x', encoding='utf-8') as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write('\n')
    return report


if __name__ == '__main__':
    print(json.dumps(audit(write_output=True), indent=2, allow_nan=False))
