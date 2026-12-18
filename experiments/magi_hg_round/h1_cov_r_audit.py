"""Offline auditor for H1-Cov-R + H1-Cov-Cal results. Zero network."""
from __future__ import annotations

from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, median

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'results/magi_hg'
LOCK_PATH = DATA / 'h1_cov_r_v1_execution_lock.json'
RESULTS_PATH = DATA / 'h1_cov_r_v1_results.json'
AUDIT_OUT = DATA / 'h1_cov_r_v1_audit.json'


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
    for path, digest in lock['sha256'].items():
        _pinned(ROOT / path, digest)

    proto = json.loads((DATA / 'h1_cov_r_v1_protocol.json').read_bytes())
    raw = RESULTS_PATH.read_bytes()
    run = json.loads(raw)
    _require(
        run['execution_lock_sha256'] == lock_sha
        and run['status'] == 'complete'
        and not run['scored']
        and run['promotion'] == 'none'
        and run['prospective_specificity'] is None,
        'not a complete descriptive H1-Cov-R run',
    )

    atlas_p = proto['source']['atlas']
    atlas_r = run['atlas_receipt']
    _require(
        atlas_r['bytes'] == int(atlas_p['bytes'])
        and atlas_r['sha256'] == atlas_p['sha256']
        and atlas_r['status'] == 200,
        'atlas receipt mismatch',
    )

    receipts = run['receipts']
    expected = {o['key']: o for o in proto['source']['objects']}
    _require(
        len(receipts) == 280 and run['body_bytes'] == sum(r['body_bytes'] for r in receipts) == int(lock['total_bytes']),
        'transfer budget mismatch',
    )
    for head, get in zip(receipts[::2], receipts[1::2], strict=True):
        obj = expected.pop(head['key'])
        for r in (head, get):
            _require(
                r['status'] == 200
                and r['etag'] == '"' + obj['etag_md5'] + '"'
                and int(r['length']) == obj['bytes'],
                f'object version mismatch: {head["key"]}',
            )
        _require(
            head['key'] == get['key']
            and head['method'] == 'HEAD'
            and not head['body_bytes']
            and get['method'] == 'GET'
            and get['body_bytes'] == obj['bytes']
            and get['md5'] == obj['etag_md5']
            and len(bytes.fromhex(get['sha256'])) == 32,
            f'delivery mismatch: {head["key"]}',
        )
    _require(not expected and len(run['scan_meta']) == 70, 'missing scans')

    # Verify max dense audit error <= 1e-9 on every day and check contrast math + LOSO recomputation.
    days = run['days']
    _require(all(d['max_dense_error'] <= 1e-9 for d in days), 'dense error exceeded 1e-9')
    max_dense = max(d['max_dense_error'] for d in days)
    eligible = list(run['eligible_subjects'])
    targets = list(proto['target_sessions'])
    by_key = {(d['subject'], d['target']): d for d in days}

    # Recompute own_minus_swap and own_cal_q90_minus_swap_cal_q90 independently.
    recomputed = {}
    for key, (a, b) in (
        ('own_minus_swap', ('own', 'swap')),
        ('own_minus_local', ('own', 'local')),
        ('corr_own_minus_corr_swap', ('corr_own', 'corr_swap')),
        ('scale_own_minus_scale_swap', ('scale_own', 'scale_swap')),
        ('own_cal_q90_minus_swap_cal_q90', ('own_cal_q90', 'swap_cal_q90')),
        ('own_cal_q90_minus_local_cal_q90', ('own_cal_q90', 'local_cal_q90')),
    ):
        def _val(rec, arm_name, sub_pool):
            if arm_name in ('swap', 'corr_swap', 'scale_swap', 'swap_cal_q90'):
                keep_d = [d for d in sub_pool if d != rec['subject']]
                return fmean(rec['scores'][f'{arm_name}__{d}']['joint_nll'] for d in keep_d)
            return rec['scores'][arm_name]['joint_nll']

        medians = {
            s: median(_val(by_key[s, t], a, eligible) - _val(by_key[s, t], b, eligible)
                      for t in targets if (s, t) in by_key)
            for s in eligible
        }
        loso = {}
        for drop in eligible:
            pool = [s for s in eligible if s != drop]
            sub_m = {
                s: median(_val(by_key[s, t], a, pool) - _val(by_key[s, t], b, pool)
                          for t in targets if (s, t) in by_key)
                for s in pool
            }
            loso[drop] = fmean(sub_m.values())
        stored = run['summary']['contrasts'][key]
        _require(isclose(fmean(medians.values()), stored['equal_subject'], abs_tol=1e-12, rel_tol=0), f'contrast mismatch {key}')
        _require(isclose(min(loso.values()), stored['loso_range'][0], abs_tol=1e-12, rel_tol=0), f'loso min mismatch {key}')
        _require(isclose(max(loso.values()), stored['loso_range'][1], abs_tol=1e-12, rel_tol=0), f'loso max mismatch {key}')
        recomputed[key] = {'equal_subject': fmean(medians.values()), 'subject_wins': stored['subject_wins'], 'loso_range': stored['loso_range'], 'support': stored['support']}

    report = {
        'schema': 'magi_hg.h1_cov_r.audit.v1',
        'status': 'pass',
        'result_sha256': sha256(raw).hexdigest(),
        'execution_lock_sha256': lock_sha,
        'body_bytes': run['body_bytes'],
        'scans': len(run['scan_meta']),
        'eligible_subjects': eligible,
        'n_days': len(days),
        'max_dense_error': max_dense,
        'contrasts': recomputed,
        'arm_means': run['summary']['arm_means'],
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
