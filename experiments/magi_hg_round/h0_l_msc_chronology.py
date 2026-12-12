"""Compare exact MSC metadata across releases, never emitting acquisition timestamps."""
from __future__ import annotations

import argparse
import csv
from datetime import timedelta
from hashlib import sha256
from http.client import HTTPSConnection, HTTPException
import json

from . import h0_l_msc_metadata as meta
from .h0_l_msc_order_audit import SUBJECT, unique_time

PROTOCOL = {'path': 'results/magi_hg/h0_l_msc_provenance_v1_protocol.json',
            'sha256': '85817a8f89cea53aa15839ddbedf9b37131eb39c2b3004d4bf98e749490f4c7f',
            'commit': '58f5252cfb4bb30a0059a3b7280316eda5534aed'}
OUTPUT = 'results/magi_hg/h0_l_msc_chronology_v1_results.json'
SESSIONS = tuple(f'ses-func{i:02d}' for i in range(1, 11))
BUDGETS = (0, 1, 2, 4)


def fetch(revision, path):
    conn = HTTPSConnection('raw.githubusercontent.com', timeout=15)
    try:
        conn.request('GET', f'/OpenNeuroDatasets/ds000224/{revision}/{path}',
                     headers={'Accept-Encoding': 'identity'})
        with conn.getresponse() as response:
            length = response.getheader('Content-Length', '')
            if (response.status != 200 or response.getheader('Content-Encoding', 'identity') != 'identity'
                    or (length and (not length.isdecimal() or not 0 < int(length) <= 4096))):
                raise ValueError('Missing or oversized TSV')
            raw = response.read(4096)
            if not raw or (len(raw) != int(length) if length else len(raw) == 4096):
                raise ValueError('Incomplete TSV')
            return raw
    finally:
        conn.close()


def history_grid(session_order, rest_order):
    """Never join competing calendars on rank: a target is an object, not a date slot."""
    orders = [tuple(session_order), tuple(rest_order)]
    for order in orders:
        if sorted(order) != list(SESSIONS):
            raise ValueError('Missing or duplicated session')
    if set(orders[0][:4]) != set(orders[1][:4]):
        raise ValueError('Initialization membership differs')
    grid = []
    for target in orders[0][4:]:
        prefixes = [order[:order.index(target)] for order in orders]
        common = set(prefixes[0]).intersection(prefixes[1])
        shared = [tuple(p for p in prefix if p in common) for prefix in prefixes]
        if shared[0] != shared[1] or len(common) < max(BUDGETS):
            raise ValueError('Common history is not totally ordered')
        cells = {}
        for k in BUDGETS:
            a, b, safe = [list(p[len(p)-k:]) for p in (*prefixes, shared[0])]
            if not all(set(safe).issubset(p) for p in prefixes):
                raise ValueError('History uses an ambiguous or future day')
            cells[str(k)] = {'session_axis': a, 'rest_axis': b, 'invariant': a == b,
                             'common_predecessors_only': safe}
        grid.append({'target': target, 'candidate_ranks': [len(p)+1 for p in prefixes], 'k': cells})
    return grid


def ordered(times):
    if len({t.date() for t in times.values()}) != len(times):
        raise ValueError('Duplicate acquisition day')
    return sorted(times, key=times.get)


def coherence(start, rest, scans):
    # Ancillary scan times provide internal consistency only, not a separate source.
    names = [r['filename'] for r in scans]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError('Ambiguous scan table')
    times = [unique_time(scans, 'filename', name) for name in names]
    if any(t.utcoffset() != start.utcoffset() for t in times):
        raise ValueError('Incompatible clock bases')
    return {'same_day': start.date() == rest.date(),
            'different_calendar_fields': [k for k in ('year', 'month', 'day') if getattr(start, k) != getattr(rest, k)],
            'rest_within_two_hours_of_start': timedelta(0) <= rest-start <= timedelta(hours=2),
            'scan_rows': len(times), 'rows_on_rest_day': sum(t.date() == rest.date() for t in times),
            'rows_on_session_day': sum(t.date() == start.date() for t in times),
            'rest_first': min(times) == rest, 'within_two_hours': max(times)-min(times) <= timedelta(hours=2)}


def compare(cfg, inventory, review, get=fetch):
    latest = cfg['release']['commit']
    pins = {r['path']: r['sha256'] for r in inventory['ledger'] if r['path'].endswith('.tsv')}
    revisions, receipts = [], []
    first_session, first_rest = {}, {}

    def read(rev, path, key):
        raw = get(rev, path)
        digest = sha256(raw).hexdigest()
        if rev == latest and pins[path] != digest:
            raise ValueError('Release differs from inventory')
        receipts.append({'commit': rev, 'path': path, 'sha256': digest, 'bytes': len(raw)})
        return meta.table(raw.decode('utf-8-sig'), key)

    for rev in cfg['history']['commits']:
        days = read(rev, f'{SUBJECT}/{SUBJECT}_sessions.tsv', 'session_id')
        starts, rests, checks = {}, {}, {}
        for session in SESSIONS if rev == latest else SESSIONS[-3:]:
            image, path, _ = meta.run_paths(SUBJECT, session)
            scans = read(rev, path, 'filename')
            starts[session] = start = unique_time(days, 'session_id', session)
            rests[session] = rest = unique_time(scans, 'filename', image.split('/', 2)[2])
            checks[session] = coherence(start, rest, scans)
            if session in SESSIONS[-3:]:
                checks[session]['rest_unchanged_since_first'] = first_rest.setdefault(session, rest) == rest
                checks[session]['session_unchanged_since_first'] = first_session.setdefault(session, start) == start
        revisions.append({'commit': rev, 'session_order': ordered(starts), 'rest_order': ordered(rests),
                          'checks': checks})
    current = revisions[-1]
    if (current['commit'] != latest or current['rest_order'] != review['rest_order'] or len(receipts) != 19
            or inventory['day_axis'] != 'HOLD' or review['day_axis'] != 'HOLD'):
        raise ValueError('Incoherent evidence chain')
    s1, s2 = inventory['subjects']
    if (s1['subject'] != 'sub-MSC01' or s2['subject'] != SUBJECT or s1['distinct_bound_days'] != 10
            or s1['distinct_bound_days'] != len(s1['runs']) or not all(r['object_header_valid'] and
                r['date_evidence'] == 'scan+session' for r in s1['runs'])
            or sorted(r['ordinal'] for r in s1['runs']) != list(range(1, 11))):
        raise ValueError('Incomplete corroborated days')
    order = [r['session'] for r in sorted(s1['runs'], key=lambda r: r['ordinal'])]
    grids = {s1['subject']: history_grid(order, order), SUBJECT: history_grid(current['session_order'], current['rest_order'])}
    invariant = sum(c['invariant'] for g in grids.values() for day in g for c in day['k'].values())
    return {'revisions': revisions, 'receipts': receipts, 'candidate_histories': grids,
            'invariant_target_k': invariant, 'total_target_k': 48, 'scoring_authorized': False}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = meta.contract.pinned_json(PROTOCOL)
    inventory, review = (meta.contract.pinned_json(cfg['parents'][k]) for k in ('inventory', 'ordinal_review'))
    pins = {**inventory['code_sha256'], 'experiments/magi_hg_round/h0_l_msc_order_audit.py': review['source_sha256']}
    if any(sha256((meta.contract.ROOT / p).read_bytes()).hexdigest() != digest for p, digest in pins.items()):
        raise ValueError('Prior code changed')
    payload = {'protocol': PROTOCOL, 'day_axis': 'HOLD', 'image_body_bytes': 0, 'promotion': 'none',
               'source_sha256': sha256(meta.contract.ROOT.joinpath(__file__).read_bytes()).hexdigest()}
    with (meta.contract.ROOT / OUTPUT).open('x', encoding='utf-8') as stream:
        try:
            payload.update(compare(cfg, inventory, review), status='complete')
        except (KeyError, csv.Error, HTTPException, OSError, ValueError) as exc:
            payload.update(status='unresolved', error_type=type(exc).__name__)
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(payload['status'], payload.get('invariant_target_k'))


if __name__ == '__main__':
    main()
