"""Explain the MSC02 func09 date conflict, without changing metadata v1 HOLD.

Separate provenance review: exactly 11 previously hashed TSV objects, anonymous
GET once each, max 16 KiB total. No image calls, dates, offsets or absolute
clock values in output. Only the matched rest row is used from each scan table.
"""
import argparse
from datetime import datetime, timedelta
from hashlib import sha256
import json

from . import h0_l_msc_metadata as meta

PARENT = {'path': 'results/magi_hg/h0_l_msc_metadata_v1_results.json',
          'sha256': '143939567b84915074b905943ecaf5a3f679071912614acb27fe35d7b4b67b3c'}
OUTPUT = 'results/magi_hg/h0_l_msc_order_audit_v1_results.json'
SUBJECT = 'sub-MSC02'


def unique_time(rows, key, value):
    matches = [r.get('acq_time') for r in rows if r[key] == value]
    if len(matches) != 1 or meta.iso_day(matches[0]) is None:
        raise ValueError('Unbound or incomplete timestamp')
    return datetime.fromisoformat(matches[0])


def audit(cfg, parent, request):
    pins = {r['path']: r for r in parent['ledger'] if r['path'].startswith(SUBJECT + '/') and r['path'].endswith('.tsv')}
    if parent['day_axis'] != 'HOLD' or len(pins) != 11 or sum(r['body_bytes'] for r in pins.values()) > 16384:
        raise ValueError('Unexpected inventory')
    receipts = []

    def fetch(path, field):
        pin = pins.pop(path)
        receipt, text = request(path)
        if receipt != pin or text is None:
            raise ValueError('Changed or unavailable metadata')
        receipts.append(receipt)
        return meta.table(text, field)

    table = fetch(f'{SUBJECT}/{SUBJECT}_sessions.tsv', 'session_id')
    session_days, rest_days, mismatches = {}, {}, []
    for session in cfg['sessions']:
        image, scans, _ = meta.run_paths(SUBJECT, session)
        start = unique_time(table, 'session_id', session)
        rest = unique_time(fetch(scans, 'filename'), 'filename', image.split('/', 2)[2])
        if start.utcoffset() != rest.utcoffset():
            raise ValueError('Incomparable clock bases')
        session_days[session], rest_days[session] = start.date(), rest.date()
        if start.date() != rest.date():
            mismatches.append({'session': session, 'next_calendar_day': rest.date()-start.date() == timedelta(days=1),
                               'within_two_hours_after_start': timedelta(0) < rest-start <= timedelta(hours=2)})
    unique = len(set(rest_days.values())) == len(set(session_days.values())) == 10
    order = sorted(rest_days, key=rest_days.get) if unique else []
    return {'verified_objects': len(receipts), 'metadata_bytes': sum(r['body_bytes'] for r in receipts),
            'disagreements': mismatches, 'distinct_rest_days': len(set(rest_days.values())),
            'distinct_session_days': len(set(session_days.values())), 'rest_order': order,
            'identical_order': unique and order == sorted(session_days, key=session_days.get)}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    parent = meta.contract.pinned_json(PARENT)
    cfg = meta.contract.pinned_json(meta.PROTOCOL)
    for path, expected in parent['code_sha256'].items():
        if sha256((meta.contract.ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError('Metadata code changed')
    cfg['transport'].update(max_total_body_bytes=16384, max_object_body_bytes=2048, max_requests=11)
    src = meta.Source(cfg)
    src.allowed = {p: method for p, method in src.allowed.items() if p.startswith(SUBJECT + '/') and p.endswith('.tsv')}
    result = {'parent': PARENT, 'source_sha256': sha256(meta.contract.ROOT.joinpath(__file__).read_bytes()).hexdigest(),
              'day_axis': 'HOLD', 'image_body_bytes': 0, 'promotion': 'none'}
    with (meta.contract.ROOT / OUTPUT).open('x', encoding='utf-8') as stream:
        try:
            result.update(audit(cfg, parent, src.request), status='review_complete')
        except (ValueError, KeyError):
            result.update(status='unresolved')
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(result)


if __name__ == '__main__':
    main()
