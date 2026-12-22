"""Public MSC preparation: exact metadata only; never request an image body."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from hashlib import sha256
from http.client import HTTPSConnection, HTTPException
from io import StringIO
import json
from threading import Lock
from urllib.parse import urlsplit

from . import launch_contract as contract

PROTOCOL = {'path': 'results/magi_hg/h0_l_msc_metadata_v1_protocol.json',
            'sha256': '06f9b9f8faa416dbcc7f4ad8ca19a055f1ff9cb4b82d7777333b0a3d4d929401',
            'commit': '4bdd448a776ef7c6f04fdbd21180eb2d7e0826bc'}
SOURCES = ('experiments/magi_hg_round/launch_contract.py', 'experiments/magi_hg_round/h0_l_msc_metadata.py',
           'tests/test_magi_hg_h0_l_msc_metadata.py')


def run_paths(subject, session):
    base = f'{subject}/{session}/'
    stem = f'{subject}_{session}'
    rest = f'func/{stem}_task-rest_bold'
    return base + rest + '.nii.gz', base + stem + '_scans.tsv', base + rest + '.json'


def allowlist(cfg):
    paths = {'dataset_description.json': 'GET', 'README': 'GET'}
    for subject in cfg['subjects']:
        paths[f'{subject}/{subject}_sessions.tsv'] = 'GET'
        for session in cfg['sessions']:
            image, scans, sidecar = run_paths(subject, session)
            paths.update({image: 'HEAD', scans: 'GET', sidecar: 'GET'})
    return paths


class Source:
    def __init__(self, cfg):
        self.spec = cfg['transport']
        self.root = urlsplit(self.spec['root'])
        self.allowed = allowlist(cfg)
        self.seen = set()
        self.remaining = self.spec['max_total_body_bytes']
        self.lock = Lock()

    def request(self, path):
        method = self.allowed[path]
        with self.lock:
            if path in self.seen or len(self.seen) >= self.spec['max_requests']:
                raise ValueError('Repeated request or cap exceeded')
            self.seen.add(path)
        receipt = {'path': path, 'method': method, 'status': None, 'body_bytes': 0}
        conn = HTTPSConnection(self.root.hostname, timeout=self.spec['timeout_s'])
        try:
            conn.request(method, self.root.path + path, headers={'Accept-Encoding': 'identity'})
            with conn.getresponse() as response:
                receipt['status'] = response.status
                if response.status != 200:
                    return receipt, None
                size = response.getheader('Content-Length', '')
                if not size.isdecimal() or response.getheader('Content-Encoding', 'identity') != 'identity':
                    receipt['error'] = 'unbounded_or_encoded'
                    return receipt, None
                n = int(size)
                receipt.update(object_bytes=n, etag=response.getheader('ETag'),
                               version_id=response.getheader('x-amz-version-id'))
                if method == 'HEAD':
                    return receipt, None
                with self.lock:
                    if n > min(self.remaining, self.spec['max_object_body_bytes']):
                        self.remaining = 0
                        raise ValueError('Metadata byte cap exceeded')
                    self.remaining -= n
                body = response.read(n)
                receipt['body_bytes'] = len(body)
                if len(body) != n:
                    receipt['error'] = 'truncated'
                    return receipt, None
                receipt['sha256'] = sha256(body).hexdigest()
                return receipt, body.decode('utf-8-sig')
        except (OSError, HTTPException, UnicodeError) as exc:
            receipt['error'] = type(exc).__name__
            return receipt, None
        finally:
            conn.close()


def iso_day(value):
    if not isinstance(value, str) or value in ('', 'n/a') or len(value) < 19 or value[10] != 'T':
        return None
    try:
        return datetime.fromisoformat(value).date()
    except ValueError:
        return None


def table(text, field):
    if text is None:
        return []
    rows = csv.DictReader(StringIO(text), delimiter='\t', strict=True)
    if not rows.fieldnames or field not in rows.fieldnames or len(set(rows.fieldnames)) != len(rows.fieldnames):
        raise ValueError('Ambiguous metadata columns')
    return list(rows)


def chronology(session, scans, sidecar, session_rows, relative):
    scan = [r for r in table(scans, 'filename') if r['filename'] == relative]
    day_rows = [r for r in session_rows if r['session_id'] == session]
    if len(scan) > 1 or len(day_rows) > 1:
        return None, 'ambiguous_rows'
    obj = json.loads(sidecar) if sidecar is not None else {}
    if not isinstance(obj, dict):
        raise ValueError('Malformed sidecar')
    dates = {name: day for name, day in (
        ('scan', iso_day(scan[0].get('acq_time')) if scan else None),
        ('sidecar', iso_day(obj.get('AcquisitionDateTime'))),
        ('session', iso_day(day_rows[0].get('acq_time')) if day_rows else None)) if day is not None}
    if len(set(dates.values())) > 1:
        return None, 'conflicting_dates'
    if 'scan' not in dates and 'sidecar' not in dates:
        return None, 'no_run_date'
    return next(iter(dates.values())), '+'.join(dates)


def inventory(cfg, previous, archive, request):
    msc = previous['sources']['msc']
    if cfg['transport']['root'] != msc['root'] or cfg['subjects'] != msc['candidate_order'][:2]:
        raise ValueError('Source boundary changed')
    old = {v['source']['url']: v['source'] for v in archive['stage0']['candidates']}
    first, body = request('dataset_description.json')
    ledger = [first]
    result = {'ledger': ledger, 'subjects': [], 'day_axis': 'HOLD', 'image_body_bytes': 0,
              'promotion': 'none', 'scored': False}
    try:
        license_id = json.loads(body).get('License') if body else None
    except (ValueError, AttributeError):
        license_id = None
    if license_id not in msc['open_licenses']:
        return dict(result, status='stopped_unverified_license')
    result['license'] = license_id
    ledger.append(request('README')[0])
    cap = previous['transport']['max_raw_gzip_bytes_each']
    identities = set()
    n_headers, total = 0, 0
    for subject in cfg['subjects']:
        header, text = request(f'{subject}/{subject}_sessions.tsv')
        ledger.append(header)
        try:
            session_rows = table(text, 'session_id')
        except (ValueError, csv.Error):
            header['error'] = 'invalid_session_table'
            session_rows = []
        rows, dates = [], []
        with ThreadPoolExecutor(max_workers=cfg['transport']['max_parallel']) as pool:
            for session in cfg['sessions']:
                paths = run_paths(subject, session)
                (head, _), (scan, scans), (side, sidecar) = pool.map(request, paths)
                ledger.extend([head, scan, side])
                match = None
                if session == 'ses-func01':
                    historic = old[msc['root'] + paths[0]]
                    match = all(head.get(k) == historic[k] for k in ('object_bytes', 'etag', 'version_id'))
                valid = bool(head['status'] == 200 and head.get('etag') and head.get('version_id')
                             and 0 < head['object_bytes'] <= cap and match is not False)
                if valid:
                    n_headers += 1
                    total += head['object_bytes']
                    identities.add((head['etag'], head['object_bytes']))
                try:
                    date, evidence = chronology(session, scans, sidecar, session_rows, paths[0].split('/', 2)[2])
                except (ValueError, csv.Error):
                    scan['error'] = 'invalid_run_metadata'
                    date, evidence = None, 'malformed'
                dates.append(date if valid else None)
                rows.append({'session': session, 'object_header_valid': valid, 'h0_t_match': match,
                             'date_evidence': evidence, 'ordinal': None})
        ordered = sorted({day for day in dates if day is not None})
        if len(ordered) == len(rows):
            for row, date in zip(rows, dates, strict=True):
                row['ordinal'] = ordered.index(date) + 1
        result['subjects'].append({'subject': subject, 'runs': rows, 'distinct_bound_days': len(ordered)})
    errors = sum(v['status'] not in (200, 403, 404) or 'error' in v for v in ledger)
    result.update(status='transport_or_parse_error' if errors else 'inventory_complete', errors=errors,
                  valid_headers=n_headers, distinct_object_fingerprints=len(identities),
                  bounded_image_bytes=total, metadata_bytes=sum(v['body_bytes'] for v in ledger))
    if not errors and n_headers == len(identities) == 20 and all(v['distinct_bound_days'] == 10 for v in result['subjects']):
        result['day_axis'] = 'provisional_pending_release_and_raw_hashes'
    return result


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = contract.pinned_json(PROTOCOL)
    prior, archive = (contract.pinned_json(cfg['parents'][key]) for key in ('protocol', 'result'))
    payload = {'schema': 'magi_hg.h0_l.msc.metadata.result.v1', 'protocol': PROTOCOL,
               'code_sha256': {p: sha256((contract.ROOT / p).read_bytes()).hexdigest() for p in SOURCES}}
    with (contract.ROOT / cfg['result']).open('x', encoding='utf-8') as stream:
        try:
            payload.update(inventory(cfg, prior, archive, Source(cfg).request))
        except ValueError as exc:
            payload.update(status='failed_closed', day_axis='HOLD', failure=str(exc), promotion='none')
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(payload['status'], payload['day_axis'], payload.get('valid_headers'))


if __name__ == '__main__':
    main()
