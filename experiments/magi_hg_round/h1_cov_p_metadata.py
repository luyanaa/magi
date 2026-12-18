"""H1-Cov-P stage 0. Anonymous metadata GET and derivative HEAD only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from hashlib import sha256
from http.client import HTTPSConnection, HTTPException
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from . import h0_l_msc_metadata as meta
from . import launch_contract as contract

PROTOCOL = {'path': 'results/magi_hg/h1_cov_p_v1_protocol.json',
            'sha256': 'f9133b659895e57f8c09a32e5b9340c86e41111cd78e1892b49c514cbd640c1f'}
OUT = contract.ROOT / 'results/magi_hg/h1_cov_p_v1_metadata.json'


def plan():
    cfg = contract.pinned_json(PROTOCOL)
    contract.pinned_json(cfg['prior'])
    return cfg


def requests(cfg):
    access = cfg['access']
    jobs = [('GET', p) for p in access['root_files']]
    for sub in cfg['subjects']:
        jobs.append(('GET', f'{sub}/{sub}_sessions.tsv'))
        for ses in cfg['sessions']:
            jobs.append(('GET', meta.run_paths(sub, ses)[1]))
            for suffix in access['suffixes']:
                jobs.append(('HEAD', access['head_paths'].format(sub=sub, ses=ses, suffix=suffix)))
    # Reserve the full body limit per GET up front, including failed transfers.
    if (len(set(jobs)) != len(jobs) or len(jobs) > access['max_requests'] or
            sum(method == 'GET' for method, _ in jobs) * access['max_per_text'] > access['max_text_bytes']):
        raise ValueError('invalid request budget')
    return jobs


def _read(spec, job):
    method, path = job
    url = urlsplit(spec[method.lower() + '_root'] + path)
    rec = dict(method=method, path=path, status=None, body_bytes=0)
    conn = HTTPSConnection(url.hostname, timeout=30)
    try:
        conn.request(method, url.path, headers={'Accept-Encoding': 'identity'})
        with conn.getresponse() as response:
            rec['status'] = response.status
            if response.status != 200:
                return rec, None
            size = response.getheader('Content-Length')
            if method == 'HEAD':
                etag = response.getheader('ETag', '')
                if not (size and size.isdecimal() and int(size) > 0 and re.fullmatch(r'"[0-9a-f]{32}"', etag)):
                    rec['error'] = 'invalid_header'
                else:
                    rec.update(object_bytes=int(size), etag_md5=etag[1:-1], version=response.getheader('x-amz-version-id'))
                return rec, None
            limit = spec['max_per_text']
            if (response.getheader('Content-Encoding', 'identity') != 'identity' or
                    (size is not None and (not size.isdecimal() or not 0 < int(size) <= limit))):
                rec['error'] = 'invalid_text_header'
                return rec, None
            raw = response.read(limit)
            rec['body_bytes'] = len(raw)
            if not raw or (len(raw) != int(size) if size is not None else len(raw) == limit):
                rec['error'] = 'invalid_text_length'
                return rec, None
            rec['sha256'] = sha256(raw).hexdigest()
            return rec, raw.decode('utf-8-sig')
    except (OSError, HTTPException, UnicodeError) as exc:
        rec['error'] = type(exc).__name__
        return rec, None
    finally:
        conn.close()


def _instant(rows, field, name):
    matches = [r for r in rows if r[field] == name]
    if len(matches) != 1 or None in matches[0] or None in matches[0].values():
        raise ValueError('missing or duplicate row')
    value = matches[0].get('acq_time')
    if meta.iso_day(value) is None:
        raise ValueError('incomplete date')
    return datetime.fromisoformat(value)


def calendar(sub, sessions, tables):
    """Return only QC codes and within-person ranks for export; keep clocks in memory."""
    try:
        rows = meta.table(tables.get(f'{sub}/{sub}_sessions.tsv'), 'session_id')
    except (ValueError, csv.Error):
        rows = []
    flags, days, zones = {}, {}, set()
    for ses in sessions:
        image, scans, _ = meta.run_paths(sub, ses)
        try:
            a = _instant(rows, 'session_id', ses)
            b = _instant(meta.table(tables.get(scans), 'filename'), 'filename', image.split('/', 2)[2])
        except (ValueError, csv.Error):
            flags[ses] = 'unresolved_row'
            continue
        if a.utcoffset() != b.utcoffset():
            flags[ses] = 'inconsistent_clock'
        elif a.date() != b.date():
            flags[ses] = 'discordant_day'
        else:
            days[ses] = b.date()
            zones.add(b.utcoffset())
    if len(zones) > 1:
        flags['axis'] = 'mixed_clock'
    if len(set(days.values())) != len(days):
        flags['axis'] = 'duplicate_day'
    order = sorted(days, key=days.get) if not flags else []
    report = dict(issues=flags, agreeing_runs=len(days), within_person_order=order)
    return report, ([days[k] for k in order], next(iter(zones))) if order else None


def common_cut(calendars, *, match_lag=False):
    """Largest joint cohort under a hypothetical shared clock. No times exported."""
    from itertools import combinations
    for size in range(len(calendars), 0, -1):
        for group in combinations(sorted(calendars), size):
            axes = [calendars[s] for s in group]
            if len({zone for _, zone in axes}) != 1:
                continue
            dates = [d for d, _ in axes]
            if max(d[3] for d in dates) >= min(d[4] for d in dates):
                continue
            if match_lag and any((max(col) - min(col)).days > 14 for col in zip(*(d[:4] for d in dates))):
                continue
            return size
    return 0


def _clock_leads(text):
    patterns = {'date_shift_or_mask': r'anonym|de.?ident|obfuscat|shift|defac|scrub|offset',
                'date_or_clock': r'\bdates?\b|clock|acq_time|timestamps?|calendar|chronolog',
                'preservation_or_correction': r'preserv|unchanged|corrected|revised|across (subjects|participants)'}
    return [k for k, pattern in patterns.items() if re.search(pattern, text, re.I)]


def _inventory(cfg, ledger, tables):
    spec = cfg['access']
    headers = {r['path']: r for r in ledger if r['method'] == 'HEAD' and 'etag_md5' in r}
    people, axes, complete = {}, {}, {}
    for sub in cfg['subjects']:
        report, axis = calendar(sub, cfg['sessions'], tables)
        files = [r for k, r in headers.items() if k.startswith(sub + '/')]
        report['valid_headers'] = len(files)
        people[sub] = report
        if axis:
            axes[sub] = axis
            if len(files) == 20 and len({r['etag_md5'] for r in files}) == 20:
                complete[sub] = axis
    leads = {p: _clock_leads(tables[p]) for p in spec['root_files'] if p in tables}
    geometry = dict(coherent_people=len(axes), complete_people=len(complete),
                    max_common_cut=common_cut(axes), max_with_headers=common_cut(complete),
                    max_with_headers_and_lag=common_cut(complete, match_lag=True))
    blocks = ['no_verified_shared_clock', 'no_raw_derivative_crosswalk', 'motion_and_scanner_qc_unverified',
              'no_prospective_acquisition_log', 'no_signal_authorization']
    if geometry['max_with_headers_and_lag'] < cfg['minimum_people']:
        blocks.append('insufficient_joint_cut_even_if_clock_comparable')
    if any(r['status'] not in (200, 403, 404) or 'error' in r for r in ledger):
        blocks.append('transport_or_header_error')
    return dict(status='metadata_complete_hold', people=people, release_text_leads=leads,
                valid_headers=len(headers), distinct_etags=len({r['etag_md5'] for r in headers.values()}),
                hypothetical_geometry=geometry, blockers=blocks)


def execute(cfg, request):
    jobs = requests(cfg)
    ledger, tables = [], {}
    def collect(pair):
        rec, text = pair
        ledger.append(rec)
        if text is not None:
            tables[rec['path']] = text
    release = cfg['release']
    collect(request(jobs[0]))
    if (ledger[0].get('sha256') != release['description_sha256'] or
            json.loads(tables['dataset_description.json']).get('License') != release['license']):
        info = dict(status='stopped_license_or_release')
    else:
        collect(request(jobs[1]))
        if ledger[1].get('sha256') != release['readme_sha256']:
            info = dict(status='stopped_readme_pin')
        else:
            with ThreadPoolExecutor(max_workers=cfg['access']['workers']) as pool:
                for pair in pool.map(request, jobs[2:]):
                    collect(pair)
            info = _inventory(cfg, ledger, tables)
    return dict(info, ledger=ledger, text_bytes=sum(r['body_bytes'] for r in ledger),
                signal_bytes=0, signal_authorized=False, prospective_specificity=None,
                scored=False, promotion='none')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata-once', required=True, action='store_true')
    parser.parse_args()
    cfg = plan()
    pins = {Path(m.__file__).name: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (contract, meta)}
    pins[Path(__file__).name] = sha256(Path(__file__).read_bytes()).hexdigest()
    with OUT.open('x') as stream:
        report = execute(cfg, lambda job: _read(cfg['access'], job))
        report.update(schema='magi_hg.h1_cov_p.metadata.v1', protocol=PROTOCOL, code_sha256=pins)
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(report['status'], len(report['ledger']), report['text_bytes'], report.get('hypothetical_geometry'))


if __name__ == '__main__':
    main()
