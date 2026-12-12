"""Offline HNU1 receipt reconciliation; no signal, network, or calendar reconstruction."""
import csv
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from pathlib import Path
import re

from . import h1_cov_p_short_text as text
from . import h1_cov_p_short_hnu1 as inv
from .launch_contract import ROOT, pinned_json

RECEIPTS = {'path': 'results/magi_hg/h1_cov_p_short_hnu1_v1_text_receipts.json',
            'sha256': '1d289887a0d8312f52875f7f78a2399dfde4107885af88d3922d4636f69dc75a'}
OUT = ROOT / 'results/magi_hg/h1_cov_p_short_hnu1_v1_results.json'
COLUMNS = ['participant_id', 'session_id', 'retest_duration', 'retest_units']


def schedule(table, prefix):
    rows = csv.DictReader(StringIO(table), delimiter='\t')
    if rows.fieldnames != COLUMNS:
        raise ValueError('unexpected timing schema')
    entries = list(rows)
    if len(entries) != 10 or any(None in r or None in r.values() for r in entries):
        raise ValueError('invalid session rows')
    person = entries[0]['participant_id']
    if not re.fullmatch('[0-9]{7}', person) or any(r['participant_id'] != person for r in entries):
        raise ValueError('inconsistent table identity')
    first, *rest = entries
    if (first['retest_duration'] != '#' or first['retest_units'] != '#' or
            any(not re.fullmatch(r'ses-0*' + str(i), r['session_id']) for i, r in enumerate(entries, 1))):
        raise ValueError('invalid first visit or session labels')
    if any(r['retest_units'] != 'days' or not re.fullmatch('[0-9]+', r['retest_duration']) for r in rest):
        raise ValueError('incompatible duration units')
    offsets = (0, *(int(r['retest_duration']) for r in rest))
    if any(b <= a for a, b in zip(offsets, offsets[1:])):
        raise ValueError('duration not strictly increasing')
    return inv.digest(f'{prefix}sub-{person}/sub-{person}_sessions.tsv'), offsets


def diagnostic(offsets):
    """Conditional only: assume durations from visit one. No imputation for admission."""
    tested = compatible = 0
    for group in combinations(offsets, 4):
        tested += 1
        if max(d[3] for d in group) >= min(d[4] for d in group):
            continue
        if all(max(c)-min(c) <= 14 for c in zip(*(d[:4] for d in group))):
            compatible += 1
    return dict(assumptions='Post-inventory illustration only: cumulative elapsed days, all starts equal. Not observed or used for selection.',
                quartets=tested, compatible_if_equal_start=compatible,
                counterexample='Separate first visits by more than the largest within-person span: unchanged tables, no common cut.',
                certified_common_cut_people=None)


def analyze(tables, cfg, subset, receipts):
    people = cfg['cohort']['expected_people']
    if len(tables['sessions']) != people or len(tables['rest_json']) != 1:
        raise ValueError('incomplete text inventory')
    expected = {r['key_sha256']:r['sha256'] for r in receipts['ledger']}
    if len(expected) != people + 1:
        raise ValueError('duplicate or missing receipts')
    prefix = subset['prefix']
    def verify(key, body):
        if expected.pop(key, None) != inv.digest(body):
            raise ValueError('receipt mismatch')
    offsets = []
    for body in tables['sessions']:
        key, days = schedule(body, prefix)
        verify(key, body)
        offsets.append(days)
    sidecar, = tables['rest_json']
    verify(inv.digest(prefix+'task-rest_bold.json'), sidecar)
    meta = json.loads(sidecar)
    acquisition = {k:meta[k] for k in ('AcquisitionDuration','NumberofMeasurements','RepetitionTime',
                                        'TaskName','Manufacturer','ManufacturersModelName')}
    grid = cfg['grid']
    n = grid['nominal_frames']
    if (acquisition['TaskName'] != 'rest' or acquisition['RepetitionTime'] != grid['tr_seconds'] or
            acquisition['NumberofMeasurements'] != n or acquisition['AcquisitionDuration'] != '10:00'):
        raise ValueError('grid inconsistent with acquisition')
    last = grid['origins_after_leading_nss'][-1]
    return dict(acquisition=acquisition, fields=COLUMNS, unique_linked_tables=len(offsets),
                session_rows=sum(map(len,offsets)), missing_first_duration=len(offsets),
                positive_day_durations=sum(len(d)-1 for d in offsets), distinct_duration_profiles=len(set(offsets)),
                strictly_increasing_tables=len(offsets), nominal_history_nss_allowance=n-last,
                nominal_test_nss_allowance=n-last-grid['horizon_tr'],
                conditional=diagnostic(offsets), verified_ten_day_people=None,
                shared_clock_verified=False, eligible_group_size=None, prospective_specificity=None,
                status='HOLD', blockers=['no_shared_day_anchor_or_attestation', 'no_scan_time_crosswalk',
                    'individual_frame_count_continuity_nss_and_qc_not_verified', 'no_signal_authorization'],
                signal_authorized=False, signal_bytes=0, promotion='none', scored=False)


def archive(tables):
    cfg = inv.plan()
    subset = pinned_json(text.PIN)
    prior = pinned_json(subset['inventory'])
    receipts = pinned_json(RECEIPTS)
    if receipts['protocol'] != text.PIN or prior['protocol'] != inv.PIN:
        raise ValueError('receipt chain mismatch')
    result = analyze(tables, cfg, subset, receipts)
    result.update(schema='magi_hg.h1_cov_p_short.hnu1.results.v1', receipts=RECEIPTS,
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  requests=prior['requests']+receipts['requests'], bytes_charged=prior['bytes_charged']+receipts['bytes_read'])
    with OUT.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return result
