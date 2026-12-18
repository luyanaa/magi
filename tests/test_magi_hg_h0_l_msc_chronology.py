"""Synthetic tables only: order reversal is not authority to choose a calendar."""
from datetime import datetime
from hashlib import sha256
import json

import pytest

from experiments.magi_hg_round import h0_l_msc_chronology as c


def test_reversed_revisits_exclude_each_other_even_if_evaluated_sequentially():
    seq = c.SESSIONS
    grid = c.history_grid(seq, (*seq[:-2], seq[-1], seq[-2]))
    for day in grid[-2:]:
        assert set(day['candidate_ranks']) == {9, 10}
        assert day['k']['0']['invariant']
        for k in (1, 2, 4):
            cell = day['k'][str(k)]
            assert not cell['invariant']
            assert cell['common_predecessors_only'] == list(seq[8-k:8])
    assert grid[0]['k']['4']['rest_axis'] == list(seq[:4])
    assert grid[1]['k']['4']['session_axis'] == list(seq[1:5])
    assert grid[-2]['k']['1']['rest_axis'] == [seq[-1]]
    assert grid[-1]['k']['1']['session_axis'] == [seq[-2]]


def test_incomplete_or_ambiguous_history_stops():
    s = c.SESSIONS
    for order in (s[:-1], s[:-1]+s[-2:-1], s[::-1], (s[1],s[0],*s[2:])):
        with pytest.raises(ValueError):
            c.history_grid(s, order)
    with pytest.raises(ValueError):
        c.ordered({'a': datetime(2020, 5, 5, 0), 'b': datetime(2020, 5, 5, 23)})


def test_coherence_does_not_treat_one_outlier_as_whole_session_shift():
    rows = [{'filename': 'rest', 'acq_time': '2020-04-30T00:00:00'},
            {'filename': 'other', 'acq_time': '2020-03-30T00:45:00'}]
    d = c.coherence(datetime(2020, 3, 30), datetime(2020, 4, 30), rows)
    assert not d['same_day'] and d['different_calendar_fields'] == ['month']
    assert d['rows_on_rest_day'] == d['rows_on_session_day'] == 1
    assert not d['within_two_hours'] and not d['rest_first']


def test_metadata_history_distinguishes_revised_rest_rows_and_rejects_drift():
    cfg = c.meta.contract.pinned_json(c.PROTOCOL)
    inv = c.meta.contract.pinned_json(cfg['parents']['inventory'])
    old = c.meta.contract.pinned_json(cfg['parents']['ordinal_review'])
    earliest = cfg['history']['commits'][0]
    def fixture(rev, path):
        if path.endswith('_sessions.tsv'):
            return ('session_id\tacq_time\n' + ''.join(f'{s}\t2020-01-{i:02d}T00:00:00\n'
                                                   for i, s in enumerate(c.SESSIONS, 1))).encode()
        s = path.split('/')[1]
        i = 11 if s.endswith('09') and rev != earliest else int(s[-2:])
        name = c.meta.run_paths(c.SUBJECT, s)[0].split('/', 2)[2]
        return f'filename\tacq_time\n{name}\t2020-01-{i:02d}T00:02:00\n'.encode()
    with pytest.raises(ValueError, match='inventory'):
        c.compare(cfg, inv, old, fixture)
    for row in inv['ledger']:
        if row['path'].endswith('.tsv'):
            row['sha256'] = sha256(fixture(cfg['release']['commit'], row['path'])).hexdigest()
    result = c.compare(cfg, inv, old, fixture)
    assert not result['revisions'][-1]['checks']['ses-func09']['rest_unchanged_since_first']
    assert result['invariant_target_k'] == 42 and not result['scoring_authorized']
    assert '2020-01' not in json.dumps(result)
