"""Synthetic metadata only. No external calls or subject data."""
from datetime import date, timedelta
import json

from experiments.magi_hg_round import h1_cov_p_metadata as p


def _tables(sub, sessions, days):
    start = 'session_id\tacq_time\n'
    tables = {}
    for ses, number in zip(sessions, days, strict=True):
        instant = f'2035-02-{number:02d}T13:22:33'
        start += f'{ses}\t{instant}\n'
        image, path, _ = p.meta.run_paths(sub, ses)
        tables[path] = 'filename\tacq_time\n' + image.split('/', 2)[2] + '\t' + instant + '\n'
    tables[f'{sub}/{sub}_sessions.tsv'] = start
    return tables


def test_no_dates_and_no_order_inferred_from_id_or_nonrest_row():
    sessions = p.plan()['sessions']
    sub = 'synthetic'
    tables = _tables(sub, sessions, range(10, 0, -1))
    report, _ = p.calendar(sub, sessions, tables)
    assert report['within_person_order'] == sessions[::-1]
    assert '2035' not in json.dumps(report)
    path = p.meta.run_paths(sub, sessions[0])[1]
    good = tables[path]
    for changed, reason in [(good.replace('rest', 'memory'), 'unresolved_row'),
                            (good + good.splitlines(True)[1], 'unresolved_row'),
                            (good.replace('02-10', '02-11'), 'discordant_day'),
                            (good.replace('13:22:33', '13:22:33Z'), 'inconsistent_clock')]:
        tables[path] = changed
        report, axis = p.calendar(sub, sessions, tables)
        assert not axis and not report['within_person_order'] and report['issues'][sessions[0]] == reason
    report, axis = p.calendar(sub, sessions, _tables(sub, sessions, [1] + list(range(1, 10))))
    assert axis is None and report['issues']['axis'] == 'duplicate_day'


def test_common_close_is_strict_and_lag_is_checked_on_all_four_days():
    def axis(a, b):
        return ([date(2035, 1, 1) + timedelta(days=i) for i in range(a, a+4)] +
                [date(2035, 5, 1) + timedelta(days=i) for i in range(b, b+6)], None)
    axes = {'a':axis(0, 0), 'b':axis(14, 2), 'c':axis(15, 2), 'd':axis(1, 0)}
    assert p.common_cut(axes) == 4 and p.common_cut(axes, match_lag=True) == 3
    axes['b'][0][3] = axes['a'][0][4]
    assert p.common_cut(axes) == 3
    assert p.common_cut({}) == 0


def test_good_metadata_alone_never_unlocks_signals_and_no_body_for_derivatives():
    cfg = p.plan()
    jobs = p.requests(cfg)
    assert len(jobs) == len(set(jobs)) == 253
    assert sum(m == 'HEAD' for m, _ in jobs) == 160
    assert all('MSC01' not in path and 'MSC02' not in path for _, path in jobs)
    tables = {}
    for sub in cfg['subjects']:
        tables.update(_tables(sub, cfg['sessions'], range(1, 11)))
    def response(job):
        method, path = job
        rec = dict(method=method, path=path, status=200, body_bytes=0)
        if method == 'HEAD':
            assert '_task-rest_' in path
            return dict(rec, etag_md5=path), None
        assert not path.endswith(('.nii', '_timeseries.tsv'))
        if path == 'dataset_description.json':
            return dict(rec, sha256=cfg['release']['description_sha256']), '{"License":"CC0"}'
        if path == 'README':
            return dict(rec, sha256=cfg['release']['readme_sha256']), 'clock'
        return rec, tables.get(path, '')
    result = p.execute(cfg, response)
    assert result['hypothetical_geometry']['max_with_headers_and_lag'] == 8
    assert 'no_verified_shared_clock' in result['blockers']
    assert result['prospective_specificity'] is None and not result['signal_authorized']
    assert '2035-02' not in json.dumps(result) and '13:22' not in json.dumps(result)
    failed = p.execute(cfg, lambda job: ({'body_bytes':0}, None))
    assert failed['status'] == 'stopped_license_or_release' and len(failed['ledger']) == 1
