"""Public MSC metadata controls; no external requests or image data."""
import json

import pytest

from experiments.magi_hg_round import h0_l_msc_metadata as m


@pytest.fixture
def config():
    cfg = m.contract.pinned_json(m.PROTOCOL)
    return cfg, *(m.contract.pinned_json(cfg['parents'][k]) for k in ('protocol', 'result'))


def test_header_only_and_size_limits(config, monkeypatch):
    cfg, _, _ = config
    calls = []

    class Header:
        status = 200

        def __init__(self, *args, **kwargs):
            pass

        def request(self, method, path, headers):
            calls.append((method, path))

        def getresponse(self):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def close(self):
            pass

        def getheader(self, k, default=None):
            return '130000000' if k == 'Content-Length' else default

        def read(self, n):
            pytest.fail('Image or oversize response body requested')

    monkeypatch.setattr(m, 'HTTPSConnection', Header)
    src = m.Source(cfg)
    for path in src.allowed:
        if path.endswith('.nii.gz'):
            receipt, content = src.request(path)
            assert receipt['body_bytes'] == 0 and content is None
            with pytest.raises(ValueError):
                src.request(path)
    assert len(calls) == 20 and all(method == 'HEAD' for method, _ in calls)
    with pytest.raises(KeyError):
        src.request('participants.tsv')
    with pytest.raises(ValueError, match='cap'):
        src.request('README')


def test_scan_binding_requires_unique_full_date():
    day = '2020-01-03T23:45:11'
    header = 'filename\tacq_time\n'
    row = 'func/exact\t' + day + '\n'
    sessions = [{'session_id': 'a', 'acq_time': day}]
    for text in (None, header + row*2, header + row.replace('exact', 'other'),
                 header + row.replace(day, '23:45:11'), header + row.replace(day, 'n/a')):
        assert m.chronology('a', text, None, sessions, 'func/exact')[0] is None
    assert m.chronology('a', header + row, None, sessions, 'func/exact')[0].day == 3
    sidecar = json.dumps({'AcquisitionDateTime': '2020-01-04T12:13:14'})
    assert m.chronology('a', None, sidecar, [], 'func/exact')[0].day == 4
    assert m.chronology('a', header + row, sidecar, sessions, 'func/exact')[1] == 'conflicting_dates'


@pytest.mark.parametrize('case', ['ordered', 'same_day', 'missing', 'historic_changed', 'bad_license', 'no_time'])
def test_inventory_never_admits_labels_or_leaks_dates(config, case):
    cfg, prior, archive = config
    allowed = m.allowlist(cfg)
    original = {c['source']['url']: c['source'] for c in archive['stage0']['candidates']}

    def read(path):
        receipt = {'path': path, 'method': allowed[path], 'status': 200, 'body_bytes': 0}
        if path == 'dataset_description.json':
            return receipt, json.dumps({'License': 'restricted' if case == 'bad_license' else 'CC0'})
        if path.endswith('.nii.gz'):
            receipt.update(object_bytes=200, etag=path, version_id='version')
            if 'ses-func01/' in path and case != 'historic_changed':
                hist = original[cfg['transport']['root'] + path]
                receipt.update({k: hist[k] for k in ('object_bytes', 'etag', 'version_id')})
            return receipt, None
        if path.endswith('_bold.json') and case != 'missing':
            day = 1 if case == 'same_day' else 11 - int(path.split('/')[1][-2:])
            value = '00:10:10' if case == 'no_time' else f'2020-01-{day:02d}T00:10:10'
            return receipt, json.dumps({'AcquisitionDateTime': value, 'private_field': 'do_not_store'})
        receipt['status'] = 404
        return receipt, None

    result = m.inventory(*config, read)
    assert 'do_not_store' not in json.dumps(result) and '2020-01' not in json.dumps(result)
    if case == 'bad_license':
        assert len(result['ledger']) == 1 and result['day_axis'] == 'HOLD'
        return
    assert len(result['ledger']) == len(allowed) == 64
    if case == 'ordered':
        assert result['day_axis'].startswith('provisional')
        assert [r['ordinal'] for r in result['subjects'][0]['runs']] == list(range(10, 0, -1))
    else:
        assert result['day_axis'] == 'HOLD'
        assert all(r['ordinal'] is None for person in result['subjects'] for r in person['runs'])
