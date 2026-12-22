import json
from urllib.parse import parse_qs, urlsplit

import pytest

from experiments.magi_hg_round import h1_cov_p_short_hnu1 as audit


CFG = audit.plan()
ROOT = CFG['access']['root']
SITE = ROOT + 'RawDataBIDS/HNU_1/'


def page(prefix, keys=(), groups=(), token=None):
    entries = ''.join(f'<Contents><Key>{k}</Key><Size>50</Size><ETag>e{i}</ETag></Contents>'
                      for i, k in enumerate(keys))
    dirs = ''.join(f'<CommonPrefixes><Prefix>{g}</Prefix></CommonPrefixes>' for g in groups)
    delimiter = '' if prefix == SITE else '<Delimiter>/</Delimiter>'
    next_token = f'<NextContinuationToken>{token}</NextContinuationToken>' if token else ''
    return (f'<ListBucketResult xmlns="{audit.NS[1:-1]}"><Name>fcp-indi</Name><Prefix>{prefix}</Prefix>'
            f'{delimiter}<KeyCount>{len(groups)+len(keys)}</KeyCount>{entries}{dirs}'
            f'<IsTruncated>{str(bool(token)).lower()}</IsTruncated>{next_token}</ListBucketResult>').encode()


def test_nominal_run_fits_without_crossing_pairs_or_assuming_nss():
    g = CFG['grid']
    origins = g['origins_after_leading_nss']
    indices = [i for o in origins for i in range(o-g['context_tr'], o+g['horizon_tr'])]
    assert len(set(indices)) == len(indices) == 272 and min(indices) >= 0
    assert max(indices) < g['nominal_frames']-23 and max(indices) >= g['nominal_frames']-24
    assert g['baseline_days']*len(origins)*(g['context_tr']-1) == 928


def test_paginated_listing_never_requests_subject_files_or_other_sites(monkeypatch):
    reader = audit.Reader(CFG['access'])
    group = ROOT + 'RawDataBIDS/'
    names = [SITE+f'sub-789123/ses-{j}/func/sub-789123_ses-{j}_task-rest_bold.nii.gz' for j in range(10)]
    def get(url, kind):
        if kind == 'catalog':
            return None
        params = parse_qs(urlsplit(url).query)
        prefix, = params['prefix']
        if prefix == ROOT:
            return page(ROOT, groups=[group, ROOT+'Outputs/'])
        if prefix == group:
            return page(group, groups=[SITE, group+'HNU_2/'])
        assert prefix == SITE and 'delimiter' not in params
        if 'continuation-token' not in params:
            return page(SITE, keys=names[:5], token='sensitive')
        assert params['continuation-token'] == ['sensitive']
        return page(SITE, keys=names[5:]+[SITE+'sub-789123/sub-789123_sessions.tsv'])
    monkeypatch.setattr(reader, 'get', get)
    report, candidates = audit.inventory(CFG, reader)
    assert len(candidates) == 1 and report['axes'][-1]['ten_single_run_labels'] == 1
    assert report['verified_days'] is None and report['certified_common_cut_people'] is None
    assert not report['signal_authorized']
    assert all(s not in json.dumps(report) for s in ('sensitive','789123','HNU_2'))


def test_wrong_site_incomplete_or_duplicate_objects_fail_closed(monkeypatch):
    reader = audit.Reader(CFG['access'])
    for data in (page(SITE, keys=[ROOT+'HNU_2/bad']), page(SITE, token='cycle'),
                 page(SITE, keys=[SITE+'echo']*2), page(ROOT)):
        monkeypatch.setattr(reader, 'get', lambda *_: data)
        with pytest.raises(ValueError):
            audit.listing(reader, SITE, site=True)
    for prefix in (ROOT+'Outputs/HNU_1/', ROOT+'HNU_2/', ROOT+'HNU_10/'):
        with pytest.raises(ValueError, match='group|site'):
            audit.listing(reader, prefix, site=True)


def test_extra_run_is_not_an_extra_day():
    files = {SITE+f'0025000/session_{j}/func/rest_1.nii.gz':(60,'tag') for j in range(10)}
    files[SITE+'0025000/session_1/func/rest_2.nii.gz'] = (90, 'tag2')
    stats = audit.summarize(files, SITE)
    assert stats['rest_sessions'] == 10 and not stats['ten_single_run_labels']
    assert audit.classify('sub-01_task-rest_events.tsv') == 'other_metadata'
    assert audit.classify('sub-01_task-rest_bold.nii.gz.tar.gz') == 'archive'
