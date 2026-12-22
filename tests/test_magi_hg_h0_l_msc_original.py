"""Synthetic metadata, no access to publisher or images."""
from hashlib import sha1
import json

import pytest

from experiments.magi_hg_round import h0_l_msc_original as o


def archive(disagreement=False):
    tables = {'dataset_description.json': b'{"License":"PDDL"}'}
    for subject in ('sub-MSC01', 'sub-MSC02'):
        days = 'session_id\tacq_time\n'
        for i, session in enumerate(o.chronology.SESSIONS, 1):
            days += f'{session}\t2021-01-{i:02d}T00:00:00\n'
            path, scan, _ = o.meta.run_paths(subject, session)
            day = 11 if disagreement and subject == 'sub-MSC02' and i == 9 else i
            tables[scan] = (f'filename\tacq_time\n{path.split("/",2)[2]}\t2021-01-{day:02d}T00:10:00\n').encode()
        tables[f'{subject}/{subject}_sessions.tsv'] = days.encode()
    tree = {p: {'mode':'100644', 'type':'blob', 'size':len(v),
                'sha':sha1(f'blob {len(v)}\0'.encode()+v).hexdigest()} for p,v in tables.items()}
    return tree, tables


@pytest.mark.parametrize('disagreement', [True, False])
def test_archive_is_not_authority_to_assign_dates(disagreement):
    tree, tables = archive(disagreement)
    receipt = o.verify_calendar('tag', tree, ['PDDL'], lambda rev,p: tables[p])
    assert receipt['internally_coherent'] is not disagreement and '2021-01' not in json.dumps(receipt)
    assert receipt['subjects']['sub-MSC02']['disagreements'] == (['ses-func09'] if disagreement else [])
    assert len(receipt['receipts']) == 23


def test_wrong_release_or_non_text_entry_stops_before_body():
    tree, tables = archive()
    with pytest.raises(ValueError, match='license'):
        o.verify_calendar('tag', tree, ['CC0'], lambda rev,p: tables[p])
    with pytest.raises(ValueError, match='Unbound Git'):
        o.verify_calendar('tag', tree, ['PDDL'], lambda rev,p: tables[p].replace(b'01-', b'02-'))
    tree['dataset_description.json']['mode'] = '120000'
    with pytest.raises(ValueError, match='metadata entry'):
        o.verify_calendar('tag', tree, ['PDDL'], lambda *_: pytest.fail('dereferenced a link'))


@pytest.mark.parametrize('matches', [False, True])
def test_changed_links_require_key_comparison(matches):
    items = [{'method': 'HEAD', 'path': str(i)} for i in range(20)]
    tree = {row['path']: {'type': 'blob', 'mode': '120000', 'size': 147, 'sha': row['path']} for row in items}
    revised = {**tree, '18': {**tree['18'], 'sha': 'changed'}}
    calls = []
    def key(v):
        calls.append(v['sha'])
        return 'same' if matches else v['sha']
    result = o.compare_links([tree, revised, revised], {'ledger': items}, key)
    assert result['unchanged_across_releases'] == (20 if matches else 19)
    assert calls == ['18', 'changed']
    revised['18']['mode'] = '100644'
    with pytest.raises(ValueError, match='no image'):
        o.compare_links([tree, revised, revised], {'ledger': items}, lambda v: pytest.fail('unsafe GET'))


def test_tag_drift_aborts_before_tree_or_raw_access():
    cfg = o.meta.contract.pinned_json(o.PROTOCOL)
    prov = o.meta.contract.pinned_json(cfg['provenance'])
    class WrongTag:
        def api(self, path, cap):
            assert path.endswith('/tags')
            return [{'name': '00001', 'commit': {'sha': '0'*40}}], 100
    with pytest.raises(ValueError, match='historical tag'):
        o.crosswalk(cfg, prov, {}, [], WrongTag(), {}, {})
