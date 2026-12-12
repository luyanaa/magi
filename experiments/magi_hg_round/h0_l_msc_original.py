"""Immutable earliest MSC calendar. No swapping dates between different objects."""
import argparse
import csv
from hashlib import sha1, sha256
from http.client import HTTPException
import json

from . import h0_l_msc_chronology as chronology
from . import h0_l_msc_metadata as meta
from . import h0_l_msc_snapshot as snapshot
from .h0_l_msc_order_audit import unique_time

PROTOCOL = {'path': 'results/magi_hg/h0_l_msc_original_v1_protocol.json',
            'sha256': 'fcadf1212aad385aedfb286322adc965051782101704b4df03054dc74e00fae4',
            'commit': '50faa1f106f11f4bd3c7044c86816a604d7ab0a4'}


def verify_calendar(revision, tree, licenses, get=chronology.fetch):
    receipts = []

    def text(path):
        entry = tree[path]
        if entry['mode'] != '100644' or entry['type'] != 'blob' or not 0 < entry['size'] <= 4096:
            raise ValueError('Unexpected metadata entry')
        body = get(revision, path)
        git_id = sha1(f'blob {len(body)}\0'.encode() + body).hexdigest()
        if len(body) != entry['size'] or git_id != entry['sha']:
            raise ValueError('Unbound Git metadata')
        receipts.append({'path': path, 'git_blob': git_id, 'sha256': sha256(body).hexdigest(), 'bytes': len(body)})
        return body.decode('utf-8-sig')

    license_id = json.loads(text('dataset_description.json'))['License']
    if license_id not in licenses:
        raise ValueError('Unverified archival license')
    subjects = {}
    for subject in ('sub-MSC01', 'sub-MSC02'):
        sessions = meta.table(text(f'{subject}/{subject}_sessions.tsv'), 'session_id')
        starts, rests = {}, {}
        for session in chronology.SESSIONS:
            image, scans, _ = meta.run_paths(subject, session)
            starts[session] = unique_time(sessions, 'session_id', session)
            rests[session] = unique_time(meta.table(text(scans), 'filename'), 'filename', image.split('/', 2)[2])
        disagreements = [s for s, start in starts.items()
                         if (start.date(), start.utcoffset()) != (rests[s].date(), rests[s].utcoffset())]
        subjects[subject] = {'session_order': chronology.ordered(starts), 'rest_order': chronology.ordered(rests),
                             'disagreements': disagreements}
    return {'receipts': receipts, 'license': license_id, 'subjects': subjects,
            'internally_coherent': not any(v['disagreements'] for v in subjects.values())}


def compare_links(trees, inventory, read_key):
    """Equal Git IDs prove equal link text. Different links require comparing annex keys."""
    images = [r for r in inventory['ledger'] if r['method'] == 'HEAD']
    if len(images) != 20 or len({r['path'] for r in images}) != 20 or len(trees) != 3:
        raise ValueError('Incomplete rest panel or releases')
    rows = []
    keys = {}
    for receipt in images:
        path = receipt['path']
        nodes = [tree[path] for tree in trees]
        if not all(v['type'] == 'blob' and v['mode'] == '120000' and 0 < v['size'] <= 512 for v in nodes):
            raise ValueError('Unexpected rest entry: no image reads allowed')
        ids = [v['sha'] for v in nodes]
        changed = len(set(ids)) > 1
        equal = not changed
        if changed:
            for v in nodes:
                if v['sha'] not in keys:
                    if len(keys) >= 10:
                        raise ValueError('Symlink request cap reached')
                    keys[v['sha']] = read_key(v)
            equal = len({keys[k] for k in ids}) == 1
        rows.append({'path': path, 'git_links_in_version_order': ids,
                     'same_link': not changed, 'same_annex_identity': equal})
    return {'objects': rows, 'changed_link_keys': keys,
            'unchanged_across_releases': sum(row['same_annex_identity'] for row in rows)}


def crosswalk(cfg, provenance, inventory, licenses, transport, cache, result):
    metadata, images, _ = snapshot.expected_paths()
    paths = (set(metadata) - {'README'}) | set(images)
    trees, refs = [], []
    result['releases'] = refs
    # The tags endpoint returns commit IDs for lightweight and annotated tags.
    tags, _ = transport.api(f'/repos/{snapshot.REPO}/tags', snapshot.TAG_MAX_BYTES)
    for tag, revision in zip(cfg['release_order'], provenance['history']['commits'], strict=True):
        if [r['commit']['sha'] for r in tags if r['name'] == tag] != [revision]:
            raise ValueError('Unexpected historical tag')
        tree = snapshot.fetch_tree(transport, paths, revision)
        refs.append({'tag': tag, 'commit': revision, 'tree': tree['sha'], 'bytes': tree['bytes']})
        trees.append(tree['entries'])

    def key(node):
        target = cache.get(node['sha'])
        if target is None:
            target = snapshot.fetch_blob(transport, node)
        annex = snapshot.parse_annex(target)
        if annex['hash_kind'] not in ('MD5', 'SHA256', 'SHA512'):
            raise ValueError('Unsupported object key')
        return f"{annex['hash_kind']}:{annex['size']}:{annex['hash']}"

    result['crosswalk'] = compare_links(trees, inventory, key)
    result['calendar'] = verify_calendar(refs[0]['commit'], trees[0], licenses)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    contract = meta.contract
    cfg = contract.pinned_json(PROTOCOL)
    prov = contract.pinned_json(cfg['provenance'])
    hist = contract.pinned_json(cfg['chronology'])
    inventory = contract.pinned_json(prov['parents']['inventory'])
    previous = contract.pinned_json(inventory['protocol'])
    licenses = contract.pinned_json(previous['parents']['protocol'])['sources']['msc']['open_licenses']
    if (hist['status'] != 'complete' or hist['protocol'] != chronology.PROTOCOL
            or prov['release']['commit'] != snapshot.COMMIT or inventory['day_axis'] != 'HOLD'):
        raise ValueError('Provenance mismatch')
    sources = {m.__name__: sha256(contract.ROOT.joinpath(m.__file__).read_bytes()).hexdigest()
               for m in (snapshot, chronology, meta)}
    sources[__spec__.name] = sha256(contract.ROOT.joinpath(__file__).read_bytes()).hexdigest()
    if sources[chronology.__name__] != hist['source_sha256']:
        raise ValueError('Historical comparison source changed')
    common = {'source_sha256': sources, 'day_axis': 'HOLD', 'image_body_bytes': 0, 'promotion': 'none'}
    cache = {}
    with (contract.ROOT / prov['result']).open('x', encoding='utf-8') as output:
        binding = snapshot.bind(inventory, blob_cache=cache)
        json.dump({**common, 'protocol': chronology.PROTOCOL, 'snapshot': binding}, output, indent=2, allow_nan=False)
        output.write('\\n')
    print(binding['status'], binding['counts'], binding['errors'][:3], flush=True)
    if not binding['verified_commit']:
        raise SystemExit('Cannot bind publisher revision')
    transport = snapshot.Fetcher()
    result = {**common, 'protocol': PROTOCOL, 'current_binding': binding['binding']}
    with (contract.ROOT / cfg['result']).open('x', encoding='utf-8') as output:
        try:
            crosswalk(cfg, prov, inventory, licenses, transport, cache, result)
            result['status'] = 'complete'
        except (snapshot.FetchError, OSError, HTTPException, csv.Error, ValueError, KeyError) as exc:
            result.update(status='unresolved', error_type=type(exc).__name__,
                          error_code=getattr(exc, 'code', None))
        result['api_requests'] = transport.api_requests
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\\n')
    print(result['status'], result.get('crosswalk', {}).get('unchanged_across_releases'),
          result.get('calendar', {}).get('internally_coherent'))


if __name__ == '__main__':
    main()
