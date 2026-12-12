"""Synthetic-only controls for the ds000224 release snapshot binding."""
import base64
import copy
import hashlib
import json

import pytest

from experiments.magi_hg_round import h0_l_msc_snapshot as s


def _git_blob(body: bytes) -> str:
    return hashlib.sha1(b'blob ' + str(len(body)).encode() + b'\0' + body).hexdigest()


def _md5(body: bytes) -> str:
    return hashlib.md5(body).hexdigest()


def _target(backend: str, size: int, digest: str) -> bytes:
    return (f'../../../../.git/annex/objects/aa/bb/'
            f'{backend}-s{size}--{digest}.nii.gz').encode()


def _content(path: str) -> bytes:
    if path == 'README':
        return b'# synthetic README\n'
    if path == 'dataset_description.json':
        return b'{"License":"CC0","Name":"synthetic"}\n'
    if path.endswith('_sessions.tsv'):
        return b'session_id\tacq_time\nses-func01\t2020-01-01T00:00:00\n'
    return b'filename\tacq_time\nfunc/synthetic_bold.nii.gz\t2020-01-01T00:00:00\n'


def _fixture():
    metadata, symlinks, _ = s.expected_paths()
    raw = {path: _content(path) for path in metadata}
    specs = {}
    for index, path in enumerate(sorted(symlinks)):
        size = 100000 + index
        if path in s.H0_T_SHA256:
            backend, digest = 'SHA256E', s.H0_T_SHA256[path]
            etag = _md5(path.encode())
        else:
            backend, digest = 'MD5E', _md5(path.encode())
            etag = digest
        specs[path] = {'size': size, 'etag': etag, 'backend': backend,
                       'target': _target(backend, size, digest)}
    parent = _parent(raw, specs)
    return parent, raw, specs


def _parent(raw: dict[str, bytes], specs: dict[str, dict]) -> dict:
    ledger = []
    for path, body in raw.items():
        ledger.append({'path': path, 'method': 'GET', 'status': 200,
                       'body_bytes': len(body), 'object_bytes': len(body),
                       'etag': '"' + _md5(body) + '"', 'sha256': hashlib.sha256(body).hexdigest()})
    for path, spec in specs.items():
        ledger.append({'path': path, 'method': 'HEAD', 'status': 200, 'body_bytes': 0,
                       'object_bytes': spec['size'], 'etag': '"' + spec['etag'] + '"'})
    for subject in s.SUBJECTS:
        for session in s.SESSIONS:
            _, _, sidecar = s.run_paths(subject, session)
            ledger.append({'path': sidecar, 'method': 'GET', 'status': 404, 'body_bytes': 0})
    return {
        'schema': s.PARENT_SCHEMA,
        'protocol': dict(s.PARENT_PROTOCOL),
        'license': 'CC0',
        'status': 'inventory_complete',
        'image_body_bytes': 0,
        'errors': 0,
        'valid_headers': 20,
        'distinct_object_fingerprints': 20,
        'metadata_bytes': sum(len(body) for body in raw.values()),
        'bounded_image_bytes': sum(spec['size'] for spec in specs.values()),
        'promotion': 'none',
        'scored': False,
        'subjects': [
            {'subject': subject,
             'runs': [{'session': session, 'object_header_valid': True,
                       'h0_t_match': True if session == 'ses-func01' else None,
                       'date_evidence': 'scan+session', 'ordinal': index + 1}
                      for index, session in enumerate(s.SESSIONS)],
             'distinct_bound_days': 10}
            for subject in s.SUBJECTS
        ],
        'ledger': ledger,
    }


def _tree(raw: dict[str, bytes], specs: dict[str, dict], drop=(), overrides=None) -> dict:
    entries = []
    for path, body in raw.items():
        if path in drop:
            continue
        entries.append({'path': path, 'mode': '100644', 'type': 'blob',
                        'sha': _git_blob(body), 'size': len(body)})
    for path, spec in specs.items():
        if path in drop:
            continue
        entry = {'path': path, 'mode': '120000', 'type': 'blob',
                 'sha': _git_blob(spec['target']), 'size': len(spec['target'])}
        if overrides and path in overrides:
            entry.update(overrides[path])
        entries.append(entry)
    entries.extend([
        {'path': 'sub-DECOY/ses-func01/func/sub-DECOY_ses-func01_task-rest_bold.nii.gz',
         'mode': '120000', 'type': 'blob', 'sha': 'e' * 40, 'size': 99},
        {'path': 'sub-MSC01/anat/sub-MSC01_T1w.nii.gz',
         'mode': '120000', 'type': 'blob', 'sha': 'f' * 40, 'size': 98},
        {'path': 'derivatives/do-not-retain.txt',
         'mode': '100644', 'type': 'blob', 'sha': 'a' * 40, 'size': 7},
    ])
    return {'sha': 'd' * 40, 'truncated': False, 'tree': entries}


def _blob_payload(spec: dict) -> dict:
    target = spec['target']
    return {'sha': _git_blob(target), 'size': len(target), 'encoding': 'base64',
            'content': base64.b64encode(target).decode() + '\n'}


def _api(raw: dict[str, bytes], specs: dict[str, dict], tree: dict,
         tag_kind='lightweight') -> dict:
    if tag_kind == 'annotated':
        tag_sha = 'b' * 40
        ref = {'ref': 'refs/tags/' + s.TAG,
               'object': {'type': 'tag', 'sha': tag_sha}}
        tag = {'tag': s.TAG, 'sha': tag_sha,
               'object': {'type': 'commit', 'sha': s.COMMIT}}
        api = {s.ref_path(): ref, s.tag_path(tag_sha): tag}
    else:
        api = {s.ref_path(): {'ref': 'refs/tags/' + s.TAG,
                              'object': {'type': 'commit', 'sha': s.COMMIT}}}
    api[s.tree_path()] = tree
    for spec in specs.values():
        api.setdefault(s.blob_path(_git_blob(spec['target'])), _blob_payload(spec))
    return api


class FakeFetcher:
    def __init__(self, api: dict, raw: dict):
        self.api_map = api
        self.raw_map = raw
        self.api_calls = []
        self.raw_calls = []

    def api(self, path: str, cap: int):
        self.api_calls.append((path, cap))
        value = self.api_map[path]
        if isinstance(value, BaseException):
            raise value
        return value, len(json.dumps(value).encode())

    def raw(self, path: str, cap: int):
        self.raw_calls.append((path, cap))
        value = self.raw_map[path]
        if isinstance(value, BaseException):
            raise value
        if len(value) > cap:
            raise s.FetchError('cap_exceeded')
        return value, len(value)


def _run(parent, raw, specs, tree):
    fake = FakeFetcher(_api(raw, specs, tree), raw)
    return fake, s.bind(parent, fake)


def test_verified_release_binding_is_complete_and_json_safe():
    parent, raw, specs = _fixture()
    fake, receipt = _run(parent, raw, specs, _tree(raw, specs))

    assert receipt['status'] == 'verified' and receipt['binding'] is True
    assert receipt['complete'] is True and receipt['verified_commit'] is True
    assert receipt['api']['used'] == 22  # ref + one recursive tree + 20 blobs
    assert receipt['api']['blob_requests'] == 20
    assert receipt['api']['used'] <= receipt['api']['budget'] < 30
    assert receipt['raw']['used'] == 24
    assert receipt['tree']['max_bytes'] == 16 * 1024 * 1024
    assert receipt['raw']['budget'] == 24
    assert any('not a content SHA-256' in note for note in receipt['notes'])
    assert receipt['counts'] == {
        'metadata_expected': 24, 'metadata_entries': 24,
        'metadata_sha256_verified': 24, 'metadata_git_verified': 24,
        'symlinks_expected': 20, 'symlinks_entries': 20,
        'symlink_mode_verified': 20, 'symlink_size_verified': 20,
        'symlink_checksum_verified': 20, 'h0_t_sha256_checked': 2,
        'h0_t_sha256_verified': 2, 'unique_symlink_blobs': 20,
        'blob_requests': 20,
        'roles': {'README': 1, 'dataset_description': 1,
                  'sessions_tsv': 2, 'scans_tsv': 20},
    }
    text = json.dumps(receipt, allow_nan=False)
    assert '2020-01-01T00:00:00' not in text
    assert 'sub-DECOY' not in text and 'derivatives/do-not-retain' not in text
    assert 'synthetic README' not in text
    assert all(not path.endswith('.nii.gz') for path, _ in fake.raw_calls)
    assert all(call[0] in {s.ref_path(), s.tree_path()} or
               call[0].startswith(f'/repos/{s.REPO}/git/blobs/')
               for call in fake.api_calls)
    assert receipt['tree']['missing_metadata'] == []
    assert receipt['tree']['missing_symlinks'] == []
    assert json.loads(text) == receipt


def test_annotated_tag_costs_one_extra_request():
    parent, raw, specs = _fixture()
    tree = _tree(raw, specs)
    fake, receipt = _run_with_api(parent, FakeFetcher(
        _api(raw, specs, tree, tag_kind='annotated'), raw))
    assert receipt['status'] == 'verified' and receipt['binding'] is True
    assert receipt['api']['used'] == 23
    assert receipt['tag_object'] == {'sha': 'b' * 40, 'type': 'tag'}
    assert fake.api_calls[1][0] == s.tag_path('b' * 40)


def _run_with_api(parent, fake):
    return fake, s.bind(parent, fake)


def test_wrong_tag_commit_fails_closed_before_tree():
    parent, raw, _ = _fixture()
    fake = FakeFetcher({s.ref_path(): {
        'ref': 'refs/tags/' + s.TAG,
        'object': {'type': 'commit', 'sha': 'b' * 40}}}, raw)
    receipt = s.bind(parent, fake)
    assert receipt['status'] == 'failed_closed' and receipt['binding'] is False
    assert receipt['api']['used'] == 1 and receipt['raw']['used'] == 0
    assert fake.api_calls[0][0] == s.ref_path()
    assert {'stage': 'tag', 'code': 'tag_commit'} in receipt['errors']


def test_truncated_tree_fails_closed_without_reading_files():
    parent, raw, specs = _fixture()
    tree = _tree(raw, specs)
    tree['truncated'] = True
    fake = FakeFetcher({s.ref_path(): {
        'ref': 'refs/tags/' + s.TAG,
        'object': {'type': 'commit', 'sha': s.COMMIT}}, s.tree_path(): tree}, raw)
    receipt = s.bind(parent, fake)
    assert receipt['status'] == 'failed_closed' and receipt['binding'] is False
    assert receipt['api']['used'] == 2 and receipt['raw']['used'] == 0
    assert {'stage': 'tree', 'code': 'tree_truncated'} in receipt['errors']


def test_missing_entries_are_reported_not_aborted():
    parent, raw, specs = _fixture()
    metadata, symlinks, _ = s.expected_paths()
    dropped_meta = next(path for path in sorted(metadata) if path.endswith('_scans.tsv'))
    dropped_link = sorted(symlinks)[-1]
    fake, receipt = _run(parent, raw, specs,
                         _tree(raw, specs, drop={dropped_meta, dropped_link}))
    assert receipt['status'] == 'mismatch' and receipt['binding'] is False
    assert receipt['complete'] is True
    assert receipt['tree']['missing_metadata'] == [dropped_meta]
    assert receipt['tree']['missing_symlinks'] == [dropped_link]
    assert receipt['counts']['metadata_entries'] == 23
    assert receipt['counts']['symlinks_entries'] == 19
    assert receipt['raw']['used'] == 23
    assert receipt['api']['blob_requests'] == 19
    assert sum(1 for err in receipt['errors']
               if err['code'] == 'missing_tree_entry') == 2


def test_one_changed_metadata_file_does_not_hide_other_checks():
    parent, raw, specs = _fixture()
    target = next(path for path in sorted(raw) if path.endswith('_scans.tsv'))
    fake_raw = dict(raw)
    fake_raw[target] = b'changed synthetic table\n'
    fake = FakeFetcher(_api(raw, specs, _tree(raw, specs)), fake_raw)
    receipt = s.bind(parent, fake)
    assert receipt['status'] == 'mismatch' and receipt['binding'] is False
    assert receipt['complete'] is True
    assert receipt['raw']['used'] == 24
    assert receipt['counts']['metadata_sha256_verified'] == 23
    record = next(row for row in receipt['files'] if row['path'] == target)
    assert record['sha256_match'] is False and record['git_blob_match'] is False
    assert record['ok'] is False


def test_one_changed_annex_checksum_is_isolated():
    parent, raw, specs = _fixture()
    path = next(path for path in sorted(specs) if path not in s.H0_T_SHA256)
    changed = {name: dict(spec) for name, spec in specs.items()}
    digest = _md5(b'not-the-parent-etag')
    changed[path]['etag'] = digest
    changed[path]['target'] = _target('MD5E', changed[path]['size'], digest)
    fake = FakeFetcher(_api(raw, changed, _tree(raw, changed)), raw)
    receipt = s.bind(parent, fake)
    assert receipt['status'] == 'mismatch' and receipt['binding'] is False
    assert receipt['counts']['symlink_checksum_verified'] == 19
    assert receipt['counts']['symlink_size_verified'] == 20
    record = next(row for row in receipt['symlinks'] if row['path'] == path)
    assert record['checksum_match'] is False and record['ok'] is False


def test_unpinned_sha256_annex_checksum_is_not_invented():
    parent, raw, specs = _fixture()
    path = next(path for path in sorted(specs) if path not in s.H0_T_SHA256)
    changed = {name: dict(spec) for name, spec in specs.items()}
    digest = hashlib.sha256(b'no parent pin').hexdigest()
    changed[path]['backend'] = 'SHA256E'
    changed[path]['target'] = _target('SHA256E', changed[path]['size'], digest)
    fake = FakeFetcher(_api(raw, changed, _tree(raw, changed)), raw)
    receipt = s.bind(parent, fake)
    assert receipt['status'] == 'mismatch' and receipt['binding'] is False
    record = next(row for row in receipt['symlinks'] if row['path'] == path)
    assert record['checksum_basis'] == 'sha256_without_pin'
    assert record['checksum_match'] is None and record['h0_t_sha256_match'] is None
    assert record['size_match'] is True and record['blob_git_match'] is True


def test_annex_size_disagreement_is_reported():
    parent, raw, specs = _fixture()
    path = next(path for path in sorted(specs) if path not in s.H0_T_SHA256)
    changed = {name: dict(spec) for name, spec in specs.items()}
    changed[path]['target'] = _target('MD5E', changed[path]['size'] + 1,
                                      changed[path]['etag'])
    fake = FakeFetcher(_api(raw, changed, _tree(raw, changed)), raw)
    receipt = s.bind(parent, fake)
    assert receipt['status'] == 'mismatch' and receipt['binding'] is False
    assert receipt['counts']['symlink_size_verified'] == 19
    record = next(row for row in receipt['symlinks'] if row['path'] == path)
    assert record['size_match'] is False and record['checksum_match'] is True
    assert any(err.get('path') == path and err['code'] == 'annex_size_mismatch'
               for err in receipt['errors'])


def test_symlink_mode_guard_skips_blob_body():
    parent, raw, specs = _fixture()
    path = sorted(specs)[0]
    tree = _tree(raw, specs, overrides={path: {'mode': '100644'}})
    fake = FakeFetcher(_api(raw, specs, tree), raw)
    receipt = s.bind(parent, fake)
    sha = _git_blob(specs[path]['target'])
    assert s.blob_path(sha) not in [call[0] for call in fake.api_calls]
    assert receipt['status'] == 'mismatch' and receipt['binding'] is False
    assert receipt['api']['blob_requests'] == 19
    assert receipt['counts']['symlink_mode_verified'] == 19


def test_symlink_size_guard_skips_blob_body():
    parent, raw, specs = _fixture()
    path = sorted(specs)[1]
    tree = _tree(raw, specs, overrides={path: {'size': s.BLOB_MAX_BYTES}})
    fake = FakeFetcher(_api(raw, specs, tree), raw)
    receipt = s.bind(parent, fake)
    sha = _git_blob(specs[path]['target'])
    assert s.blob_path(sha) not in [call[0] for call in fake.api_calls]
    assert receipt['status'] == 'mismatch' and receipt['binding'] is False
    assert receipt['api']['blob_requests'] == 19
    record = next(row for row in receipt['symlinks'] if row['path'] == path)
    assert record['mode_match'] is True and record['ok'] is False


def test_identical_symlink_blobs_are_fetched_once():
    parent, raw, specs = _fixture()
    candidates = [path for path in sorted(specs) if path not in s.H0_T_SHA256]
    first, second = candidates[0], candidates[1]
    digest = _md5(b'shared-annex-object')
    size = 222222
    for path in (first, second):
        specs[path] = {'size': size, 'etag': digest, 'backend': 'MD5E',
                       'target': _target('MD5E', size, digest)}
        row = next(row for row in parent['ledger'] if row['path'] == path)
        row['object_bytes'] = size
        row['etag'] = '"' + digest + '"'
    parent['bounded_image_bytes'] = sum(spec['size'] for spec in specs.values())
    fake, receipt = _run(parent, raw, specs, _tree(raw, specs))
    shared = _git_blob(specs[first]['target'])
    assert sum(1 for call in fake.api_calls if call[0] == s.blob_path(shared)) == 1
    assert receipt['status'] == 'verified'
    assert receipt['counts']['unique_symlink_blobs'] == 19
    assert receipt['counts']['blob_requests'] == 19


def test_supplied_blob_cache_is_reused():
    parent, raw, specs = _fixture()
    path = next(path for path in sorted(specs) if path not in s.H0_T_SHA256)
    sha = _git_blob(specs[path]['target'])
    fake = FakeFetcher(_api(raw, specs, _tree(raw, specs)), raw)
    receipt = s.bind(parent, fake, blob_cache={sha: specs[path]['target']})
    assert s.blob_path(sha) not in [call[0] for call in fake.api_calls]
    assert receipt['status'] == 'verified'
    assert receipt['counts']['blob_requests'] == 19


def test_api_budget_stops_before_exceeding_bound(monkeypatch):
    parent, raw, specs = _fixture()
    monkeypatch.setattr(s, 'API_BUDGET', 3)
    fake, receipt = _run(parent, raw, specs, _tree(raw, specs))
    assert receipt['api']['used'] == 3
    assert receipt['api']['within_budget'] is True
    assert receipt['api']['blob_requests'] == 1
    assert receipt['status'] == 'failed_closed' and receipt['binding'] is False
    assert receipt['complete'] is False
    assert any(err['code'] == 'api_budget' for err in receipt['errors'])


def test_tree_helper_retains_only_selected_paths():
    payload = _tree({}, {},)
    payload['tree'].extend([
        {'path': 'kept-a', 'mode': '100644', 'type': 'blob', 'sha': '1' * 40, 'size': 1},
        {'path': 'kept-b', 'mode': '120000', 'type': 'blob', 'sha': '2' * 40, 'size': 2},
        {'path': 'not-kept', 'mode': '100644', 'type': 'blob', 'sha': '3' * 40, 'size': 3},
    ])
    fake = FakeFetcher({s.tree_path('c' * 40): payload}, {})
    result = s.fetch_tree(fake, {'kept-a', 'kept-b'}, commit='c' * 40)
    assert set(result['entries']) == {'kept-a', 'kept-b'}
    assert result['truncated'] is False and result['bytes'] > 0
    assert 'not-kept' not in json.dumps(result)
    assert fake.api_calls[0][0] == s.tree_path('c' * 40)


def test_blob_helper_rejects_wrong_mode_or_oversize_without_request():
    fake = FakeFetcher({}, {})
    for entry in ({'mode': '100644', 'type': 'blob', 'sha': 'a' * 40, 'size': 10},
                  {'mode': '120000', 'type': 'blob', 'sha': 'a' * 40,
                   'size': s.BLOB_MAX_BYTES}):
        with pytest.raises(s.FetchError):
            s.fetch_blob(fake, entry)
    assert fake.api_calls == []


def test_parent_outside_scope_is_rejected_without_network():
    parent, raw, _ = _fixture()
    bad = copy.deepcopy(parent)
    bad['subjects'].append({'subject': 'sub-DECOY', 'runs': []})
    fake = FakeFetcher({}, raw)
    receipt = s.bind(bad, fake)
    assert receipt['status'] == 'failed_closed' and receipt['binding'] is False
    assert fake.api_calls == [] and fake.raw_calls == []
    assert {'stage': 'parent', 'code': 'parent_subjects'} in receipt['errors']


def test_transport_error_returns_failed_closed_receipt():
    parent, raw, _ = _fixture()
    fake = FakeFetcher({s.ref_path(): s.FetchError('http_500')}, raw)
    receipt = s.bind(parent, fake)
    assert receipt['status'] == 'failed_closed' and receipt['binding'] is False
    assert receipt['api']['used'] == 1 and receipt['raw']['used'] == 0
    assert {'stage': 'tag', 'code': 'api_http_500'} in receipt['errors']
    assert json.dumps(receipt, allow_nan=False)


def test_connection_creation_failure_is_wrapped():
    def fail(host, timeout):
        raise OSError('synthetic offline')

    fetcher = s.Fetcher(connect=fail)
    with pytest.raises(s.FetchError) as exc:
        fetcher.api(s.ref_path(), 1024)
    assert exc.value.code == 'transport'


def test_raw_url_is_pinned_to_the_release_commit():
    assert s.raw_path('README') == f'/{s.REPO}/{s.COMMIT}/README'
    assert s.raw_path('a b.tsv').endswith('/a%20b.tsv')
    response = _Response(200, {'Content-Length': '5'}, b'hello')
    conn = _Connection([response])
    fetcher = s.Fetcher(connect=lambda host, timeout: conn)
    body, size = fetcher.raw('README', 16)
    assert body == b'hello' and size == 5
    assert conn.requests[0][1] == s.raw_path('README')
    assert s.COMMIT in conn.requests[0][1]


class _Response:
    def __init__(self, status, headers, body=b''):
        self.status = status
        self.headers = headers
        self.body = body
        self.reads = []
        self.closed = False

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def read(self, amount):
        self.reads.append(amount)
        return self.body[:amount]

    def close(self):
        self.closed = True


class _Connection:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.closed = False

    def request(self, method, path, headers):
        self.requests.append((method, path, dict(headers)))

    def getresponse(self):
        return self.responses.pop(0)

    def close(self):
        self.closed = True


def test_transport_never_follows_redirects_and_enforces_caps():
    redirect = _Response(302, {'Content-Length': '0'})
    conn = _Connection([redirect])
    fetcher = s.Fetcher(connect=lambda host, timeout: conn)
    with pytest.raises(s.FetchError) as exc:
        s.fetch_tree(fetcher, {'a'}, commit='c' * 40)
    assert exc.value.code == 'redirect'
    assert len(conn.requests) == 1 and redirect.reads == []

    oversized = _Response(200, {'Content-Length': str(s.TREE_MAX_BYTES + 1)})
    conn = _Connection([oversized])
    fetcher = s.Fetcher(connect=lambda host, timeout: conn)
    with pytest.raises(s.FetchError) as exc:
        s.fetch_tree(fetcher, {'a'}, commit='c' * 40)
    assert exc.value.code == 'cap_exceeded'
    assert oversized.reads == []

    encoded = _Response(200, {'Content-Length': '10', 'Content-Encoding': 'gzip'})
    conn = _Connection([encoded])
    fetcher = s.Fetcher(connect=lambda host, timeout: conn)
    with pytest.raises(s.FetchError) as exc:
        s.fetch_tree(fetcher, {'a'}, commit='c' * 40)
    assert exc.value.code == 'encoded_response'
    assert encoded.reads == []
