"""Bind ds000224 release 1.0.4 to the pinned H0-L MSC metadata receipts.

Anonymous metadata-only GitHub reads: resolve the immutable tag, read one
recursive tree at the pinned commit and retain only the expected paths, then
GET the 24 pinned regular files from raw.githubusercontent.com.  Git blobs are
requested only for symlink entries whose tree mode is 120000 and whose target
length is below 512 bytes.  No image URL/body, redirect, date, time, TSV row or
other dataset path is retained.

Public helpers:
    fetch_tree(fetcher, paths, commit=COMMIT, cap=TREE_MAX_BYTES)
    fetch_blob(fetcher, entry)
    bind(parent, fetcher=None, blob_cache=None)
"""
from __future__ import annotations

import base64
import binascii
from hashlib import sha1, sha256
from http.client import HTTPSConnection, HTTPException
import json
import re
from urllib.parse import quote

REPO = 'OpenNeuroDatasets/ds000224'
TAG = '1.0.4'
COMMIT = '727a0a4e25ec3f7bea1a20c955ea860206b31e77'
SUBJECTS = ('sub-MSC01', 'sub-MSC02')
SESSIONS = tuple(f'ses-func{i:02d}' for i in range(1, 11))

RECEIPT_SCHEMA = 'magi_hg.h0_l.msc.snapshot.receipt.v1'
PARENT_SCHEMA = 'magi_hg.h0_l.msc.metadata.result.v1'
PARENT_PROTOCOL = {'path': 'results/magi_hg/h0_l_msc_metadata_v1_protocol.json',
                   'sha256': '06f9b9f8faa416dbcc7f4ad8ca19a055f1ff9cb4b82d7777333b0a3d4d929401',
                   'commit': '4bdd448a776ef7c6f04fdbd21180eb2d7e0826bc'}

# H0-T content SHA-256, available only for the two ses-func01 volumes.
H0_T_SHA256 = {
    'sub-MSC01/ses-func01/func/sub-MSC01_ses-func01_task-rest_bold.nii.gz':
        'a0f0a0f6a811306c171561b3d2be2d1d7b7e9c9590057e144ae778f0c94f967a',
    'sub-MSC02/ses-func01/func/sub-MSC02_ses-func01_task-rest_bold.nii.gz':
        '13a11307e9413c65eb3226da2b4d70468e600495218ec82a907eb5d80939af22',
}

API_HOST = 'api.github.com'
RAW_HOST = 'raw.githubusercontent.com'
API_BUDGET = 29                 # < 30 Git API requests
RAW_BUDGET = 24                 # 22 TSV + README + dataset_description.json
TREE_MAX_BYTES = 16 * 1024 * 1024
TAG_MAX_BYTES = 64 * 1024
BLOB_JSON_MAX_BYTES = 4096
BLOB_MAX_BYTES = 512
RAW_OBJECT_MAX_BYTES = 8 * 1024
RAW_TOTAL_MAX_BYTES = 64 * 1024

_API_HEADERS = {'Accept': 'application/vnd.github+json',
                'Accept-Encoding': 'identity',
                'User-Agent': 'magi-hg-h0-l-msc-snapshot/1'}
_RAW_HEADERS = {'Accept-Encoding': 'identity',
                'User-Agent': 'magi-hg-h0-l-msc-snapshot/1'}
_HEX40 = re.compile(r'^[0-9a-f]{40}$')
_HEX64 = re.compile(r'^[0-9a-f]{64}$')
_ANNEX_KEY = re.compile(r'([A-Za-z][A-Za-z0-9]*)-s([0-9]+)--([0-9a-fA-F]+)')


class FetchError(Exception):
    """One bounded metadata read did not yield the required bytes."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class ParentError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class _Stop(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def ref_path(tag: str = TAG) -> str:
    return f'/repos/{REPO}/git/ref/tags/{tag}'


def tag_path(sha: str) -> str:
    return f'/repos/{REPO}/git/tags/{sha}'


def tree_path(commit: str = COMMIT) -> str:
    return f'/repos/{REPO}/git/trees/{commit}?recursive=1'


def blob_path(sha: str) -> str:
    return f'/repos/{REPO}/git/blobs/{sha}'


def raw_path(path: str, commit: str = COMMIT) -> str:
    return f'/{REPO}/{commit}/{quote(path, safe="/")}'


def run_paths(subject: str, session: str) -> tuple[str, str, str]:
    base = f'{subject}/{session}/'
    stem = f'{subject}_{session}'
    rest = f'func/{stem}_task-rest_bold'
    return base + rest + '.nii.gz', base + stem + '_scans.tsv', base + rest + '.json'


def expected_paths() -> tuple[dict[str, str], dict[str, None], set[str]]:
    metadata = {'README': 'README', 'dataset_description.json': 'dataset_description'}
    symlinks: dict[str, None] = {}
    sidecars: set[str] = set()
    for subject in SUBJECTS:
        metadata[f'{subject}/{subject}_sessions.tsv'] = 'sessions_tsv'
        for session in SESSIONS:
            image, scans, sidecar = run_paths(subject, session)
            symlinks[image] = None
            metadata[scans] = 'scans_tsv'
            sidecars.add(sidecar)
    return metadata, symlinks, sidecars


def _git_sha1(body: bytes) -> str:
    return sha1(b'blob ' + str(len(body)).encode('ascii') + b'\0' + body).hexdigest()


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _etag(value) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.startswith('W/'):
        return None
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    return text.lower() if re.fullmatch(r'[0-9a-fA-F]{32}', text) else None


class Fetcher:
    """One direct HTTPS GET per call; HTTP redirects are never followed."""

    def __init__(self, connect=None, timeout: float = 20):
        self.connect = connect or HTTPSConnection
        self.timeout = timeout
        self.api_requests = 0
        self.raw_requests = 0
        self.api_bytes = 0
        self.raw_bytes = 0

    def api(self, path: str, cap: int) -> tuple[dict, int]:
        self.api_requests += 1
        body = self._get(API_HOST, path, cap, _API_HEADERS)
        self.api_bytes += len(body)
        try:
            data = json.loads(body)
        except (UnicodeError, ValueError):
            raise FetchError('invalid_json') from None
        return data, len(body)

    def raw(self, path: str, cap: int) -> tuple[bytes, int]:
        self.raw_requests += 1
        body = self._get(RAW_HOST, raw_path(path), cap, _RAW_HEADERS)
        self.raw_bytes += len(body)
        return body, len(body)

    def _get(self, host: str, path: str, cap: int, headers: dict[str, str]) -> bytes:
        if not _is_int(cap) or cap <= 0:
            raise FetchError('bad_cap')
        conn = None
        try:
            conn = self.connect(host, timeout=self.timeout)
            conn.request('GET', path, headers=headers)
            response = conn.getresponse()
            try:
                status = response.status
                if 300 <= status < 400:
                    raise FetchError('redirect')
                if status != 200:
                    raise FetchError(f'http_{status}')
                if response.getheader('Content-Encoding', 'identity') != 'identity':
                    raise FetchError('encoded_response')
                length = response.getheader('Content-Length')
                if length is not None:
                    if not length.isdecimal():
                        raise FetchError('bad_content_length')
                    size = int(length)
                    if size > cap:
                        raise FetchError('cap_exceeded')
                    body = response.read(size + 1)
                    if len(body) != size:
                        raise FetchError('truncated')
                else:
                    body = response.read(cap + 1)
                    if len(body) > cap:
                        raise FetchError('cap_exceeded')
                return body
            finally:
                response.close()
        except FetchError:
            raise
        except (OSError, HTTPException):
            raise FetchError('transport') from None
        finally:
            if conn is not None:
                conn.close()


def fetch_tree(fetcher: Fetcher, paths, commit: str = COMMIT,
               cap: int = TREE_MAX_BYTES) -> dict:
    """One recursive tree GET at an immutable revision.

    Only exact members of ``paths`` are retained; every other path in the
    response is discarded.  Returns a JSON-safe dict with the tree sha, byte
    count and ``entries`` keyed by the selected paths.
    """
    if not isinstance(commit, str) or not _HEX40.fullmatch(commit):
        raise ValueError('Tree revision must be a full 40-hex commit')
    wanted = frozenset(paths)
    if not wanted or len(wanted) > 64:
        raise ValueError('Tree selection must contain 1-64 exact paths')
    data, nbytes = fetcher.api(tree_path(commit), cap)
    if not isinstance(data, dict):
        raise FetchError('tree_shape')
    if data.get('truncated') is not False:
        raise FetchError('tree_truncated')
    items = data.get('tree')
    if not isinstance(items, list):
        raise FetchError('tree_shape')
    sha = data.get('sha')
    if not isinstance(sha, str) or not _HEX40.fullmatch(sha):
        raise FetchError('tree_sha')
    entries = {}
    for item in items:
        if not isinstance(item, dict):
            raise FetchError('tree_entry')
        path = item.get('path')
        if not isinstance(path, str) or path not in wanted:
            continue
        if path in entries:
            raise FetchError('tree_duplicate')
        entries[path] = {'mode': item.get('mode'), 'type': item.get('type'),
                         'sha': item.get('sha'), 'size': item.get('size')}
    return {'sha': sha, 'truncated': False, 'bytes': nbytes, 'entries': entries}


def fetch_blob(fetcher: Fetcher, entry: dict) -> bytes:
    """Read exactly one annex symlink blob, after proving mode/size bounds."""
    if not isinstance(entry, dict) or entry.get('mode') != '120000' or entry.get('type') != 'blob':
        raise FetchError('not_symlink')
    size = entry.get('size')
    if not _is_int(size) or not 0 < size < BLOB_MAX_BYTES:
        raise FetchError('symlink_size')
    sha = entry.get('sha')
    if not isinstance(sha, str) or not _HEX40.fullmatch(sha):
        raise FetchError('blob_sha')
    data, _ = fetcher.api(blob_path(sha), BLOB_JSON_MAX_BYTES)
    if not isinstance(data, dict):
        raise FetchError('blob_shape')
    if data.get('sha') != sha or data.get('size') != size:
        raise FetchError('blob_identity')
    content = data.get('content')
    if data.get('encoding') != 'base64' or not isinstance(content, str):
        raise FetchError('blob_encoding')
    try:
        body = base64.b64decode(''.join(content.split()), validate=True)
    except (ValueError, binascii.Error):
        raise FetchError('blob_base64') from None
    if len(body) != size:
        raise FetchError('blob_length')
    if _git_sha1(body) != sha:
        raise FetchError('blob_git_hash')
    return body


def parse_annex(target: bytes) -> dict:
    """Parse a git-annex symlink target without retaining the target path."""
    if not isinstance(target, (bytes, bytearray)) or not 0 < len(target) < BLOB_MAX_BYTES:
        raise FetchError('symlink_payload')
    if b'\0' in target:
        raise FetchError('symlink_payload')
    try:
        text = target.decode('utf-8')
    except UnicodeDecodeError:
        raise FetchError('symlink_payload') from None
    if any(ord(char) < 33 or ord(char) == 127 for char in text):
        raise FetchError('symlink_payload')
    if '://' in text or text.startswith(('/', '\\')):
        raise FetchError('symlink_payload')
    parts = text.split('/')
    if any(part in ('', '.') for part in parts):
        raise FetchError('symlink_payload')
    if not {'.git', 'annex', 'objects'} <= set(parts):
        raise FetchError('symlink_payload')
    if not text.endswith('.nii.gz'):
        raise FetchError('symlink_payload')
    match = _ANNEX_KEY.fullmatch(parts[-1][:-len('.nii.gz')])
    if match is None:
        raise FetchError('annex_key')
    backend, raw_size, digest = match.groups()
    kind = backend[:-1].upper() if backend.endswith('E') else backend.upper()
    lengths = {'MD5': 32, 'SHA1': 40, 'SHA256': 64, 'SHA512': 128}
    if kind in lengths and len(digest) != lengths[kind]:
        raise FetchError('annex_key')
    return {'backend': backend.upper(), 'hash_kind': kind,
            'size': int(raw_size), 'hash': digest.lower(), 'link_bytes': len(target)}


def _validate_parent(parent: dict) -> dict:
    if not isinstance(parent, dict) or parent.get('schema') != PARENT_SCHEMA:
        raise ParentError('parent_schema')
    if parent.get('protocol') != PARENT_PROTOCOL:
        raise ParentError('parent_protocol')
    if parent.get('license') != 'CC0' or parent.get('status') != 'inventory_complete':
        raise ParentError('parent_scope')
    if parent.get('image_body_bytes') != 0 or parent.get('errors') != 0:
        raise ParentError('parent_scope')
    if parent.get('valid_headers') != len(SUBJECTS) * len(SESSIONS):
        raise ParentError('parent_headers')
    if parent.get('distinct_object_fingerprints') != len(SUBJECTS) * len(SESSIONS):
        raise ParentError('parent_headers')
    people = parent.get('subjects')
    if not isinstance(people, list) or [p.get('subject') if isinstance(p, dict) else None
                                        for p in people] != list(SUBJECTS):
        raise ParentError('parent_subjects')
    for person in people:
        runs = person.get('runs')
        if not isinstance(runs, list) or [r.get('session') if isinstance(r, dict) else None
                                          for r in runs] != list(SESSIONS):
            raise ParentError('parent_sessions')
    metadata, symlinks, sidecars = expected_paths()
    ledger = parent.get('ledger')
    if not isinstance(ledger, list):
        raise ParentError('parent_ledger')
    rows: dict[str, dict] = {}
    for row in ledger:
        if not isinstance(row, dict) or not isinstance(row.get('path'), str):
            raise ParentError('parent_ledger')
        if row['path'] in rows:
            raise ParentError('parent_ledger_duplicate')
        rows[row['path']] = row
    if set(rows) != set(metadata) | set(symlinks) | sidecars:
        raise ParentError('parent_scope')
    for path in metadata:
        row = rows[path]
        if row.get('method') != 'GET' or row.get('status') != 200:
            raise ParentError('parent_metadata')
        if not _is_int(row.get('body_bytes')) or row['body_bytes'] <= 0:
            raise ParentError('parent_metadata')
        if row.get('object_bytes') != row['body_bytes']:
            raise ParentError('parent_metadata')
        if not isinstance(row.get('sha256'), str) or not _HEX64.fullmatch(row['sha256']):
            raise ParentError('parent_metadata')
    for path in symlinks:
        row = rows[path]
        if row.get('method') != 'HEAD' or row.get('status') != 200 or row.get('body_bytes') != 0:
            raise ParentError('parent_head')
        if not _is_int(row.get('object_bytes')) or row['object_bytes'] <= 0:
            raise ParentError('parent_head')
        if not isinstance(row.get('etag'), str):
            raise ParentError('parent_head')
    for path in sidecars:
        row = rows[path]
        if row.get('method') != 'GET' or row.get('status') not in (403, 404):
            raise ParentError('parent_sidecar')
        if row.get('body_bytes') != 0:
            raise ParentError('parent_sidecar')
    metadata_bytes = sum(rows[path]['body_bytes'] for path in metadata)
    image_bytes = sum(rows[path]['object_bytes'] for path in symlinks)
    if parent.get('metadata_bytes') != metadata_bytes:
        raise ParentError('parent_total')
    if parent.get('bounded_image_bytes') != image_bytes:
        raise ParentError('parent_total')
    return {'schema': parent['schema'], 'protocol': parent['protocol'],
            'subjects': list(SUBJECTS), 'sessions': list(SESSIONS), 'license': parent['license'],
            'status': parent['status'], 'metadata_bytes': metadata_bytes,
            'bounded_image_bytes': image_bytes, 'valid_headers': parent['valid_headers'],
            'distinct_object_fingerprints': parent['distinct_object_fingerprints'],
            'ledger_entries': len(rows)}


def _base_receipt() -> dict:
    return {
        'schema': RECEIPT_SCHEMA,
        'repo': REPO,
        'tag': TAG,
        'commit': COMMIT,
        'status': 'failed_closed',
        'binding': False,
        'complete': False,
        'verified_commit': False,
        'parent': None,
        'ref': None,
        'tag_object': None,
        'endpoints': {'ref': ref_path(), 'tag_object': f'/repos/{REPO}/git/tags/{{sha}}',
                      'tree': f'/repos/{REPO}/git/trees/{{commit}}?recursive=1',
                      'blob': f'/repos/{REPO}/git/blobs/{{sha}}',
                      'raw': f'https://{RAW_HOST}/{REPO}/{{commit}}/{{path}}'},
        'api': {'host': API_HOST, 'budget': API_BUDGET, 'used': 0, 'blob_requests': 0,
                'within_budget': True},
        'raw': {'host': RAW_HOST, 'budget': RAW_BUDGET, 'used': 0, 'bytes': 0,
                'max_object_bytes': RAW_OBJECT_MAX_BYTES,
                'max_total_bytes': RAW_TOTAL_MAX_BYTES, 'within_budget': True},
        'tree': {'max_bytes': TREE_MAX_BYTES, 'bytes': 0},
        'counts': {}, 'files': [], 'symlinks': [], 'errors': [],
        'notes': ['Anonymous metadata-only GETs; redirects are never followed.',
                  'One recursive tree read at the pinned commit; only exact expected paths are retained.',
                  'Git blobs are read only for mode-120000 annex symlinks smaller than 512 bytes.',
                  'ETag is provider object metadata compared with the annex MD5; it is not a content SHA-256.',
                  'No image body or URL, raw TSV, date, time or scan row is retained.'],
    }


def _add_error(receipt: dict, path: str | None, stage: str, code: str) -> None:
    error = {'stage': stage, 'code': code}
    if path is not None:
        error['path'] = path
    receipt['errors'].append(error)


def _api_core(receipt: dict, fetcher: Fetcher, path: str, cap: int) -> dict:
    if receipt['api']['used'] >= API_BUDGET:
        raise _Stop('api_budget')
    receipt['api']['used'] += 1
    try:
        data, _ = fetcher.api(path, cap)
    except FetchError as exc:
        raise _Stop(f'api_{exc.code}') from None
    if not isinstance(data, dict):
        raise _Stop('api_shape')
    return data


def _resolve_tag(receipt: dict, fetcher: Fetcher) -> None:
    data = _api_core(receipt, fetcher, ref_path(), TAG_MAX_BYTES)
    if data.get('ref') != f'refs/tags/{TAG}':
        raise _Stop('ref_name')
    obj = data.get('object')
    if not isinstance(obj, dict):
        raise _Stop('ref_shape')
    kind, sha = obj.get('type'), obj.get('sha')
    if not isinstance(sha, str) or not _HEX40.fullmatch(sha):
        raise _Stop('ref_shape')
    if kind == 'commit':
        if sha != COMMIT:
            raise _Stop('tag_commit')
        receipt['ref'] = {'name': f'refs/tags/{TAG}', 'type': 'commit', 'sha': sha}
        receipt['verified_commit'] = True
        return
    if kind != 'tag':
        raise _Stop('ref_type')
    tag = _api_core(receipt, fetcher, tag_path(sha), TAG_MAX_BYTES)
    if tag.get('tag') != TAG or tag.get('sha') != sha:
        raise _Stop('tag_object')
    target = tag.get('object')
    if not isinstance(target, dict) or target.get('type') != 'commit' or target.get('sha') != COMMIT:
        raise _Stop('tag_commit')
    receipt['ref'] = {'name': f'refs/tags/{TAG}', 'type': 'tag', 'sha': sha}
    receipt['tag_object'] = {'sha': sha, 'type': 'tag'}
    receipt['verified_commit'] = True


def _metadata_record(path: str, role: str, entry: dict, parent_row: dict,
                     body: bytes) -> dict:
    computed = sha256(body).hexdigest()
    blob_sha = _git_sha1(body)
    mode_match = isinstance(entry.get('mode'), str) and entry['mode'].startswith('100')
    type_match = entry.get('type') == 'blob'
    size_match = len(body) == parent_row['body_bytes']
    tree_size_match = entry.get('size') == len(body)
    sha_match = computed == parent_row['sha256']
    git_match = blob_sha == entry.get('sha')
    return {'path': path, 'role': role, 'mode': entry.get('mode'), 'type': entry.get('type'),
            'git_blob_sha1': entry.get('sha'), 'content_sha1': blob_sha,
            'bytes': len(body), 'sha256': computed, 'parent_sha256': parent_row['sha256'],
            'parent_bytes': parent_row['body_bytes'], 'mode_match': mode_match,
            'type_match': type_match, 'size_match': size_match,
            'tree_size_match': tree_size_match, 'sha256_match': sha_match,
            'git_blob_match': git_match,
            'ok': mode_match and type_match and size_match and tree_size_match and sha_match and git_match}


def _symlink_record(path: str, entry: dict, target: bytes, parent_row: dict) -> dict:
    parent_size = parent_row['object_bytes']
    etag = _etag(parent_row.get('etag'))
    try:
        annex = parse_annex(target)
    except FetchError as exc:
        return {'path': path, 'role': 'symlink', 'mode': entry.get('mode'),
                'type': entry.get('type'), 'git_blob_sha1': entry.get('sha'),
                'link_bytes': len(target), 'annex': None,
                'parent': {'object_bytes': parent_size, 'etag': parent_row['etag']},
                'mode_match': entry.get('mode') == '120000' and entry.get('type') == 'blob',
                'blob_git_match': _git_sha1(target) == entry.get('sha'),
                'size_match': False, 'checksum_basis': exc.code,
                'checksum_match': None, 'h0_t_sha256_match': None, 'ok': False}
    kind = annex['hash_kind']
    if kind == 'MD5':
        basis = 'etag_md5' if etag is not None else 'etag_unusable'
        checksum = etag is not None and annex['hash'] == etag
        h0_match = None
    elif kind == 'SHA256':
        if path in H0_T_SHA256:
            basis = 'h0_t_sha256'
            checksum = annex['hash'] == H0_T_SHA256[path]
            h0_match = checksum
        else:
            basis = 'sha256_without_pin'
            checksum = None
            h0_match = None
    else:
        basis = 'unsupported_backend'
        checksum = None
        h0_match = None
    mode_match = entry.get('mode') == '120000' and entry.get('type') == 'blob'
    blob_git_match = _git_sha1(target) == entry.get('sha')
    size_match = annex['size'] == parent_size
    ok = (mode_match and blob_git_match and size_match and checksum is True
          and h0_match is not False)
    return {'path': path, 'role': 'symlink', 'mode': entry.get('mode'),
            'type': entry.get('type'), 'git_blob_sha1': entry.get('sha'),
            'link_bytes': len(target), 'annex': annex,
            'parent': {'object_bytes': parent_size, 'etag': parent_row['etag']},
            'mode_match': mode_match, 'blob_git_match': blob_git_match,
            'size_match': size_match, 'checksum_basis': basis,
            'checksum_match': checksum, 'h0_t_sha256_match': h0_match, 'ok': ok}


def _unread_metadata_record(path: str, role: str, entry: dict, parent_row: dict,
                            mode_ok: bool, type_ok: bool) -> dict:
    return {'path': path, 'role': role, 'mode': entry.get('mode'), 'type': entry.get('type'),
            'git_blob_sha1': entry.get('sha'), 'content_sha1': None, 'bytes': None,
            'sha256': None, 'parent_sha256': parent_row['sha256'],
            'parent_bytes': parent_row['body_bytes'], 'mode_match': mode_ok,
            'type_match': type_ok, 'size_match': False, 'tree_size_match': False,
            'sha256_match': False, 'git_blob_match': False, 'ok': False}


def _unread_symlink_record(path: str, entry: dict, parent_row: dict,
                           mode_ok: bool, basis: str) -> dict:
    return {'path': path, 'role': 'symlink', 'mode': entry.get('mode'),
            'type': entry.get('type'), 'git_blob_sha1': entry.get('sha'),
            'link_bytes': None, 'annex': None,
            'parent': {'object_bytes': parent_row['object_bytes'], 'etag': parent_row['etag']},
            'mode_match': mode_ok, 'blob_git_match': False, 'size_match': False,
            'checksum_basis': basis, 'checksum_match': None,
            'h0_t_sha256_match': None, 'ok': False}


def _finish(receipt: dict, core: bool, complete: bool) -> dict:
    files, symlinks = receipt['files'], receipt['symlinks']
    metadata, expected_symlinks, _ = expected_paths()
    receipt['api']['within_budget'] = receipt['api']['used'] <= API_BUDGET
    receipt['raw']['within_budget'] = (receipt['raw']['used'] <= RAW_BUDGET
                                       and receipt['raw']['bytes'] <= RAW_TOTAL_MAX_BYTES)
    roles = {}
    for record in files:
        roles[record['role']] = roles.get(record['role'], 0) + 1
    metadata_ok = (len(files) == len(metadata)
                   and all(record['ok'] is True for record in files))
    symlink_ok = (len(symlinks) == len(expected_symlinks)
                  and all(record['ok'] is True for record in symlinks))
    receipt['counts'] = {
        'metadata_expected': len(metadata),
        'metadata_entries': len(files),
        'metadata_sha256_verified': sum(1 for r in files if r['sha256_match'] is True),
        'metadata_git_verified': sum(1 for r in files if r['git_blob_match'] is True),
        'symlinks_expected': len(expected_symlinks),
        'symlinks_entries': len(symlinks),
        'symlink_mode_verified': sum(1 for r in symlinks if r['mode_match'] is True),
        'symlink_size_verified': sum(1 for r in symlinks if r['size_match'] is True),
        'symlink_checksum_verified': sum(1 for r in symlinks if r['checksum_match'] is True),
        'h0_t_sha256_checked': sum(1 for r in symlinks
                                   if r['checksum_basis'] == 'h0_t_sha256'),
        'h0_t_sha256_verified': sum(1 for r in symlinks
                                    if r['h0_t_sha256_match'] is True),
        'unique_symlink_blobs': len({r['git_blob_sha1'] for r in symlinks
                                     if isinstance(r.get('git_blob_sha1'), str)}),
        'blob_requests': receipt['api']['blob_requests'],
        'roles': roles,
    }
    receipt['complete'] = bool(core and complete)
    if core and complete and metadata_ok and symlink_ok and not receipt['errors']:
        receipt['status'] = 'verified'
        receipt['binding'] = True
    elif core and complete:
        receipt['status'] = 'mismatch'
    else:
        receipt['status'] = 'failed_closed'
    return receipt


def bind(parent: dict, fetcher: Fetcher | None = None,
         blob_cache: dict[str, bytes] | None = None) -> dict:
    """Return a JSON-safe release-binding receipt for the pinned parent.

    ``blob_cache`` may supply already verified symlink target bytes keyed by
    git blob SHA-1; identical blobs are also fetched at most once per call.
    Per-file mismatches are recorded without aborting the remaining audit;
    only a failed tag/tree/transport evidence path forces ``failed_closed``.
    """
    fetcher = Fetcher() if fetcher is None else fetcher
    receipt = _base_receipt()
    try:
        receipt['parent'] = _validate_parent(parent)
    except ParentError as exc:
        _add_error(receipt, None, 'parent', exc.code)
        return _finish(receipt, core=False, complete=False)
    try:
        _resolve_tag(receipt, fetcher)
    except _Stop as exc:
        _add_error(receipt, None, 'tag', exc.code)
        return _finish(receipt, core=False, complete=False)

    metadata, symlinks, _ = expected_paths()
    selected = set(metadata) | set(symlinks)
    complete = True
    try:
        if receipt['api']['used'] >= API_BUDGET:
            raise _Stop('api_budget')
        receipt['api']['used'] += 1
        tree = fetch_tree(fetcher, selected, commit=COMMIT, cap=TREE_MAX_BYTES)
    except (FetchError, ValueError) as exc:
        code = exc.code if isinstance(exc, FetchError) else 'tree_selection'
        _add_error(receipt, None, 'tree', code)
        return _finish(receipt, core=True, complete=False)
    entries = tree['entries']
    receipt['tree'] = {'sha': tree['sha'], 'bytes': tree['bytes'],
                       'max_bytes': TREE_MAX_BYTES, 'selected': len(entries),
                       'missing_metadata': sorted(set(metadata) - set(entries)),
                       'missing_symlinks': sorted(set(symlinks) - set(entries))}
    for path in receipt['tree']['missing_metadata']:
        _add_error(receipt, path, 'tree', 'missing_tree_entry')
    for path in receipt['tree']['missing_symlinks']:
        _add_error(receipt, path, 'tree', 'missing_tree_entry')

    rows = {row['path']: row for row in parent['ledger']}
    for path in sorted(metadata):
        entry = entries.get(path)
        if entry is None:
            continue
        mode_ok = isinstance(entry.get('mode'), str) and entry['mode'].startswith('100')
        type_ok = entry.get('type') == 'blob'
        if not (mode_ok and type_ok):
            _add_error(receipt, path, 'metadata', 'not_regular_file')
            receipt['files'].append(_unread_metadata_record(
                path, metadata[path], entry, rows[path], mode_ok, type_ok))
            continue
        remaining = RAW_TOTAL_MAX_BYTES - receipt['raw']['bytes']
        if receipt['raw']['used'] >= RAW_BUDGET or remaining <= 0:
            _add_error(receipt, path, 'raw', 'raw_budget')
            complete = False
            continue
        receipt['raw']['used'] += 1
        try:
            body, nbytes = fetcher.raw(path, min(RAW_OBJECT_MAX_BYTES, remaining))
        except FetchError as exc:
            _add_error(receipt, path, 'raw', exc.code)
            complete = False
            continue
        receipt['raw']['bytes'] += nbytes
        record = _metadata_record(path, metadata[path], entry, rows[path], body)
        receipt['files'].append(record)
        if not record['ok']:
            code = ('sha256_mismatch' if not record['sha256_match'] else
                    'git_blob_mismatch' if not record['git_blob_match'] else
                    'size_or_mode_mismatch')
            _add_error(receipt, path, 'metadata', code)

    cache = {} if blob_cache is None else dict(blob_cache)
    for path in sorted(symlinks):
        entry = entries.get(path)
        if entry is None:
            continue
        if entry.get('mode') != '120000' or entry.get('type') != 'blob':
            _add_error(receipt, path, 'symlink', 'not_symlink')
            receipt['symlinks'].append(_unread_symlink_record(path, entry, rows[path], False, 'unread'))
            continue
        size = entry.get('size')
        if not _is_int(size) or not 0 < size < BLOB_MAX_BYTES:
            _add_error(receipt, path, 'symlink', 'symlink_size')
            receipt['symlinks'].append(_unread_symlink_record(path, entry, rows[path], True, 'unread'))
            continue
        sha = entry.get('sha')
        target = None
        cached = cache.get(sha) if isinstance(sha, str) else None
        if isinstance(cached, (bytes, bytearray)):
            candidate = bytes(cached)
            if len(candidate) == size and _git_sha1(candidate) == sha:
                target = candidate
        if target is None:
            if receipt['api']['used'] >= API_BUDGET:
                _add_error(receipt, path, 'symlink', 'api_budget')
                complete = False
                continue
            receipt['api']['used'] += 1
            receipt['api']['blob_requests'] += 1
            try:
                target = fetch_blob(fetcher, entry)
            except FetchError as exc:
                _add_error(receipt, path, 'symlink', exc.code)
                complete = False
                continue
            cache[sha] = target
        record = _symlink_record(path, entry, target, rows[path])
        receipt['symlinks'].append(record)
        if not record['ok']:
            code = (record['checksum_basis'] if record['annex'] is None else
                    'annex_size_mismatch' if not record['size_match'] else
                    'annex_checksum_mismatch')
            _add_error(receipt, path, 'symlink', code)
    return _finish(receipt, core=True, complete=complete)
