"""HNU1 admission: inspect public catalogues and site-specific object names only."""
from collections import Counter, defaultdict
from hashlib import sha256
from http.client import HTTPSConnection, HTTPException
import json
from pathlib import Path
import re
from urllib.parse import urlencode, urlsplit
from xml.etree import ElementTree as ET

from .launch_contract import ROOT, pinned_json

PIN = {'path': 'results/magi_hg/h1_cov_p_short_hnu1_v1_protocol.json',
       'sha256': 'e366f106219bdeba1240f128ab65abd12413611976e2b1c5779a463c266839f6'}
OUT = ROOT / 'results/magi_hg/h1_cov_p_short_hnu1_v1_inventory.json'
SITE = re.compile(r'hnu[_-]?1', re.I)
GROUP = re.compile(r'raw(?:data)?(?:bids)?|bids|phenotyp(?:e|ic)(?:data)?|metadata', re.I)
SITE_FILE = re.compile(r'hnu[_-]?1[._-]', re.I)
NS = '{http://s3.amazonaws.com/doc/2006-03-01/}'


def plan():
    cfg = pinned_json(PIN)
    for parent in pinned_json(cfg['screen'])['parents']:
        pinned_json(parent)
    return cfg


def digest(text):
    return sha256(text.encode()).hexdigest()


class Reader:
    def __init__(self, access):
        self.access = access
        self.ledger = []
        self.used = 0
        self.pages = 0

    def get(self, url, kind):
        cap = min(self.access['max_page_bytes'], self.access['max_bytes'] - self.used)
        if (cap <= 0 or len(self.ledger) >= self.access['max_requests'] or
                (kind == 'listing' and self.pages >= self.access['max_listing_pages'])):
            raise ValueError('limit')
        self.pages += kind == 'listing'
        rec = dict(kind=kind, request_sha256=digest(url), status=None, body_bytes=0)
        self.ledger.append(rec)
        parts = urlsplit(url)
        conn = HTTPSConnection(parts.hostname, timeout=35)
        try:
            conn.request('GET', parts.path + ('?' + parts.query if parts.query else ''),
                         headers={'Accept-Encoding': 'identity', 'User-Agent': 'HNU1-metadata-audit/1'})
            with conn.getresponse() as response:
                rec['status'] = response.status
                if response.status != 200:
                    return None
                size = response.getheader('Content-Length')
                if (response.getheader('Content-Encoding', 'identity') != 'identity' or
                        (size is not None and (not size.isdecimal() or not 0 < int(size) <= cap))):
                    rec['error'] = 'header_or_budget'
                    return None
                data = response.read(cap)
                self.used += len(data)
                rec['body_bytes'] = len(data)
                if not data or (len(data) != int(size) if size else len(data) == cap):
                    rec['error'] = 'length_or_budget'
                    return None
                rec['sha256'] = sha256(data).hexdigest()
                return data
        except (HTTPException, OSError) as exc:
            # Reserve the entire allowance if a failed transfer may have read bytes.
            self.used += cap
            rec.update(error=type(exc).__name__, reserved=cap)
            return None
        finally:
            conn.close()


def classify(name):
    leaf = name.rsplit('/', 1)[-1].lower()
    if leaf.endswith(('.nii', '.nii.gz')):
        if ('task-rest' in leaf and leaf.endswith(('_bold.nii', '_bold.nii.gz'))) or re.fullmatch(
                r'(?:rest|func|resting)[_-]?\d*\.nii(?:\.gz)?', leaf):
            return 'rest_image'
        return 'other_image'
    if leaf.endswith(('.tar.gz', '.tar', '.tgz', '.zip', '.rar', '.7z')):
        return 'archive'
    if leaf.endswith(('_sessions.tsv', '_scans.tsv')):
        return 'sessions' if leaf.endswith('_sessions.tsv') else 'scans'
    if leaf.endswith('.json') and 'task-rest' in leaf and leaf.endswith('_bold.json'):
        return 'rest_json'
    if re.fullmatch(r'readme(?:\.txt|\.md)?|dataset_description\.json|(?:sessions|scans)\.json', leaf):
        return 'documentation'
    if 'phenotyp' in leaf and leaf.endswith(('.tsv', '.csv')):
        return 'phenotype_header'
    if leaf.endswith(('.tsv', '.csv', '.json', '.txt', '.xlsx', '.xls')):
        return 'other_metadata'
    return 'other'


def catalog(raw, url):
    if raw is None:
        return {'status': 'unavailable'}
    try:
        entry = json.loads(raw)
        if 'figshare.com' in url:
            if entry['id'] != 2007483 or entry['doi'].split('.v')[0] != '10.6084/m9.figshare.2007483':
                raise ValueError
            files = entry['files']
            info = dict(version=entry['version'], file_count=len(files),
                        file_types=dict(Counter(classify(f['name']) for f in files)),
                        advertised_bytes=sum(f['size'] for f in files))
            title = entry['title']
        else:
            record = entry['data']
            if record['id'].lower() != url.split('/dois/')[1].lower():
                raise ValueError
            fields = record['attributes']
            title = ' '.join(t['title'] for t in fields['titles'])
            info = dict(doi_state=fields['state'])
        return dict(status='bound_record', title_mentions_site=bool(re.search('hangzhou|hnu', title, re.I)), **info)
    except (KeyError, ValueError, TypeError, AttributeError):
        return {'status': 'unbound_or_malformed'}


def listing(reader, prefix, *, site):
    """Complete one prefix, or fail closed. Never follow a server-provided URL."""
    root = reader.access['root']
    if not prefix.startswith(root) or not prefix.endswith('/'):
        raise ValueError('prefix')
    path = prefix[len(root):].rstrip('/').split('/') if prefix != root else []
    if site and (not path or not SITE.fullmatch(path.pop())):
        raise ValueError('site')
    if len(path) > 2 or not all(GROUP.fullmatch(p) for p in path):
        raise ValueError('group')
    params = {'list-type': '2', 'prefix': prefix, 'max-keys': 1000}
    if not site:
        params['delimiter'] = '/'
    groups, files, tokens = set(), {}, set()
    while True:
        raw = reader.get(reader.access['s3'] + '?' + urlencode(params), 'listing')
        if not raw:
            raise ValueError('unavailable')
        doc = ET.fromstring(raw)
        if (doc.tag != NS + 'ListBucketResult' or doc.findtext(NS+'Name') != 'fcp-indi' or
                doc.findtext(NS+'Prefix') != prefix or doc.findtext(NS+'Delimiter', '') != params.get('delimiter', '')):
            raise ValueError('wrong_scope')
        items, dirs = doc.findall(NS+'Contents'), doc.findall(NS+'CommonPrefixes')
        if len(items) + len(dirs) != int(doc.findtext(NS+'KeyCount', '-1')) or (site and dirs):
            raise ValueError('page_shape')
        for d in dirs:
            child = d.findtext(NS+'Prefix', '')
            if not child.startswith(prefix) or not re.fullmatch('[^/]+/', child[len(prefix):]) or child in groups:
                raise ValueError('group_scope')
            groups.add(child)
        for obj in items:
            key = obj.findtext(NS+'Key', '')
            if not key.startswith(prefix) or key in files or (not site and '/' in key[len(prefix):]):
                raise ValueError('object_scope')
            if key == prefix or (not site and not SITE_FILE.match(key[len(prefix):])):
                continue
            files[key] = (int(obj.findtext(NS+'Size', '-1')), obj.findtext(NS+'ETag', ''))
        truncated = doc.findtext(NS+'IsTruncated')
        if truncated == 'false':
            return groups, files
        token = doc.findtext(NS+'NextContinuationToken')
        if truncated != 'true' or not token or token in tokens:
            raise ValueError('incomplete_page')
        tokens.add(token)
        params['continuation-token'] = token


def summarize(files, prefix):
    counts, sessions = Counter(), defaultdict(Counter)
    etags, invalid, paths = set(), 0, []
    for key, (size, etag) in files.items():
        kind = classify(key)
        counts[kind] += 1
        if kind != 'rest_image':
            continue
        paths.append(digest(key + '\0' + str(size) + '\0' + etag))
        parts = key[len(prefix):].split('/')
        if (size <= 0 or not etag or len(parts) < 4 or
                not re.fullmatch(r'(?:sub-)?[0-9]+', parts[0]) or
                not re.fullmatch(r'(?:ses-|session_)[a-zA-Z0-9]+', parts[1])):
            invalid += 1
            continue
        etags.add(etag)
        sessions[parts[0]][parts[1]] += 1
    return dict(objects=len(files), types=dict(counts), rest_subjects=len(sessions),
                rest_sessions=sum(map(len, sessions.values())),
                ten_single_run_labels=sum(len(v) == 10 and max(v.values()) == 1 for v in sessions.values()),
                invalid_rest=invalid, distinct_rest_etags=len(etags),
                manifest_sha256=digest(''.join(sorted(paths))) if paths else None)


def inventory(cfg, reader):
    access = cfg['access']
    catalogs = [catalog(reader.get(url, 'catalog'), url) for url in access['catalogs']]
    queue = [(access['root'], False)]
    axes, candidates = [], {}
    for prefix, site in queue:
        try:
            groups, files = listing(reader, prefix, site=site)
        except (ET.ParseError, ValueError):
            axes.append(dict(prefix=prefix, status='incomplete'))
            continue
        for group in sorted(groups):
            leaf = group[len(prefix):-1]
            if SITE.fullmatch(leaf):
                queue.append((group, True))
            elif GROUP.fullmatch(leaf) and prefix[len(access['root']):].count('/') < 2:
                queue.append((group, False))
        axes.append(dict(prefix=prefix, status='listed', **summarize(files, prefix)))
        for key, identity in files.items():
            if classify(key) in {'sessions', 'scans', 'rest_json', 'documentation', 'phenotype_header'}:
                candidates[key] = identity
    return dict(catalogs=catalogs, axes=axes, text_candidates=len(candidates),
                candidate_digest=digest(json.dumps(candidates, sort_keys=True)),
                certified_common_cut_people=None, verified_days=None, status='HOLD',
                signal_authorized=False, signal_bytes=0, scored=False, promotion='none',
                requests=len(reader.ledger), bytes_charged=reader.used, ledger=reader.ledger), candidates


def run_once():
    cfg = plan()
    with OUT.open('x') as stream:
        data, candidates = inventory(cfg, Reader(cfg['access']))
        data.update(schema='magi_hg.h1_cov_p_short.hnu1.inventory.v1', protocol=PIN,
                    source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return data, candidates
