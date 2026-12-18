"""Fetch only frozen HNU1 timing metadata. Retain contents in memory for aggregate checks."""
from collections import Counter
from hashlib import md5, sha256
from http.client import HTTPSConnection, HTTPException
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from . import h1_cov_p_short_hnu1 as inventory
from .launch_contract import ROOT, pinned_json

PIN = {'path': 'results/magi_hg/h1_cov_p_short_hnu1_v1_text_protocol.json',
       'sha256': 'dafa9685a1744afbab60ed70c36cbdfd2cf1315d922f484c6f471f2a7457b733'}
OUT = ROOT / 'results/magi_hg/h1_cov_p_short_hnu1_v1_text_receipts.json'


def select(candidates):
    subset = pinned_json(PIN)
    prior = pinned_json(subset['inventory'])
    cfg = inventory.plan()
    if (prior['protocol'] != inventory.PIN or prior['candidate_digest'] != subset['candidate_digest'] or
            inventory.digest(json.dumps(candidates, sort_keys=True)) != subset['candidate_digest']):
        raise ValueError('unbound inventory')
    counts = Counter()
    for key, (size, etag) in candidates.items():
        path = key.removeprefix(subset['prefix'])
        if path == 'task-rest_bold.json':
            kind = 'rest_json'
        elif re.fullmatch(r'(sub-[0-9]+)/\1_sessions\.tsv', path):
            kind = 'sessions'
        else:
            raise ValueError('unlisted text type')
        if (path == key or size != subset['files'][kind]['bytes_each'] or
                not re.fullmatch('"[0-9a-f]{32}"', etag)):
            raise ValueError('unbound text identity')
        counts[kind] += 1
    if (counts != {k: v['count'] for k, v in subset['files'].items()} or
            prior['requests'] + len(candidates) > cfg['access']['max_requests'] or
            prior['bytes_charged'] + sum(n for n, _ in candidates.values()) > cfg['access']['max_bytes']):
        raise ValueError('incomplete or over budget')
    return urlsplit(cfg['access']['s3']).hostname


def fetch(host, key, size, etag):
    rec = dict(kind=inventory.classify(key), status=None, body_bytes=0, key_sha256=inventory.digest(key))
    conn = HTTPSConnection(host, timeout=25)
    try:
        conn.request('GET', '/' + key, headers={'If-Match': etag, 'Accept-Encoding': 'identity'})
        with conn.getresponse() as resp:
            rec['status'] = resp.status
            if (resp.status != 200 or resp.getheader('ETag') != etag or
                    resp.getheader('Content-Length') != str(size) or
                    resp.getheader('Content-Encoding', 'identity') != 'identity'):
                rec['error'] = 'unbound_response'
                return rec, None
            raw = resp.read(size)
            rec['body_bytes'] = len(raw)
            if len(raw) != size or md5(raw, usedforsecurity=False).hexdigest() != etag[1:-1]:
                rec['error'] = 'content_mismatch'
                return rec, None
            rec['sha256'] = sha256(raw).hexdigest()
            return rec, raw.decode('utf-8-sig')
    except (OSError, HTTPException, UnicodeError) as e:
        rec['error'] = type(e).__name__
        return rec, None
    finally:
        conn.close()


def run_once(candidates):
    host = select(candidates)
    texts = {'sessions': [], 'rest_json': []}
    ledger = []
    with OUT.open('x') as stream:
        for key, (size, etag) in sorted(candidates.items()):
            rec, text = fetch(host, key, size, etag)
            ledger.append(rec)
            if text is not None:
                texts[rec['kind']].append(text)
        data = dict(schema='magi_hg.h1_cov_p_short.hnu1.text_receipts.v1', protocol=PIN,
                    source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    ledger=ledger, requests=len(ledger), bytes_reserved=sum(n for n, _ in candidates.values()),
                    bytes_read=sum(r['body_bytes'] for r in ledger), signal_bytes=0,
                    signal_authorized=False, scored=False, promotion='none')
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return texts
