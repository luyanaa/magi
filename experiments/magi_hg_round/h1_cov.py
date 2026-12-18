"""H1-Cov: sealed MSC execution, no task, dynamics, donor, or signal export."""
import argparse
from hashlib import md5, sha256
from http.client import HTTPSConnection
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import nibabel as nib
import numpy as np
import scipy

from . import h0_l_r2c as extraction
from . import h1_multivariate as h1

ROOT = Path(__file__).resolve().parents[2]
LOCK = h1.ROOT / 'h1_cov_v1_execution_lock.json'
OUTPUT = h1.ROOT / 'h1_cov_v1_results.json'
ATLAS = ROOT / 'atlas.dlabel.nii'
ARMS = ('C0', 'C1', 'C2', 'C3')


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _inputs(pin):
    raw = LOCK.read_bytes()
    _require(sha256(raw).hexdigest() == pin, 'wrong execution lock')
    lock = json.loads(raw)
    for path, expected in lock['sha256'].items():
        _require(sha256((ROOT / path).read_bytes()).hexdigest() == expected, f'pin changed: {path}')
    runtime = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                   nibabel=nib.__version__, architecture=platform.machine())
    _require(runtime == lock['runtime'], 'runtime changed')
    proto = json.loads((ROOT / extraction.PROTOCOL_PATH).read_bytes())
    source = proto['source']
    _require(source['bucket_host'] == extraction.HOST, 'unrecognized bucket')
    objects = source['objects']
    _require(len(objects) == 40 and sum(x['bytes'] for x in objects) == 3085721295, 'object budget')
    scans = {}
    for obj in objects:
        key = tuple(obj['key'].split('/')[2:4])
        kind = 'dtseries' if obj['key'].endswith('.dtseries.nii') else 'confounds'
        scans.setdefault(key, {})[kind] = obj
    _require(len(scans) == 20 and all(len(v) == 2 for v in scans.values()), 'scan pairing')
    history = json.loads((ROOT / extraction.HISTORY_PATH).read_bytes())
    targets = {(t['subject'], t['target']): t['history']['4'] for t in history['targets']}
    _require(len(targets) == 12 and all((s, p) in scans and p < t for (s, t), past in targets.items()
                                       for p in past), 'inputs must be processed before use')
    atlas = source['atlas']
    _require(ATLAS.stat().st_size == atlas['bytes'] and sha256(ATLAS.read_bytes()).hexdigest() == atlas['sha256'],
             'atlas does not match the original')
    labels = np.asarray(nib.load(ATLAS).get_fdata()[0], dtype=np.int32)
    _require(labels.shape == (64984,) and np.array_equal(np.unique(labels), np.arange(101)), 'atlas labels')
    return scans, targets, labels, lock


def _fetch(obj, path, receipts):
    url = urlsplit(extraction.HOST + '/' + obj['key'])
    etag = '"' + obj['etag_md5'] + '"'
    for method in ('HEAD', 'GET'):
        rec = {'method': method, 'key': obj['key'], 'body_bytes': 0}
        receipts.append(rec)
        conn = HTTPSConnection(url.hostname, timeout=180)
        try:
            conn.request(method, url.path, headers={'If-Match': etag, 'Accept-Encoding': 'identity'})
            with conn.getresponse() as response:
                rec.update(status=response.status, etag=response.getheader('ETag'),
                           length=response.getheader('Content-Length'))
                _require(response.status == 200 and rec['etag'] == etag and rec['length'] == str(obj['bytes'])
                         and response.getheader('Content-Encoding', 'identity') == 'identity'
                         and response.getheader('Transfer-Encoding') is None, 'object identity mismatch')
                if method == 'GET':
                    m, h = md5(), sha256()
                    with path.open('xb') as dest:
                        while block := response.read(1 << 20):
                            rec['body_bytes'] += len(block)
                            m.update(block)
                            h.update(block)
                            dest.write(block)
                    rec.update(md5=m.hexdigest(), sha256=h.hexdigest())
                    _require(rec['body_bytes'] == obj['bytes'] and rec['md5'] == obj['etag_md5'],
                             'truncated or corrupted object')
        finally:
            conn.close()


def _scan(objects, labels, expected, receipts):
    with TemporaryDirectory(dir=ROOT) as folder:
        conf = Path(folder) / 'confounds.tsv'
        image = Path(folder) / 'rest.dtseries.nii'
        _fetch(objects['confounds'], conf, receipts)
        _fetch(objects['dtseries'], image, receipts)
        ex = extraction.extract_scan(image, conf.read_bytes(), labels, None)
    _require(ex['scorable'], ex.get('reason', 'unscorable scan'))
    _require(ex['digest'] == expected, 'parcel digest differs from R2-C')
    _require(ex['L'] >= h1.ORIGINS[-1] + h1.H and np.isfinite(ex['matrix']).all(), 'incomplete scan')
    return ex['matrix'], {key: ex[key] for key in ('digest', 'L', 'n_nss')}


def _dense_audit(day, history):
    """Independent 400-D path covariance and density, with no innovation whitening."""
    def zscore(x):
        return (x - x.mean(axis=0)) / x.std(axis=0)

    def second(residual):
        cov = residual.T @ residual / len(residual)
        diag = np.diag(np.diag(cov))
        ridge = np.eye(len(cov)) * 1e-6
        return diag + ridge, (cov + diag) / 2 + ridge

    blocks = np.stack([zscore(scan[t-27:t]) for scan in history for t in h1.ORIGINS])
    scores = []
    for t in h1.ORIGINS:
        local = day[t-27:t]
        z = zscore(local)
        d = np.clip(np.einsum('ij,ij->j', z[1:], z[:-1]) / np.square(z[:-1]).sum(0), 0., .995)
        c0, c1 = second(z[1:] - z[:-1] * d)
        _, c2 = second((blocks[:, 1:] - blocks[:, :-1] * d).reshape(832, 100))
        powers = d ** np.arange(5)[:, None]
        error = ((day[t:t+4] - local.mean(0)) / local.std(0) - z[-1] * powers[1:]).ravel()
        propagation = np.zeros((400, 400))
        for i in range(4):
            for j in range(i + 1):
                propagation[100*i:100*(i+1), 100*j:100*(j+1)] = np.diag(powers[i-j])
        window = {'origin': t}
        for arm, q in zip(ARMS, (c0, c1, c2, (c1+c2)/2), strict=True):
            cov = propagation @ np.kron(np.eye(4), q) @ propagation.T
            sign, logdet = np.linalg.slogdet(cov)
            _require(sign > 0, 'singular path covariance')
            window[arm] = float((np.log(2*np.pi) + (logdet + error @ np.linalg.solve(cov, error))/400)/2)
        scores.append(window)
    return scores


def _evaluate(scans, targets, load):
    completed, daily, notes, metadata = {}, {}, [], {}
    for key in sorted(scans):
        subject, session = key
        day, metadata['_'.join(key)] = load(key)
        if key in targets:
            prior = targets[key]
            row = h1.evaluate_day(day, completed, key)
            audit = _dense_audit(day, [completed[subject, p] for p in prior])
            for arm in ARMS:
                delta = abs(np.mean([w[arm] for w in audit]) - row[arm]['joint_nll'])
                _require(delta <= 1e-9, 'joint NLL audit discrepancy')
            _require(row['C0']['coverage_90'] == row['C1']['coverage_90'], 'marginal variance changed')
            daily[key] = row
            notes.append(dict(subject=subject, target=session, history=prior, scores=row, dense_nll=audit))
        # Only a completed day may enter another day's history, and never across people.
        completed[key] = day
        if session == 'ses-func10':
            completed.clear()
        print('completed', subject, session, flush=True)
    return dict(scan_meta=metadata, days=notes, primary=h1.primary_summary(daily),
                donor_status=h1.COV['donor_status'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', metavar='LOCK_SHA256')
    mode.add_argument('--execute-once', metavar='LOCK_SHA256')
    args = parser.parse_args()
    pin = args.preflight or args.execute_once
    scans, targets, labels, lock = _inputs(pin)
    if args.preflight:
        rng = np.random.default_rng(17)
        simulated = _evaluate(scans, targets, lambda key: (rng.normal(size=(814, 100)), {}))
        print('synthetic full grid and dense NLL audit:', len(simulated['days']), 'days')
        return
    # Exclusive reservation before any request. A failed or interrupted run consumes this launch.
    result = dict(schema='magi_hg.h1_cov.results.v1', execution_lock_sha256=pin, receipts=[],
                  status='aborted', scored=False, promotion='none', retrospective=True)
    with OUTPUT.open('x') as out:
        try:
            def load(key):
                return _scan(scans[key], labels, lock['matrix_sha256']['_'.join(key)], result['receipts'])
            measured = _evaluate(scans, targets, load)
            json.dumps(measured, allow_nan=False)
            result.update(measured, status='complete')
        except BaseException as error:
            result['failure'] = type(error).__name__
            raise
        finally:
            result['body_bytes'] = sum(r['body_bytes'] for r in result['receipts'])
            json.dump(result, out, indent=2, allow_nan=False)
            out.write('\n')


if __name__ == '__main__':
    main()
