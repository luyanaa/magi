"""H1-Dyn: sealed single-pass MSC01/02 low-rank conditional-mean dynamics execution."""
from __future__ import annotations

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
LOCK = h1.ROOT / 'h1_dyn_v1_execution_lock.json'
OUTPUT = h1.ROOT / 'h1_dyn_v1_results.json'


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _inputs(pin: str):
    raw = LOCK.read_bytes()
    _require(sha256(raw).hexdigest() == pin, 'wrong execution lock')
    lock = json.loads(raw)
    for path, expected in lock['sha256'].items():
        _require(sha256((ROOT / path).read_bytes()).hexdigest() == expected, f'pin changed: {path}')
    runtime = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        nibabel=nib.__version__,
        architecture=platform.machine(),
    )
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
    _require(
        len(targets) == 12
        and all((s, p) in scans and p < t for (s, t), past in targets.items() for p in past),
        'inputs must be processed before use',
    )
    return scans, targets, source['atlas'], lock


def _fetch_atlas(atlas_meta: dict, dest: Path) -> dict:
    url = urlsplit(atlas_meta['url'])
    conn = HTTPSConnection(url.hostname, timeout=180)
    try:
        conn.request('GET', url.path, headers={'Accept-Encoding': 'identity'})
        with conn.getresponse() as response:
            _require(response.status == 200, f'atlas download failed: {response.status}')
            _require(
                response.getheader('Content-Encoding', 'identity') == 'identity'
                and response.getheader('Transfer-Encoding') is None,
                'unexpected atlas encoding',
            )
            digest = sha256()
            size = 0
            with dest.open('xb') as out:
                while chunk := response.read(1 << 20):
                    size += len(chunk)
                    digest.update(chunk)
                    out.write(chunk)
    finally:
        conn.close()
    got_sha = digest.hexdigest()
    _require(size == int(atlas_meta['bytes']) and got_sha == atlas_meta['sha256'], 'atlas digest mismatch')
    return {'url': atlas_meta['url'], 'bytes': size, 'sha256': got_sha, 'status': 200}


def _fetch_object(obj: dict, path: Path, receipts: list[dict]) -> None:
    url = urlsplit(extraction.HOST + '/' + obj['key'])
    etag = '"' + obj['etag_md5'] + '"'
    for method in ('HEAD', 'GET'):
        rec = {'method': method, 'key': obj['key'], 'body_bytes': 0}
        receipts.append(rec)
        conn = HTTPSConnection(url.hostname, timeout=180)
        try:
            conn.request(method, url.path, headers={'If-Match': etag, 'Accept-Encoding': 'identity'})
            with conn.getresponse() as response:
                rec.update(
                    status=response.status,
                    etag=response.getheader('ETag'),
                    length=response.getheader('Content-Length'),
                )
                _require(
                    response.status == 200
                    and rec['etag'] == etag
                    and rec['length'] == str(obj['bytes'])
                    and response.getheader('Content-Encoding', 'identity') == 'identity'
                    and response.getheader('Transfer-Encoding') is None,
                    'object identity mismatch',
                )
                if method == 'GET':
                    m, h = md5(), sha256()
                    with path.open('xb') as dest:
                        while block := response.read(1 << 20):
                            rec['body_bytes'] += len(block)
                            m.update(block)
                            h.update(block)
                            dest.write(block)
                    rec.update(md5=m.hexdigest(), sha256=h.hexdigest())
                    _require(
                        rec['body_bytes'] == obj['bytes'] and rec['md5'] == obj['etag_md5'],
                        'truncated or corrupted object',
                    )
        finally:
            conn.close()


def _scan(objects: dict, labels: np.ndarray, expected_digest: str, receipts: list[dict]):
    with TemporaryDirectory(prefix='magi_h1_dyn_scan_', dir='/tmp') as folder:
        tmp = Path(folder)
        conf = tmp / 'confounds.tsv'
        image = tmp / 'rest.dtseries.nii'
        _fetch_object(objects['confounds'], conf, receipts)
        _fetch_object(objects['dtseries'], image, receipts)
        ex = extraction.extract_scan(image, conf.read_bytes(), labels, None)
    _require(ex['scorable'], ex.get('reason', 'unscorable scan'))
    _require(ex['digest'] == expected_digest, 'parcel digest differs from R2-C/H1-Cov')
    _require(ex['L'] >= h1.ORIGINS[-1] + h1.H and np.isfinite(ex['matrix']).all(), 'incomplete scan')
    return ex['matrix'], {key: ex[key] for key in ('digest', 'L', 'n_nss')}


def direct_dynamics_audit(day: np.ndarray, history_days: list[np.ndarray]) -> dict[str, float]:
    """Independent implementation of D+UV^T rollout MSE without calling h1.dynamics_scores."""
    def zscore(block: np.ndarray) -> np.ndarray:
        return (block - block.mean(axis=0)) / block.std(axis=0)

    def diag_ar(z: np.ndarray) -> np.ndarray:
        zx, zy = z[:-1], z[1:]
        return np.clip(np.sum(zx * zy, axis=0) / np.sum(zx * zx, axis=0), 0.0, 0.995)

    def ridge_res(zx: np.ndarray, zy: np.ndarray, d_vec: np.ndarray) -> np.ndarray:
        n_pairs, p = zx.shape
        gram = zx.T @ zx + float(n_pairs) * np.eye(p)
        return np.linalg.solve(gram, zx.T @ (zy - zx * d_vec))

    h_blocks = np.stack([zscore(hd[t - 27:t]) for hd in history_days for t in h1.ORIGINS])
    hx = h_blocks[:, :-1].reshape(-1, day.shape[1])
    hy = h_blocks[:, 1:].reshape(-1, day.shape[1])
    d_prior = diag_ar(np.vstack([hx[:1], hx]))  # direct formula computed below
    d_prior = np.clip(np.sum(hx * hy, axis=0) / np.sum(hx * hx, axis=0), 0.0, 0.995)
    frozen = ridge_res(hx, hy, d_prior)

    per_origin = []
    for t in h1.ORIGINS:
        ctx = day[t - 27:t]
        mu = ctx.mean(axis=0)
        sd = ctx.std(axis=0)
        z = (ctx - mu) / sd
        truth = (day[t:t + 4] - mu) / sd
        d_vec = diag_ar(z)
        today = ridge_res(z[:-1], z[1:], d_vec)

        diag_preds = np.vstack([z[-1] * (d_vec ** step) for step in range(1, 5)])
        out = {'diagonal': float(np.mean(np.square(diag_preds - truth)))}
        for name, corr in (
            ('local', today),
            ('frozen', frozen),
            ('shrink_only', 0.5 * today),
            ('adapted', 0.5 * today + 0.5 * frozen),
        ):
            u, s, vt = np.linalg.svd(corr, full_matrices=False)
            for rank in (1, 2, 4, 8):
                a = np.diag(d_vec) + (u[:, :rank] * s[:rank]) @ vt[:rank]
                op_norm = np.linalg.norm(a, 2)
                if op_norm > 0.995:
                    a = a / (op_norm / 0.995)
                state = z[-1].copy()
                preds = []
                for _ in range(4):
                    state = state @ a
                    preds.append(state.copy())
                out[f'{name}_r{rank}'] = float(np.mean(np.square(np.vstack(preds) - truth)))
        per_origin.append(out)
    return {k: float(np.mean([row[k] for row in per_origin])) for k in per_origin[0]}


def _evaluate(scans: dict, targets: dict, load) -> dict:
    completed, daily, notes, metadata = {}, {}, [], {}
    max_audit_diff = 0.0
    for key in sorted(scans):
        subject, session = key
        day, metadata['_'.join(key)] = load(key)
        if key in targets:
            prior = targets[key]
            row = h1.evaluate_day(day, completed, key, dynamics=True)
            audit_row = direct_dynamics_audit(day, [completed[subject, p] for p in prior])
            _require(set(row) == set(audit_row), 'dynamics arm key mismatch')
            day_diff = max(abs(row[arm] - audit_row[arm]) for arm in row)
            _require(day_diff <= 1e-12, f'direct dynamics audit discrepancy: {day_diff}')
            max_audit_diff = max(max_audit_diff, day_diff)
            daily[key] = row
            notes.append(
                {
                    'subject': subject,
                    'target': session,
                    'history': prior,
                    'scores': row,
                    'audit_scores': audit_row,
                    'max_audit_diff': day_diff,
                }
            )
        completed[key] = day
        if session == 'ses-func10':
            completed.clear()
        print('completed', subject, session, flush=True)
    return {
        'scan_meta': metadata,
        'days': notes,
        'max_audit_diff': max_audit_diff,
        'primary': h1.primary_summary(daily, dynamics=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', metavar='LOCK_SHA256')
    mode.add_argument('--execute-once', metavar='LOCK_SHA256')
    args = parser.parse_args()
    pin = args.preflight or args.execute_once
    scans, targets, atlas_meta, lock = _inputs(pin)
    if args.preflight:
        rng = np.random.default_rng(19)
        simulated = _evaluate(scans, targets, lambda key: (rng.normal(size=(814, 100)), {}))
        print(
            'synthetic full grid and direct dynamics audit:',
            len(simulated['days']),
            'days; max_diff=',
            simulated['max_audit_diff'],
        )
        return

    result = {
        'schema': 'magi_hg.h1_dyn.results.v1',
        'execution_lock_sha256': pin,
        'atlas_receipt': None,
        'receipts': [],
        'status': 'aborted',
        'scored': False,
        'promotion': 'none',
        'retrospective': True,
    }
    with OUTPUT.open('x') as out:
        try:
            with TemporaryDirectory(prefix='magi_h1_dyn_atlas_', dir='/tmp') as atlas_dir:
                atlas_path = Path(atlas_dir) / 'atlas.dlabel.nii'
                result['atlas_receipt'] = _fetch_atlas(atlas_meta, atlas_path)
                labels = np.asarray(nib.load(atlas_path).get_fdata()[0], dtype=np.int32)
            _require(
                labels.shape == (64984,) and np.array_equal(np.unique(labels), np.arange(101)),
                'atlas labels mismatch',
            )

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
