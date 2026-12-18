"""H0-L-R2-C independent replay auditor.

Written and frozen BEFORE the main execution completes. Re-downloads the pinned objects
and verifies two distinct layers:

LAYER A - reproducibility (bitwise): re-extract with the SAME deterministic summation
  order (np.add.at). The archived matrix_sha256 digests must match bitwise. Scoring
  recomputed through the frozen driver machinery must then reproduce every archived
  cell field exactly; any deviation means the archive is not replayable.

LAYER B - extraction correctness (tolerance): re-aggregate with an INDEPENDENT
  implementation (explicit per-parcel boolean gathers, different float summation order).
  Max abs difference vs the layer-A matrix must be below frozen tolerance 1e-9
  (BOLD values are O(100); double-precision reorder noise is ~1e-12).

Output: results/magi_hg/h0_l_r2c_v1_audit.json; never modifies the results file.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
import importlib.util

_spec = importlib.util.spec_from_file_location(
    'h0lr2c', os.path.join(_ROOT, 'experiments/magi_hg_round/h0_l_r2c.py'))
drv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(drv)

RESULTS = 'results/magi_hg/h0_l_r2c_v1_results.json'
AUDIT_OUT = 'results/magi_hg/h0_l_r2c_v1_audit.json'
TOL = 1e-9


def build_rowlabels(ax1, labels):
    """v1.1: vertex-index mapping shared by both layers."""
    name = np.asarray(ax1.name)
    vertex = np.asarray(ax1.vertex)
    lv = vertex[np.flatnonzero(name == 'CIFTI_STRUCTURE_CORTEX_LEFT')]
    rv = vertex[np.flatnonzero(name == 'CIFTI_STRUCTURE_CORTEX_RIGHT')]
    rowlabel = np.empty(59412, dtype=np.int32)
    rowlabel[:29696] = labels[:32492][lv]
    rowlabel[29696:59412] = labels[32492:64984][rv]
    return rowlabel


def extract_same_order(dtseries_path, labels, counts, n_lead):
    """Layer A: same deterministic order as the driver (v1.1)."""
    import nibabel as nib
    img = nib.load(dtseries_path)
    ax1 = img.header.get_axis(1)
    rowlabel = build_rowlabels(ax1, labels)
    rowcounts = np.bincount(rowlabel, minlength=101).astype(np.float64)
    data = np.asanyarray(img.dataobj).astype(np.float64)
    cort = data[:, :59412]
    T = cort.shape[0]
    sums = np.zeros((T, 101))
    np.add.at(sums.T, rowlabel, cort.T)
    mat = sums[:, 1:] / rowcounts[1:]
    return np.ascontiguousarray(mat[n_lead:])


def independent_extract(dtseries_path, labels, counts, n_lead):
    """Layer B: independent per-parcel boolean gathers (v1.1)."""
    import nibabel as nib
    img = nib.load(dtseries_path)
    ax1 = img.header.get_axis(1)
    rowlabel = build_rowlabels(ax1, labels)
    data = np.asanyarray(img.dataobj).astype(np.float64)
    cort = data[:, :59412]
    T = cort.shape[0]
    mat = np.empty((T, 100))
    for p in range(1, 101):
        rows = rowlabel == p
        mat[:, p - 1] = cort[:, rows].sum(axis=1) / rows.sum()
    return np.ascontiguousarray(mat[n_lead:])


def main():
    res = json.load(open(RESULTS))
    proto = json.load(open(drv.PROTOCOL_PATH))
    verdicts = {'matrix_digest': {}, 'matrix_independent_maxdiff': {}, 'cells': {}, 'receipts_bytes': None}

    tr = drv.Transport()
    scans = {}
    for o in proto['source']['objects']:
        parts = o['key'].split('/')
        key = (parts[2], parts[3])
        scans.setdefault(key, {})['dtseries' if 'dtseries' in o['key'] else 'confounds'] = o

    import nibabel as nib
    aimg = nib.load(drv.ATLAS_CACHE)
    labels = np.asarray(aimg.get_fdata()[0], dtype=np.int32)
    counts = np.bincount(labels, minlength=101).astype(np.float64)

    scan_data = {}
    for (sub, ses) in sorted(scans):
        meta_key = f'{sub}_{ses}'
        meta = res['scan_meta'].get(meta_key, {})
        if not meta.get('scorable'):
            verdicts['matrix_digest'][meta_key] = 'skipped_unscorable'
            continue
        entry = scans[(sub, ses)]
        paths = {}
        mat_a = None
        try:
            for kind in ('confounds', 'dtseries'):
                o = entry[kind]
                url = f"{drv.HOST}/{o['key']}"
                head = tr.head(url)
                assert head['bytes'] == o['bytes'] and head['etag'] == o['etag_md5'], f'HEAD mismatch {o["key"]}'
                dest = os.path.join(drv.WORKDIR, 'audit.dtseries.nii' if kind == 'dtseries' else 'audit.confounds.tsv')
                rec = tr.get(url, dest)
                assert rec['bytes'] == o['bytes'] and rec['md5'] == o['etag_md5'], f'GET mismatch {o["key"]}'
                paths[kind] = dest
            conf_bytes = open(paths['confounds'], 'rb').read()
            os.remove(paths['confounds'])
            paths.pop('confounds')
            nss, fd, n_conf = drv.parse_confounds(conf_bytes)
            n_lead = 0
            for i in range(818):
                if nss[i]:
                    if i != n_lead:
                        raise RuntimeError(f'{meta_key}: non-leading NSS in audit')
                    n_lead += 1
            if n_lead != meta['n_nss']:
                raise RuntimeError(f'{meta_key}: NSS count mismatch audit {n_lead} vs archived {meta["n_nss"]}')
            mat_a = extract_same_order(paths['dtseries'], labels, counts, n_lead)
            mat_b = independent_extract(paths['dtseries'], labels, counts, n_lead)
        finally:
            for p in paths.values():
                if os.path.exists(p):
                    os.remove(p)
        digest = hashlib.sha256(mat_a.tobytes()).hexdigest()
        verdicts['matrix_digest'][meta_key] = 'bitwise_equal' if digest == meta['matrix_sha256'] else 'DIFFERENT'
        verdicts['matrix_independent_maxdiff'][meta_key] = float(np.abs(mat_a - mat_b).max())
        st = drv.scan_prepare(mat_a)
        st['raw'] = mat_a
        st['fd'] = fd[n_lead:]
        scan_data[(sub, ses)] = st
        print(f"audit scan {sub} {ses}: digest {verdicts['matrix_digest'][meta_key]} "
              f"maxdiff {verdicts['matrix_independent_maxdiff'][meta_key]:.3e}", flush=True)

    ch = json.load(open(drv.HISTORY_PATH))
    audit_cells = []
    for tgt in ch['targets']:
        sub, ses = tgt['subject'], tgt['target']
        key = (sub, ses)
        if key not in scan_data:
            continue
        hist_by_k = {}
        for K in (0, 1, 2, 4):
            want = tgt['history'][str(K)]
            lst = []
            missing = False
            for hses in want:
                hk = (sub, hses)
                if hk in scan_data:
                    lst.append(scan_data[hk])
                else:
                    missing = True
            hist_by_k[K] = None if missing else lst
        for cell in drv.score_target(scan_data[key], hist_by_k):
            cell['subject'] = sub
            cell['target'] = ses
            audit_cells.append(cell)
        print(f"audit target {sub} {ses}: rescored", flush=True)

    def key(c):
        return (c['subject'], c['target'], c['K'], c['T'], c['model'])

    # canonicalize both sides through a JSON round-trip: the archived results have
    # string horizon keys in risk/risk_fd dicts while in-memory rescored cells use
    # int keys; the round-trip makes the comparison about values, not key types.
    def canon(c):
        return json.loads(json.dumps(c, sort_keys=True))
    orig = {key(c): canon(c) for c in res['cells']}
    aud = {key(c): canon(c) for c in audit_cells}
    missing_keys = sorted(set(orig) - set(aud))
    extra_keys = sorted(set(aud) - set(orig))
    mismatch = []
    compared = 0
    for k in sorted(set(orig) & set(aud)):
        compared += 1
        a, b = orig[k], aud[k]
        for field in ('estimable', 'risk', 'risk_fd', 'rho', 'noise2', 'n_pairs_today', 'n_pairs_history', 'wK'):
            if a.get(field) != b.get(field):
                mismatch.append({'cell': list(k), 'field': field})
    digest_ok = all(v == 'bitwise_equal' for v in verdicts['matrix_digest'].values())
    correctness_ok = all(v <= TOL for v in verdicts['matrix_independent_maxdiff'].values())
    verdicts['cells'] = {
        'compared': compared, 'missing_in_audit': len(missing_keys), 'extra_in_audit': len(extra_keys),
        'mismatches': len(mismatch), 'mismatch_detail': mismatch[:50],
    }
    verdicts['receipts_bytes'] = tr.bytes_in
    verdicts['digest_layer_pass'] = bool(digest_ok)
    verdicts['independent_extraction_pass'] = bool(correctness_ok)
    verdicts['verdict'] = ('PASS' if digest_ok and correctness_ok and not mismatch
                           and not missing_keys and not extra_keys else 'REVIEW')
    verdicts['schema'] = 'magi_hg.h0_l_r2c.fixed_representation_screening.audit.v1'
    verdicts['audited_results'] = RESULTS
    verdicts['auditor_sha256'] = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()
    with open(AUDIT_OUT, 'w') as f:
        json.dump(verdicts, f, indent=1, allow_nan=False)
    print(f"AUDIT {verdicts['verdict']}: digests {'ok' if digest_ok else 'FAIL'}, "
          f"independent extraction {'ok' if correctness_ok else 'FAIL'}, "
          f"{compared} cells, {len(mismatch)} mismatches, transport {tr.bytes_in} bytes", flush=True)


if __name__ == '__main__':
    main()
