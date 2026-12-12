"""H0-L-R2-C execution driver v1.1: fixed-representation incremental value of same-subject history.

Frozen protocol: results/magi_hg/h0_l_r2c_v1_protocol.json (v1.1 amendment record inside).

AMENDMENT v1.1 (2026-12-12): v1's D9 extraction assumed dense dtseries cortical rows are the
full 32k mesh in file order. Measured fact on the first real object: fmriprep dense dtseries
EXCLUDES medial-wall vertices (left rows 29696 = good vertices of 32492, right rows 29716),
so v1's row indexing was factually inexecutable — the frozen aggregation clause referenced a
file order that does not exist. v1.1 maps atlas parcels onto data rows through the
BrainModelAxis VERTEX INDEX instead. Verified lossless: every excluded vertex carries atlas
label 0 (medial wall) exactly; all 100 parcels survive with unchanged vertex membership;
minimum parcel size 249 vertices. No model, statistic, estimand, threshold or scoring rule
changed. v1 aborted before ANY extraction/scoring in both attempts (zero scoring impact,
transport waste disclosed in results). v1.1 requires fresh user execution approval.
Implementation decisions frozen HERE because the protocol does not letter-specify them
(all deterministic, order-independent, no posterior selection):

D1. Causal detrending: EWMA level recurrence L_t += alpha*(x_t - L_t), alpha = 1 - 2**(-TR/tau),
    tau = 60 s half-life, TR = 2.2 s; cold start L_0 = x_0; residual r_t = x_t - L_t uses the
    level state AFTER absorbing frame t (causally available at time t). Runs continuously over
    the whole scan from renumbered frame 0; never reset at windows ("no bonus warm-up" governs
    model state; these fits carry no state across the cutoff anyway).
D2. Two role-specific scales per scan, both strictly causal:
      sigma_hist[r] = std of residuals over the history segment [24, L) where L = renumbered
        scan length; used ONLY for that scan's contribution to cross-day history statistics.
      sigma_tgt[r] = std of residuals over [270, 297) (the final 27 TR before the cutoff);
        used ONLY for target-day window fitting, forecast conversion and scoring normalization.
      Same subject-day truth: target frames >= 297 NEVER enter any scale, fit or statistic.
    z values are residuals divided by the role-appropriate sigma, floor 1e-6.
D3. Level freeze: lf = L_296 (state after absorbing renumbered frame 296).
    Forecast f(h) = lf + rho^h * (z_296 * sigma_tgt), h = 1..16; z0*sigma = r_296 exactly, so
    sigma cancels inside point forecasts and exists only in rho estimation weights.
    M1P: f(h) = x_raw_296.  M1LM: f(h) = lf for all h.
D4. AR fit pairs: strictly adjacent pairs (t, t+1) fully inside the segment.
    History segment [24, L): pairs x in [24, L-2], n_pairs = L - 25.
    Target window [297-n, 297): pairs n-1. Zero-denominator regions -> clip fallback rho = 0;
    a cell is non-estimable if ANY region has zero denominator in a statistic it needs.
D5. Noise (auxiliary, never enters point forecasts; archived for audit):
    noise2 = mean((zy - rho*zx)^2) over fit pairs; mergers reuse the rho effective weights.
D6. History merger per K: rho_H = (sum Sxy_H)/(sum Sxx_H); wK = min(273, sum Sxx_H);
    M3 rho = clip(rho_H, 0, 0.995); M4 rho = clip((Sxy_T + wK*rho_H)/(Sxx_T + wK), 0, 0.995);
    M2 rho = clip(Sxy_T/Sxx_T, 0, 0.995). M1P/M1LM/M2 identical across K (recorded per grid
    cell as frozen). K=0: M3/M4 non-estimable by construction.
D7. Risk: R(H) = (1/100) * sum_regions mean_{h in 1..H} ((pred - truth)/sigma_tgt)^2,
    truth = raw frames [297, 313) on the renumbered axis. Primary H = 4.
    Non-estimable cells carry risk = null, never NaN.
D8. FD sensitivity: framewise_displacement ('n/a' -> 0.0) > 0.5 mm marks frames for SCORING
    exclusion on the renumbered axis; risk_fd recomputed over kept horizon frames; zero kept
    frames -> null. Fitting never uses FD. Archived as boolean masks only.
D9. Aggregation (v1.1): dtseries cortical rows must have the medial-wall-excluded structure,
    verified per scan from its own BrainModelAxis: LEFT rows exactly [0, 29696) contiguous
    with vertex indices strictly ascending within [0, 32492); RIGHT rows exactly
    [29696, 59412) contiguous likewise. ANY deviation aborts the entire run (structural
    property, not per-object scoring). Parcel membership is built through the vertex index:
    full-mesh label array L32k[vertex] from the pinned atlas (atlas rows are ordered by
    vertex index); rowlabel[row] = L32k[vertex[row]] per hemisphere; rows with rowlabel == 0
    (medial-wall remnants inside the good-vertices set) are excluded via the label-0 bin.
    Parcel signal = arithmetic mean of rows whose rowlabel equals the parcel id (ids 1..100);
    both hemispheres pooled; subcortical rows never enter.
D10. Donor control: cross-person time predating is NOT established under the frozen estimand;
    donor cells are recorded as unscorable_without_predating_evidence, no values computed.
D11. Extraction digest: sha256 of the float64 parcel matrix (C order, time-major) archived
    per scan; independent replay recomputes it bitwise.
D12. NSS renumbering: frames with any non_steady_state_outlier column nonzero are dropped only
    when they form a leading consecutive prefix of length n_nss; the renumbered axis length is
    L = 818 - n_nss and ALL indices (segment end, scale windows, cutoff) are interpreted on it.
    Any non-leading NSS flag makes the object unscorable.

Transport: strict HEAD then GET per object, single attempt each; receipts archived.
Per-scan sequence: download dtseries + confounds -> verify bytes+md5 -> extract -> delete
objects before the next scan starts. No two 4D objects on disk simultaneously.
No frame-wise signals archived; only sufficient statistics, boolean masks, digests, scores.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import time
import urllib.request

import numpy as np

PROTOCOL_PATH = 'results/magi_hg/h0_l_r2c_v1_protocol.json'
HISTORY_PATH = 'results/magi_hg/h0_l_msc_common_history_v1.json'
RESULTS_PATH = 'results/magi_hg/h0_l_r2c_v1_results.json'
HOST = 'https://openneuro-derivatives.s3.us-west-2.amazonaws.com'
TR_S = 2.2
HALF_LIFE_S = 60.0
RHO_CAP = 0.995
SCALE_FLOOR = 1e-6
W_CAP = 273.0
CUTOFF = 297
HORIZONS = (1, 2, 4, 8, 16)
BUDGETS_TR = {'1min': 27, '2min': 54, '5min': 136, '10min': 272}
FD_LIMIT_MM = 0.5
MIN_LEN = 313  # need frames [297, 313) for the longest horizon
WORKDIR = '/tmp/h0lr2c_exec'
ATLAS_CACHE = '/tmp/h0lr2c_atlas.dlabel.nii'


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class Transport:
    def __init__(self):
        self.receipts = []
        self.bytes_in = 0

    def head(self, url):
        req = urllib.request.Request(url, method='HEAD')
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=60) as r:
            rec = {'method': 'HEAD', 'url': url, 'status': r.status,
                   'bytes': int(r.headers['Content-Length']),
                   'etag': r.headers.get('ETag', '').strip('"'),
                   'elapsed_s': round(time.time() -t0, 3)}
        self.receipts.append(rec)
        return rec

    def get(self, url, dest):
        req = urllib.request.Request(url)
        t0 = time.time()
        h = hashlib.md5()
        n = 0
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, 'wb') as f:
            status = r.status
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                n += len(chunk)
        rec = {'method': 'GET', 'url': url, 'status': status, 'bytes': n, 'md5': h.hexdigest(),
               'elapsed_s': round(time.time() - t0, 3)}
        self.receipts.append(rec)
        self.bytes_in += n
        return rec


def load_atlas(tr: Transport, pinned: dict):
    ok_cache = (os.path.exists(ATLAS_CACHE) and os.path.getsize(ATLAS_CACHE) == pinned['bytes']
                and sha256_bytes(open(ATLAS_CACHE, 'rb').read()) == pinned['sha256'])
    if not ok_cache:
        tr.get(pinned['url'], ATLAS_CACHE)
        data = open(ATLAS_CACHE, 'rb').read()
        if len(data) != pinned['bytes'] or sha256_bytes(data) != pinned['sha256']:
            raise RuntimeError('atlas byte/sha256 mismatch: aborting')
    import nibabel as nib
    img = nib.load(ATLAS_CACHE)
    labels = np.asarray(img.get_fdata()[0], dtype=np.int32)
    if labels.shape != (64984,):
        raise RuntimeError(f'atlas shape {labels.shape} unexpected: aborting')
    counts = np.bincount(labels, minlength=101).astype(np.float64)
    if not (counts[0] > 0 and (counts[1:] > 0).all() and len(np.unique(labels)) == 101):
        raise RuntimeError('atlas parcel coverage unexpected: aborting')
    return labels, counts


def verify_structure(bm):
    """D9 (v1.1): dense dtseries cortical rows must be the medial-wall-excluded structure:
    LEFT rows [0, 29696) contiguous, RIGHT rows [29696, 59412) contiguous, vertex indices
    strictly ascending within [0, 32492) in each hemisphere. Returns (left_rows, lv, right_rows, rv)."""
    name = np.asarray(bm.name)
    left_rows = np.flatnonzero(name == 'CIFTI_STRUCTURE_CORTEX_LEFT')
    right_rows = np.flatnonzero(name == 'CIFTI_STRUCTURE_CORTEX_RIGHT')
    vertex = np.asarray(bm.vertex)
    ok = (len(left_rows) == 29696 and len(right_rows) == 29716
          and np.array_equal(left_rows, np.arange(29696))
          and np.array_equal(right_rows, np.arange(29696, 59412)))
    if not ok:
        raise RuntimeError('D9 row-contiguity assumption violated: aborting entire run')
    lv = vertex[left_rows]
    rv = vertex[right_rows]
    ok = (bool((np.diff(lv) > 0).all()) and bool((np.diff(rv) > 0).all())
          and lv.max() < 32492 and rv.max() < 32492 and lv.min() >= 0 and rv.min() >= 0)
    if not ok:
        raise RuntimeError('D9 vertex-ordering assumption violated: aborting entire run')
    return left_rows, lv, right_rows, rv


def parse_confounds(confounds_bytes: bytes):
    text = confounds_bytes.decode('utf-8')
    rdr = csv.DictReader(io.StringIO(text), delimiter='\t')
    rows = list(rdr)
    nss_cols = [c for c in (rdr.fieldnames or []) if c.startswith('non_steady_state_outlier')]
    n = len(rows)
    nss = np.zeros(n, dtype=bool)
    fd = np.zeros(n)
    for i, row in enumerate(rows):
        if nss_cols and any((row.get(c) or '0') not in ('0', '0.0', '') and float(row[c]) != 0.0 for c in nss_cols):
            nss[i] = True
        v = row.get('framewise_displacement', 'n/a')
        fd[i] = 0.0 if v in ('n/a', '', None) else float(v)
    return nss, fd, n


def extract_scan(dtseries_path, confounds_bytes: bytes, labels, counts):
    """Validate object, extract (L, 100) parcel matrix on the renumbered axis."""
    import nibabel as nib
    from nibabel.cifti2 import BrainModelAxis, SeriesAxis
    img = nib.load(dtseries_path)
    ax0 = img.header.get_axis(0)
    ax1 = img.header.get_axis(1)
    if not isinstance(ax0, SeriesAxis) or not isinstance(ax1, BrainModelAxis):
        return {'scorable': False, 'reason': 'axis types wrong'}
    if len(ax1) != 91282:
        return {'scorable': False, 'reason': f'grayordinates {len(ax1)} != 91282'}
    left_rows, lv, right_rows, rv = verify_structure(ax1)
    if img.shape[0] != 818:
        return {'scorable': False, 'reason': f'timepoints {img.shape[0]} != 818'}
    nss, fd, n_conf = parse_confounds(confounds_bytes)
    if n_conf != 818:
        return {'scorable': False, 'reason': f'confounds rows {n_conf} != 818'}
    n_lead = 0
    for i in range(818):
        if nss[i]:
            if i != n_lead:
                return {'scorable': False, 'reason': f'non-leading NSS flag at frame {i}'}
            n_lead += 1
    L = 818 - n_lead
    if L < MIN_LEN:
        return {'scorable': False, 'reason': f'renumbered length {L} < {MIN_LEN}'}
    # (verify_structure already applied above)
    # D9 (v1.1): rowlabel[row] = full-mesh label at the row's vertex index; rows are laid out
    # as [LEFT(0..29695), RIGHT(29696..59411)] then subcortical, so build the row label array
    # for the cortical block only; subcortical rows never enter.
    labels_left = labels[:32492]
    labels_right = labels[32492:64984]
    rowlabel = np.empty(59412, dtype=np.int32)
    rowlabel[:29696] = labels_left[lv]
    rowlabel[29696:59412] = labels_right[rv]
    rowcounts = np.bincount(rowlabel, minlength=101).astype(np.float64)
    if not (rowcounts[1:] > 0).all():
        raise RuntimeError('D9 parcel coverage lost under vertex mapping: aborting entire run')
    data = np.asanyarray(img.dataobj).astype(np.float64)  # (818, 91282)
    cort = data[:, :59412]  # cortical rows only, in file order
    sums = np.zeros((818, 101))
    np.add.at(sums.T, rowlabel, cort.T)
    mat = sums[:, 1:] / rowcounts[1:]  # (818, 100) time x parcel
    mat = np.ascontiguousarray(mat[n_lead:])
    fd = fd[n_lead:]
    digest = sha256_bytes(mat.tobytes())
    del data, cort, sums
    return {'scorable': True, 'matrix': mat, 'fd': fd, 'n_nss': int(n_lead), 'digest': digest, 'L': L}


def detrend(mat):
    """D1: causal EWMA level; residual r_t = x_t - L_t with L after absorbing frame t."""
    alpha = 1.0 - 2.0 ** (-TR_S / HALF_LIFE_S)
    n = mat.shape[0]
    level = np.empty_like(mat)
    state = mat[0].copy()
    level[0] = state
    for t in range(1, n):
        state = state + alpha * (mat[t] - state)
        level[t] = state
    return mat - level, level


def scan_prepare(mat):
    """Role-specific scales and history-role statistics for one scan. Order-independent."""
    L = mat.shape[0]
    resid, level = detrend(mat)
    sigma_hist = np.maximum(resid[24:L].std(axis=0, ddof=0), SCALE_FLOOR)
    sigma_tgt = np.maximum(resid[270:CUTOFF].std(axis=0, ddof=0), SCALE_FLOOR)
    zh = resid / sigma_hist
    zx = zh[24:L - 1]
    zy = zh[25:L]
    sxx = np.einsum('ij,ij->j', zx, zx)
    sxy = np.einsum('ij,ij->j', zx, zy)
    rho_h = np.clip(np.divide(sxy, sxx, out=np.zeros_like(sxy), where=sxx > 0), 0.0, RHO_CAP)
    noise2_h = np.mean(np.square(zy - zx * rho_h), axis=0)
    n_pairs = L - 25
    return {'resid': resid, 'level': level, 'sigma_hist': sigma_hist, 'sigma_tgt': sigma_tgt,
            'sxx_hist': sxx, 'sxy_hist': sxy, 'rho_hist': rho_h, 'noise2_hist': noise2_h,
            'n_hist_pairs': int(n_pairs)}


def fit_pairs(z, lo, hi):
    zx = z[lo:hi - 1]
    zy = z[lo + 1:hi]
    sxx = np.einsum('ij,ij->j', zx, zx)
    sxy = np.einsum('ij,ij->j', zx, zy)
    return sxx, sxy, hi - 1 - lo


def merge_noise(values, ns):
    num = sum(n * v for v, n in zip(values, ns))
    den = sum(ns)
    return num / max(den, 1e-12)


def score_target(tgt, hist_by_k):
    """All grid cells for one target day. tgt is scan_prepare output plus raw/fd."""
    resid = tgt['resid']
    level = tgt['level']
    sigma = tgt['sigma_tgt']
    z = resid / sigma
    lf = level[CUTOFF - 1]
    z0 = z[CUTOFF - 1]
    r0sigma = z0 * sigma  # == resid[CUTOFF-1]; kept explicit for auditability
    x296 = tgt['raw'][CUTOFF - 1]
    truth = tgt['raw'][CUTOFF:CUTOFF + 16]
    fdkeep = tgt['fd'][CUTOFF:CUTOFF + 16] <= FD_LIMIT_MM
    hs = np.arange(1, 17)

    def risk(pred, keep=None):
        if pred is None:
            return {H: None for H in HORIZONS}
        err = (pred - truth) / sigma
        res = {}
        for H in HORIZONS:
            idx = np.arange(H)
            if keep is not None:
                idx = idx[keep[idx]]
            if len(idx) == 0:
                res[H] = None
            else:
                res[H] = float(np.sum(np.mean(np.square(err[idx]), axis=0)) / 100.0)
        return res

    def predict_raw(rho):
        pw = rho[None, :] ** hs[:, None]
        return lf[None, :] + pw * r0sigma[None, :]

    cells = []
    for tname, n_tr in BUDGETS_TR.items():
        lo = CUTOFF - n_tr
        sxx_t, sxy_t, n_t = fit_pairs(z, lo, CUTOFF)
        rho_m2 = np.clip(np.divide(sxy_t, sxx_t, out=np.zeros_like(sxy_t), where=sxx_t > 0), 0.0, RHO_CAP)
        zy_t = z[lo + 1:CUTOFF]
        zx_t = z[lo:CUTOFF - 1]
        n2_t = np.mean(np.square(zy_t - zx_t * rho_m2), axis=0)
        t_estimable = bool((sxx_t > 0).all())

        pred_m1p = np.repeat(x296[None, :], 16, axis=0)
        pred_m1lm = np.repeat(lf[None, :], 16, axis=0)
        pred_m2 = predict_raw(rho_m2) if t_estimable else None

        for K in (0, 1, 2, 4):
            hist = hist_by_k[K]
            hist_missing = hist is None
            hist = hist or []
            sxx_h = sum((s['sxx_hist'] for s in hist), np.zeros(100)) if hist else np.zeros(100)
            sxy_h = sum((s['sxy_hist'] for s in hist), np.zeros(100)) if hist else np.zeros(100)
            n_h = int(sum(s['n_hist_pairs'] for s in hist))
            wk = min(W_CAP, float(np.sum(sxx_h)))
            rho_h = np.clip(np.divide(sxy_h, sxx_h, out=np.zeros_like(sxy_h), where=sxx_h > 0), 0.0, RHO_CAP)
            h_estimable = bool(hist) and bool((sxx_h > 0).all())

            for mname in ('M1P', 'M1LM', 'M2', 'M3', 'M4'):
                rho_used = None
                noise2 = None
                if mname == 'M1P':
                    pred = pred_m1p
                    estimable = True
                elif mname == 'M1LM':
                    pred = pred_m1lm
                    estimable = True
                elif mname == 'M2':
                    pred = pred_m2
                    estimable = t_estimable
                    rho_used = rho_m2
                    noise2 = n2_t
                elif mname == 'M3':
                    estimable = (K > 0) and h_estimable and not hist_missing
                    rho_used = rho_h if estimable else None
                    pred = predict_raw(rho_h) if estimable else None
                    noise2 = merge_noise([s['noise2_hist'] for s in hist], [s['n_hist_pairs'] for s in hist]) if estimable else None
                else:  # M4
                    estimable = (K > 0) and h_estimable and t_estimable and not hist_missing
                    if estimable:
                        rho_used = np.clip((sxy_t + wk * rho_h) / (sxx_t + wk), 0.0, RHO_CAP)
                        n2m = merge_noise([s['noise2_hist'] for s in hist] + [n2_t],
                                          [s['n_hist_pairs'] for s in hist] + [n_t])
                        noise2 = n2m
                        pred = predict_raw(rho_used)
                    else:
                        pred = None
                cells.append({
                    'K': K, 'T': tname, 'T_tr': n_tr, 'model': mname,
                    'estimable': bool(estimable),
                    'risk': risk(pred) if estimable else {H: None for H in HORIZONS},
                    'risk_fd': risk(pred, keep=fdkeep) if estimable else {H: None for H in HORIZONS},
                    'rho': rho_used.tolist() if rho_used is not None else None,
                    'noise2': noise2.tolist() if noise2 is not None else None,
                    'n_pairs_today': int(n_t), 'n_pairs_history': n_h, 'wK': wk,
                    'donor_control': 'unscorable_without_predating_evidence',
                })
    return cells


def main():
    proto = json.load(open(PROTOCOL_PATH))
    assert proto['schema'] == 'magi_hg.h0_l_r2c.fixed_representation_screening.protocol.v1'
    os.makedirs(WORKDIR, exist_ok=True)
    tr = Transport()

    labels, counts = load_atlas(tr, proto['source']['atlas'])
    print('atlas loaded: 100 parcels, 64984 vertices', flush=True)

    scans = {}
    for o in proto['source']['objects']:
        parts = o['key'].split('/')
        key = (parts[2], parts[3])
        scans.setdefault(key, {})['dtseries' if 'dtseries' in o['key'] else 'confounds'] = o

    scan_data = {}
    scan_meta = {}
    for (sub, ses) in sorted(scans):
        entry = scans[(sub, ses)]
        paths = {}
        try:
            for kind in ('confounds', 'dtseries'):
                o = entry[kind]
                url = f"{HOST}/{o['key']}"
                head = tr.head(url)
                if head['bytes'] != o['bytes'] or head['etag'] != o['etag_md5']:
                    raise RuntimeError(f"HEAD mismatch {o['key']}: aborting, no partial scoring")
                dest = os.path.join(WORKDIR, 'object.dtseries.nii' if kind == 'dtseries' else 'object.confounds.tsv')
                rec = tr.get(url, dest)
                if rec['bytes'] != o['bytes'] or rec['md5'] != o['etag_md5']:
                    raise RuntimeError(f"GET checksum mismatch {o['key']}: aborting, no partial scoring")
                paths[kind] = dest
            conf_bytes = open(paths['confounds'], 'rb').read()
            os.remove(paths['confounds'])
            paths.pop('confounds')
            ex = extract_scan(paths['dtseries'], conf_bytes, labels, counts)
        finally:
            for p in paths.values():
                if os.path.exists(p):
                    os.remove(p)
        if ex['scorable']:
            st = scan_prepare(ex['matrix'])
            st['raw'] = ex['matrix']
            st['fd'] = ex['fd']
            scan_data[(sub, ses)] = st
            scan_meta[f'{sub}_{ses}'] = {'scorable': True, 'n_nss': ex['n_nss'], 'L': ex['L'],
                                         'matrix_sha256': ex['digest'],
                                         # FD archived as thresholded booleans only, never raw values
                                         'fd_exceeds_0p5mm': (ex['fd'] > FD_LIMIT_MM).tolist()}
        else:
            scan_meta[f'{sub}_{ses}'] = {'scorable': False, 'reason': ex['reason']}
        print(f"scan {sub} {ses}: {'scorable L=' + str(ex['L']) if ex['scorable'] else 'UNSCORABLE ' + ex['reason']}", flush=True)

    ch = json.load(open(HISTORY_PATH))
    cells = []
    day_notes = []
    for tgt in ch['targets']:
        sub, ses = tgt['subject'], tgt['target']
        key = (sub, ses)
        if key not in scan_data:
            day_notes.append({'subject': sub, 'session': ses, 'role': 'target', 'note': 'unscorable or missing'})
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
                    day_notes.append({'subject': sub, 'session': hses, 'role': f'history for {ses} K={K}',
                                      'note': 'unscorable or missing'})
            hist_by_k[K] = None if missing else lst
        tdata = scan_data[key]
        for cell in score_target(tdata, hist_by_k):
            cell['subject'] = sub
            cell['target'] = ses
            cells.append(cell)
        print(f"target {sub} {ses}: scored ({len(cells)} cells total)", flush=True)

    # order-independent sufficient statistics per scan (no frame-wise signals)
    sufficient = {}
    for (sub, ses), st in sorted(scan_data.items()):
        sufficient[f'{sub}_{ses}'] = {
            'sxx_hist': st['sxx_hist'].tolist(), 'sxy_hist': st['sxy_hist'].tolist(),
            'noise2_hist': st['noise2_hist'].tolist(), 'n_hist_pairs': st['n_hist_pairs'],
            'sigma_hist': st['sigma_hist'].tolist(), 'sigma_tgt': st['sigma_tgt'].tolist(),
            'last_level_freeze': st['level'][CUTOFF - 1].tolist(),
            'last_residual_freeze': st['resid'][CUTOFF - 1].tolist(),
            'last_raw_freeze': st['raw'][CUTOFF - 1].tolist(),
        }

    result = {
        'schema': 'magi_hg.h0_l_r2c.fixed_representation_screening.results.v1',
        'protocol': {'path': PROTOCOL_PATH,
                     'sha256': hashlib.sha256(open(PROTOCOL_PATH, 'rb').read()).hexdigest()},
        'driver': {'path': 'experiments/magi_hg_round/h0_l_r2c.py',
                   'sha256': hashlib.sha256(open(__file__, 'rb').read()).hexdigest()},
        'retrospective': True, 'diagnostic_only': True, 'scored': False, 'promotion': 'none',
        'original_axis': 'HOLD',
        'scan_meta': scan_meta,
        'day_notes': day_notes,
        'sufficient_statistics': sufficient,
        'cells': cells,
        'receipts': tr.receipts,
        'transport_bytes': tr.bytes_in,
        'status': 'complete',
    }
    with open(RESULTS_PATH, 'w') as f:
        json.dump(result, f, allow_nan=False)
    print(f"WROTE {RESULTS_PATH}: {len(cells)} cells, transport {tr.bytes_in} bytes", flush=True)


if __name__ == '__main__':
    main()
