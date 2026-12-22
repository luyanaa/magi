"""H1-Cov-R + H1-Cov-Cal: single-pass 7-subject MSC retrospective replication & calibration."""
from __future__ import annotations

import argparse
from hashlib import md5, sha256
from http.client import HTTPSConnection
import json
from pathlib import Path
import platform
from statistics import fmean, median
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import nibabel as nib
import numpy as np
import scipy

from . import h0_l_r2c as extraction
from . import h1_cov_s as cov_s
from . import h1_multivariate as h1

ROOT = Path(__file__).resolve().parents[2]
DATA = h1.ROOT
PROTOCOL = DATA / 'h1_cov_r_v1_protocol.json'
LOCK = DATA / 'h1_cov_r_v1_execution_lock.json'
OUTPUT = DATA / 'h1_cov_r_v1_results.json'

CONTRASTS = (
    ('own', 'swap'),
    ('own', 'local'),
    ('own', 'shrink'),
    ('corr_own', 'corr_swap'),
    ('scale_own', 'scale_swap'),
    ('own_cal_var', 'swap_cal_var'),
    ('own_cal_q90', 'swap_cal_q90'),
    ('own_cal_q90', 'local_cal_q90'),
    ('corr_own_cal_q90', 'corr_swap_cal_q90'),
)


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def extract_scan_general(dtseries_path: Path, confounds_bytes: bytes, labels: np.ndarray, min_len: int = 773) -> dict:
    """Flexible-length CIFTI Schaefer-100 extractor supporting T=817 or 818 with leading NSS."""
    from nibabel.cifti2 import BrainModelAxis, SeriesAxis

    img = nib.load(dtseries_path)
    ax0 = img.header.get_axis(0)
    ax1 = img.header.get_axis(1)
    if not isinstance(ax0, SeriesAxis) or not isinstance(ax1, BrainModelAxis):
        return {'scorable': False, 'reason': 'axis types wrong'}
    if len(ax1) != 91282:
        return {'scorable': False, 'reason': f'grayordinates {len(ax1)} != 91282'}
    _, lv, _, rv = extraction.verify_structure(ax1)
    n_frames = int(img.shape[0])
    nss, fd, n_conf = extraction.parse_confounds(confounds_bytes)
    if n_conf != n_frames:
        return {'scorable': False, 'reason': f'confounds rows {n_conf} != dtseries frames {n_frames}'}
    n_lead = 0
    for i in range(n_frames):
        if nss[i]:
            if i != n_lead:
                return {'scorable': False, 'reason': f'non-leading NSS flag at frame {i}'}
            n_lead += 1
    renum_len = n_frames - n_lead
    if renum_len < min_len:
        return {'scorable': False, 'reason': f'renumbered length {renum_len} < {min_len}'}

    rowlabel = np.empty(59412, dtype=np.int32)
    rowlabel[:29696] = labels[:32492][lv]
    rowlabel[29696:59412] = labels[32492:64984][rv]
    rowcounts = np.bincount(rowlabel, minlength=101).astype(np.float64)
    if not (rowcounts[1:] > 0).all():
        raise RuntimeError('D9 parcel coverage lost under vertex mapping')
    data = np.asanyarray(img.dataobj).astype(np.float64)
    cort = data[:, :59412]
    sums = np.zeros((n_frames, 101))
    np.add.at(sums.T, rowlabel, cort.T)
    mat = sums[:, 1:] / rowcounts[1:]
    mat = np.ascontiguousarray(mat[n_lead:])
    fd_renum = fd[n_lead:]
    win_mask = np.zeros(renum_len, dtype=bool)
    for t in h1.ORIGINS:
        win_mask[t - h1.WINDOW:t + h1.H] = True
    digest = sha256(mat.tobytes()).hexdigest()
    del data, cort, sums
    return {
        'scorable': True,
        'matrix': mat,
        'digest': digest,
        'L': int(renum_len),
        'n_nss': int(n_lead),
        'n_raw_frames': n_frames,
        'fd_mean_mm': float(np.mean(fd_renum)),
        'fd_frac_gt_0p5': float(np.mean(fd_renum > 0.5)),
        'fd_win_frac_gt_0p5': float(np.mean(fd_renum[win_mask] > 0.5)),
    }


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
            h = sha256()
            size = 0
            with dest.open('xb') as out:
                while chunk := response.read(1 << 20):
                    size += len(chunk)
                    h.update(chunk)
                    out.write(chunk)
    finally:
        conn.close()
    got = h.hexdigest()
    _require(size == int(atlas_meta['bytes']) and got == atlas_meta['sha256'], 'atlas digest mismatch')
    return {'url': atlas_meta['url'], 'bytes': size, 'sha256': got, 'status': 200}


def _fetch_object(bucket_host: str, obj: dict, path: Path, receipts: list[dict]) -> None:
    url = urlsplit(bucket_host + '/' + obj['key'])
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
                    f'object identity mismatch: {obj["key"]}',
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
                        f'truncated/corrupted object: {obj["key"]}',
                    )
        finally:
            conn.close()


def _extract_baseline_blocks(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract only the 8 x 27 context and 8 x 4 truth windows for baseline calibration."""
    ctxs, trus = [], []
    for t in h1.ORIGINS:
        ctxs.append(mat[t - h1.WINDOW:t].copy())
        trus.append(mat[t:t + h1.H].copy())
    return np.stack(ctxs), np.stack(trus)


def _pairs_from_ctx_blocks(ctx_blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build (K*8*26, 100) z-scored adjacent pairs without boundary crossing."""
    z_blocks = np.empty_like(ctx_blocks)
    for b_idx in range(len(ctx_blocks)):
        for w_idx in range(len(h1.ORIGINS)):
            blk = ctx_blocks[b_idx, w_idx]
            sd = blk.std(0)
            _require(np.all(sd > 0), 'constant baseline parcel')
            z_blocks[b_idx, w_idx] = (blk - blk.mean(0)) / sd
    flat = z_blocks.reshape(-1, h1.WINDOW, z_blocks.shape[-1])
    return flat[:, :-1].reshape(-1, z_blocks.shape[-1]), flat[:, 1:].reshape(-1, z_blocks.shape[-1])


def calibrate_from_baseline(ctx_blocks: np.ndarray, tru_blocks: np.ndarray, clip_range: tuple[float, float] = (0.5, 4.0)) -> dict[str, dict[str, float]]:
    """Causal leave-one-baseline-day-out calibration inside ses-func01..04 (zero target leakage)."""
    ratios: dict[str, list[np.ndarray]] = {k: [] for k in ('local', 'own', 'corr_own')}
    abs_zs: dict[str, list[np.ndarray]] = {k: [] for k in ('local', 'own', 'corr_own')}
    for held in range(len(ctx_blocks)):
        keep = [i for i in range(len(ctx_blocks)) if i != held]
        hx, hy = _pairs_from_ctx_blocks(ctx_blocks[keep])
        for w_idx in range(len(h1.ORIGINS)):
            blk = ctx_blocks[held, w_idx]
            mu, sd = blk.mean(0), blk.std(0)
            z = (blk - mu) / sd
            truth = (tru_blocks[held, w_idx] - mu) / sd
            mean, d, base = h1.covariance_forecasts(z, (hx, hy))
            c1, c2 = base['C1'], base['C2']
            q_arms = {
                'local': c1,
                'own': base['C3'],
                'corr_own': (c1 + cov_s._project(c2, c1)) / 2.0,
            }
            err = truth - mean
            decay = np.outer(d, d)
            for arm, q in q_arms.items():
                cov_h = np.empty((h1.H, *q.shape))
                cov_h[0] = q
                for s_idx in range(1, h1.H):
                    cov_h[s_idx] = q + decay * cov_h[s_idx - 1]
                var = cov_h.diagonal(axis1=1, axis2=2)
                ratios[arm].append((err * err) / var)
                abs_zs[arm].append(np.abs(err) / np.sqrt(var))
    out: dict[str, dict[str, float]] = {'alpha_var': {}, 'alpha_q90': {}}
    lo, hi = clip_range
    z90 = 1.6448536269514722
    for arm in ('local', 'own', 'corr_own'):
        r_all = np.concatenate([v.ravel() for v in ratios[arm]])
        z_all = np.concatenate([v.ravel() for v in abs_zs[arm]])
        out['alpha_var'][arm] = float(np.clip(np.mean(r_all), lo, hi))
        out['alpha_q90'][arm] = float(np.clip((np.quantile(z_all, 0.90) / z90) ** 2, lo, hi))
    return out


def _dense_nll_arm(day: np.ndarray, q_fn) -> list[float]:
    """Independent 400-D dense path NLL per origin given q_fn(origin_idx, z, d, c1) -> Q."""
    out = []
    for o_idx, t in enumerate(h1.ORIGINS):
        local = day[t - h1.WINDOW:t]
        mu, sd = local.mean(0), local.std(0)
        z = (local - mu) / sd
        d = h1._diagonal(z)
        _, c1 = h1._regularize(z[1:] - z[:-1] * d)
        q = q_fn(o_idx, z, d, c1)
        powers = d ** np.arange(h1.H + 1)[:, None]
        error = ((day[t:t + h1.H] - mu) / sd - z[-1] * powers[1:]).ravel()
        prop = np.zeros((400, 400))
        for i in range(4):
            for j in range(i + 1):
                prop[100 * i:100 * (i + 1), 100 * j:100 * (j + 1)] = np.diag(powers[i - j])
        cov = prop @ np.kron(np.eye(4), q) @ prop.T
        chol = np.linalg.cholesky(0.5 * (cov + cov.T))
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        out.append(float((np.log(2.0 * np.pi) + (logdet + error @ np.linalg.solve(cov, error)) / 400.0) / 2.0))
    return out


def score_target_day(
    day: np.ndarray,
    subject: str,
    target_session: str,
    day_index: int,
    own_pairs: tuple[np.ndarray, np.ndarray],
    donor_pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    cal: dict[str, dict[str, float]],
    seed: int,
    draw_pairs: int,
) -> dict:
    """Score H1-Cov-R and H1-Cov-Cal arms for one target day."""
    donors = sorted(donor_pairs)
    first_donor = donors[0]
    win_scores: list[dict[str, dict[str, float]]] = []
    gaps: dict[str, np.ndarray] = {}
    q_cache_for_dense: dict[str, list[np.ndarray]] = {
        k: [] for k in ('local', 'own', f'swap__{first_donor}', 'own_cal_var', 'own_cal_q90')
    }

    for t in h1.ORIGINS:
        z, center, sd = h1._context(day, t)
        truth = (day[t:t + h1.H] - center) / sd
        _require(truth.shape == (h1.H, h1.PLAN['parcels']) and np.isfinite(truth).all(), 'invalid held-out truth')
        mean, d, base = h1.covariance_forecasts(z, own_pairs)
        c0, c1, c2_own, c3_own = base['C0'], base['C1'], base['C2'], base['C3']
        normals = np.random.default_rng([seed, day_index, t]).standard_normal((2, draw_pairs, h1.H, len(d)))

        arms: dict[str, np.ndarray] = {
            'local': c1,
            'shrink': (c1 + c0) / 2.0,
            'own': c3_own,
            'corr_own': (c1 + cov_s._project(c2_own, c1)) / 2.0,
            'scale_own': (c1 + cov_s._project(c1, c2_own)) / 2.0,
            'local_cal_var': cal['alpha_var']['local'] * c1,
            'own_cal_var': cal['alpha_var']['own'] * c3_own,
            'corr_own_cal_var': cal['alpha_var']['corr_own'] * ((c1 + cov_s._project(c2_own, c1)) / 2.0),
            'local_cal_q90': cal['alpha_q90']['local'] * c1,
            'own_cal_q90': cal['alpha_q90']['own'] * c3_own,
            'corr_own_cal_q90': cal['alpha_q90']['corr_own'] * ((c1 + cov_s._project(c2_own, c1)) / 2.0),
        }
        for don in donors:
            dx, dy = donor_pairs[don]
            c2_d = h1._regularize(dy - dx * d)[1]
            q_sw = (c1 + c2_d) / 2.0
            q_cs = (c1 + cov_s._project(c2_d, c1)) / 2.0
            q_ss = (c1 + cov_s._project(c1, c2_d)) / 2.0
            arms[f'swap__{don}'] = q_sw
            arms[f'corr_swap__{don}'] = q_cs
            arms[f'scale_swap__{don}'] = q_ss
            arms[f'swap_cal_var__{don}'] = cal['alpha_var']['own'] * q_sw
            arms[f'corr_swap_cal_var__{don}'] = cal['alpha_var']['corr_own'] * q_cs
            arms[f'swap_cal_q90__{don}'] = cal['alpha_q90']['own'] * q_sw
            arms[f'corr_swap_cal_q90__{don}'] = cal['alpha_q90']['corr_own'] * q_cs

        for key in q_cache_for_dense:
            q_cache_for_dense[key].append(arms[key])

        w_res: dict[str, dict[str, float]] = {}
        for name, q in arms.items():
            sc, gap = h1.path_scores(truth, mean, d, q, normals)
            w_res[name] = sc
            gaps[name] = gap if name not in gaps else gaps[name] + gap
        win_scores.append(w_res)

    daily: dict[str, dict[str, float]] = {}
    metrics = list(win_scores[0]['local'].keys())
    for name in win_scores[0]:
        daily[name] = {m: fmean(w[name][m] for w in win_scores) for m in metrics}
        daily[name]['covariance_rmse'] = float(np.sqrt(np.mean((gaps[name] / len(win_scores)) ** 2)))

    # Add equal-donor means across all eligible donors for each swap family.
    for prefix in ('swap', 'corr_swap', 'scale_swap', 'swap_cal_var', 'corr_swap_cal_var', 'swap_cal_q90', 'corr_swap_cal_q90'):
        daily[prefix] = {
            m: fmean(daily[f'{prefix}__{don}'][m] for don in donors)
            for m in (*metrics, 'covariance_rmse')
        }

    # Dense 400-D NLL cross-check
    max_dense_err = 0.0
    for key in q_cache_for_dense:
        dense_vals = _dense_nll_arm(day, lambda o_idx, z, d, c1, k=key: q_cache_for_dense[k][o_idx])
        err = abs(fmean(dense_vals) - daily[key]['joint_nll'])
        _require(err <= 1e-9, f'dense 400-D NLL discrepancy on {subject} {target_session} {key}: {err}')
        max_dense_err = max(max_dense_err, err)

    return {
        'subject': subject,
        'target': target_session,
        'donors': donors,
        'scores': daily,
        'max_dense_error': max_dense_err,
    }


def summarize_results(days: list[dict], eligible_subjects: list[str], target_sessions: list[str]) -> dict:
    """Summarize retrospective contrasts with leave-one-subject-out dropping BOTH recipient & donor."""
    by_key = {(d['subject'], d['target']): d for d in days}

    def _contrast(a: str, b: str, subjects_pool: list[str], metric: str = 'joint_nll') -> dict:
        def _val(rec: dict, arm_name: str, donors_allowed: list[str]) -> float:
            if arm_name in ('swap', 'corr_swap', 'scale_swap', 'swap_cal_var', 'corr_swap_cal_var', 'swap_cal_q90', 'corr_swap_cal_q90'):
                keep_d = [d for d in donors_allowed if d != rec['subject']]
                return fmean(rec['scores'][f'{arm_name}__{d}'][metric] for d in keep_d)
            return rec['scores'][arm_name][metric]

        def _person_medians(sub_pool: list[str]) -> dict[str, float]:
            out = {}
            for s in sub_pool:
                s_diffs = [
                    _val(by_key[s, t], a, sub_pool) - _val(by_key[s, t], b, sub_pool)
                    for t in target_sessions
                    if (s, t) in by_key
                ]
                if s_diffs:
                    out[s] = float(median(s_diffs))
            return out

        medians = _person_medians(subjects_pool)
        all_diffs = [
            _val(by_key[s, t], a, subjects_pool) - _val(by_key[s, t], b, subjects_pool)
            for s in subjects_pool for t in target_sessions if (s, t) in by_key
        ]
        loso = {}
        for drop in subjects_pool:
            sub_m = _person_medians([s for s in subjects_pool if s != drop])
            loso[drop] = float(fmean(sub_m.values()))
        eq_sub = float(fmean(medians.values()))
        return {
            'medians': medians,
            'equal_subject': eq_sub,
            'balanced_day_mean': float(fmean(all_diffs)),
            'subject_wins': sum(v < 0 for v in medians.values()),
            'day_wins': sum(v < 0 for v in all_diffs),
            'n_subjects': len(medians),
            'n_days': len(all_diffs),
            'leave_one_subject_out': loso,
            'loso_range': [float(min(loso.values())), float(max(loso.values()))],
            'support': max(medians.values()) < 0 and max(loso.values()) < 0 and fmean(all_diffs) < 0,
        }

    contrasts = {f'{a}_minus_{b}': _contrast(a, b, eligible_subjects) for a, b in CONTRASTS}

    # Aggregate 6 metrics across all comparable arms
    arm_names = (
        'local', 'shrink', 'own', 'swap', 'corr_own', 'corr_swap', 'scale_own', 'scale_swap',
        'local_cal_var', 'own_cal_var', 'swap_cal_var', 'corr_own_cal_var', 'corr_swap_cal_var',
        'local_cal_q90', 'own_cal_q90', 'swap_cal_q90', 'corr_own_cal_q90', 'corr_swap_cal_q90',
    )
    metrics = ('joint_nll', 'energy', 'variogram_space', 'variogram_time', 'coverage_90', 'covariance_rmse')
    arm_means = {
        arm: {m: float(fmean(d['scores'][arm][m] for d in days)) for m in metrics}
        for arm in arm_names
    }
    return {
        'eligible_subjects': eligible_subjects,
        'n_days': len(days),
        'contrasts': contrasts,
        'arm_means': arm_means,
        'replication_own_minus_swap_nll_negative': contrasts['own_minus_swap']['support'],
        'prospective_specificity': None,
    }


def _evaluate(protocol: dict, load_scan) -> dict:
    subjects = list(protocol['subjects'])
    baselines = list(protocol['baseline_sessions'])
    targets = list(protocol['target_sessions'])
    clip_lo, clip_hi = (float(v) for v in protocol['calibration']['clip_range'])

    scan_meta: dict[str, dict] = {}
    eligible_subjects: list[str] = []
    unavailable_subjects: dict[str, str] = {}
    pairs_by_sub: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cal_by_sub: dict[str, dict] = {}

    # Phase 1: baseline 01..04
    for s in subjects:
        ctxs, trus = [], []
        ok = True
        for ses in baselines:
            ex, meta = load_scan((s, ses))
            scan_meta[f'{s}_{ses}'] = meta
            if not ex['scorable']:
                unavailable_subjects[s] = f'{ses}: {ex["reason"]}'
                ok = False
                break
            c_blk, t_blk = _extract_baseline_blocks(ex['matrix'])
            ctxs.append(c_blk)
            trus.append(t_blk)
        if not ok:
            continue
        ctx_arr, tru_arr = np.stack(ctxs), np.stack(trus)
        pairs_by_sub[s] = _pairs_from_ctx_blocks(ctx_arr)
        cal_by_sub[s] = calibrate_from_baseline(ctx_arr, tru_arr, (clip_lo, clip_hi))
        eligible_subjects.append(s)

    # Phase 2: target 05..10
    days: list[dict] = []
    unavailable_days: dict[str, str] = {}
    day_idx = 0
    for s in eligible_subjects:
        donors = {d: pairs_by_sub[d] for d in eligible_subjects if d != s}
        for ses in targets:
            ex, meta = load_scan((s, ses))
            scan_meta[f'{s}_{ses}'] = meta
            if not ex['scorable']:
                unavailable_days[f'{s}_{ses}'] = ex['reason']
                continue
            scored = score_target_day(
                ex['matrix'], s, ses, day_idx,
                pairs_by_sub[s], donors, cal_by_sub[s],
                int(protocol['seed']), int(protocol['draw_pairs']),
            )
            days.append(scored)
            day_idx += 1

    max_dense = max((d['max_dense_error'] for d in days), default=0.0)
    return {
        'scan_meta': scan_meta,
        'eligible_subjects': eligible_subjects,
        'unavailable_subjects': unavailable_subjects,
        'unavailable_days': unavailable_days,
        'calibration': cal_by_sub,
        'days': days,
        'max_dense_error': max_dense,
        'summary': summarize_results(days, eligible_subjects, targets),
    }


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
    proto = json.loads(PROTOCOL.read_bytes())
    objects = proto['source']['objects']
    _require(len(objects) == 140 and sum(o['bytes'] for o in objects) == int(lock['total_bytes']), 'object manifest mismatch')
    scans = {}
    for o in objects:
        parts = o['key'].split('/')
        key = (parts[2], parts[3])
        kind = 'dtseries' if o['key'].endswith('.dtseries.nii') else 'confounds'
        scans.setdefault(key, {})[kind] = o
    _require(len(scans) == 70 and all(len(v) == 2 for v in scans.values()), 'scan pairing mismatch')
    return proto, scans, lock


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', metavar='LOCK_SHA256')
    mode.add_argument('--execute-once', metavar='LOCK_SHA256')
    args = parser.parse_args()
    pin = args.preflight or args.execute_once
    proto, scans, _ = _inputs(pin)
    if args.preflight:
        rng = np.random.default_rng(29)

        def sim_load(key):
            s, ses = key
            mat = rng.normal(size=(814, 100))
            ex = {'scorable': True, 'matrix': mat, 'digest': sha256(mat.tobytes()).hexdigest(),
                  'L': 814, 'n_nss': 4, 'fd_mean_mm': 0.1, 'fd_frac_gt_0p5': 0.0, 'fd_win_frac_gt_0p5': 0.0}
            return ex, {k: v for k, v in ex.items() if k != 'matrix'}

        sim = _evaluate(proto, sim_load)
        print('synthetic 7-subject H1-Cov-R+Cal:', len(sim['days']), 'days; max_dense_error=', sim['max_dense_error'])
        return

    result = {
        'schema': 'magi_hg.h1_cov_r.results.v1',
        'execution_lock_sha256': pin,
        'atlas_receipt': None,
        'receipts': [],
        'status': 'aborted',
        'scored': False,
        'promotion': 'none',
        'retrospective': True,
        'prospective_specificity': None,
    }
    bucket_host = proto['source']['bucket_host']
    with OUTPUT.open('x') as out:
        try:
            with TemporaryDirectory(prefix='magi_h1_cov_r_atlas_', dir='/tmp') as atlas_dir:
                atlas_path = Path(atlas_dir) / 'atlas.dlabel.nii'
                result['atlas_receipt'] = _fetch_atlas(proto['source']['atlas'], atlas_path)
                labels = np.asarray(nib.load(atlas_path).get_fdata()[0], dtype=np.int32)
            _require(labels.shape == (64984,) and np.array_equal(np.unique(labels), np.arange(101)), 'atlas labels mismatch')

            def load_scan(key):
                objs = scans[key]
                with TemporaryDirectory(prefix='magi_h1_cov_r_scan_', dir='/tmp') as folder:
                    tmp = Path(folder)
                    conf = tmp / 'confounds.tsv'
                    img = tmp / 'rest.dtseries.nii'
                    _fetch_object(bucket_host, objs['confounds'], conf, result['receipts'])
                    _fetch_object(bucket_host, objs['dtseries'], img, result['receipts'])
                    ex = extract_scan_general(img, conf.read_bytes(), labels, min_len=int(proto['min_renumbered_len']))
                meta = {k: v for k, v in ex.items() if k != 'matrix'}
                print('completed', key[0], key[1], 'scorable=', ex['scorable'], flush=True)
                return ex, meta

            measured = _evaluate(proto, load_scan)
            json.dumps(measured, allow_nan=False)
            result.update(measured, status='complete')
        except BaseException as err:
            result['failure'] = f'{type(err).__name__}: {err}'
            raise
        finally:
            result['body_bytes'] = sum(r['body_bytes'] for r in result['receipts'])
            json.dump(result, out, indent=2, allow_nan=False)
            out.write('\n')


if __name__ == '__main__':
    main()
