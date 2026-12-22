"""PI3-Support: fixed-suffix behavioral eligibility, no neural I/O or scoring."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np

from . import launch_contract as contract
from . import pi3_ibl_assay as assay
from . import pi3_ibl_local as local
from . import pi3_support_cv as cv

PIN = {'path': 'results/magi_hg/pi3_support_v1_protocol.json',
       'sha256': '63fcd8aac50e4e87d65c23753964d3d7c05157f8a83c2f1e26ee197e6df1d03e'}
OUT = contract.ROOT / 'results/magi_hg/pi3_support_v1_results.json'
BINARY = {'onset', 'task_state'}


def windows(old_end, design):
    stop = old_end + design['gap_s'] + max(design['train_seconds'])
    cal = stop + design['gap_s']
    start = cal + design['history_s']
    return ({str(length): [stop-length, stop] for length in design['train_seconds']},
            [cal, start], [start, start+design['evaluation_s']])


def _movement(t, cumulative, end):
    left = np.searchsorted(t, end-1, side='left')
    right = np.searchsorted(t, end, side='left')
    valid = (left > 0) & (right-left >= 2)
    path = np.full(len(end), np.nan)
    path[valid] = cumulative[right[valid]-1] - cumulative[left[valid]-1]
    return path


def task_state(trials, end):
    """At end minus epsilon. Keep incomplete or unobserved states missing."""
    start = trials['intervals_0']
    if not len(start) or not np.isfinite(start).all() or not (np.diff(start) > 0).all():
        raise ValueError('unusable trial clock')
    idx = np.searchsorted(start, end, side='left') - 1
    stim, feedback = trials['stimOn_times'][idx], trials['feedback_times'][idx]
    valid = ((idx >= 0) & (end <= trials['intervals_1'][-1]) & (start[idx] <= stim)
             & (stim <= feedback) & (feedback <= trials['intervals_1'][idx]))
    return np.where(valid, ((stim < end) & (feedback >= end)).astype(float), np.nan)


def targets(stream, trials, origins, h, cumulative):
    t, x = stream['wheel_t'], stream['wheel_x']
    net = assay.targets(t, x, origins, h*1000)['target']
    end = origins + h
    movement = _movement(t, cumulative, end)
    before = _movement(t, cumulative, end-1)
    onset = np.where(np.isfinite(before) & np.isfinite(movement),
                     ((before < .05) & (movement >= .05)).astype(float), np.nan)
    return {'net': net, 'intensity': movement, 'onset': onset, 'task_state': task_state(trials, end)}


def phase(stream, start, stop, first, anchors, design):
    clip = assay.clip_stream(stream, start, stop)
    t, x = clip['wheel_t'], clip['wheel_x']
    origins = np.arange(first, stop - max(design['horizons_s']) + 1, dtype=np.float64)
    features, counts = assay.wheel_features(t, x, origins)
    features = np.column_stack((features, assay.task_features(clip['trials'], origins)))
    valid = ((counts > 0).all(axis=1) & (origins <= anchors[1]) & (origins <= stop)
             & (origins - design['shift_s'] - design['neural_bins'] >= max(start, anchors[0])))
    path = np.zeros(len(x), dtype=np.float64)
    np.cumsum(np.abs(np.diff(x)), out=path[1:])
    responses = {h: targets(clip, stream['trials'], origins, h, path) for h in design['horizons_s']}
    return origins, features, valid, responses


def paired(data, h, endpoint, *, test=False):
    times, x, eligible, y = data
    label = y[h][endpoint]
    keep = eligible & np.isfinite(label)
    used = times[keep]
    counts = dict(candidates=len(times), history_missing=int((~eligible).sum()),
                  target_missing_after_history=int((eligible & ~keep).sum()), paired=len(used),
                  origins_sha256=local._array_sha(used))
    if endpoint in BINARY:
        counts['positive'] = int(label[keep].sum())
        counts['minority'] = min(counts['positive'], len(used) - counts['positive'])
    if test:
        counts['first_180_paired'] = int(np.count_nonzero(used <= times[0] + 150))
    return used, x[keep], label[keep], counts


def compare(train, test, h, endpoint, gate, coverage_ok):
    times, x, y, fit = paired(train, h, endpoint)
    _, xx, yy, evaluation = paired(test, h, endpoint, test=True)
    binary = endpoint in BINARY
    reasons = []
    if not coverage_ok:
        reasons.append('phase_coverage')
    if fit['paired'] < gate['min_fit'] or evaluation['paired'] < gate['min_eval']:
        reasons.append('row_floor')
    if binary and (fit['minority'] < gate['binary_minority_fit'] or
                   evaluation['minority'] < gate['binary_minority_eval']):
        reasons.append('minority_floor')
    result = dict(fit=fit, evaluation=evaluation, blockers=reasons, behavior=None)
    if reasons:
        return result
    try:
        splits = cv.folds(times, h)
    except ValueError:
        reasons.append('insufficient_purged_folds')
        return result
    result['folds'] = []
    for left, right in splits:
        gap = times[right[0]] - (times[left[-1]] + h)
        if gap < 0:
            raise ValueError('training label crosses validation boundary')
        result['folds'].append(dict(train=len(left), validation=len(right),
                                    purged=int(right[0]-len(left)), margin_s=float(gap)))
    selection = cv.behavior(x, y, times, h, xx, yy, binary=binary)
    result['behavior'] = {k: selection[k] for k in ('selected','cv_mse','eval_mse')}
    return result


def load(row, files, clock):
    t, x = assay._wheel(*(np.load(files[k], allow_pickle=False) for k in ('wheel_t','wheel_x')))
    trials = local.m0._read_trials(files['trial'])
    bpod = np.load(files['bpod'], allow_pickle=False)
    assay.require(bpod.ndim == 2 and bpod.shape[1] == 2 and np.isfinite(bpod).all()
                  and (np.diff(bpod[:, 0]) >= 0).all(), 'invalid Bpod intervals')
    aligned = local.m0._bpod_alignment(trials['intervals_0'], bpod, clock)
    old = row['bpod']
    assay.require(aligned['bpod_pass'] and aligned['bpod_rows'] == old['bpod_rows']
                  and abs(aligned['bpod_rate']-old['bpod_rate']) <= 1e-12
                  and abs(aligned['bpod_p95_s']-old['bpod_p95_s']) <= 1e-9, 'Bpod mismatch')
    _, knots = local.intake._knots(files)
    anchors = knots[[0, -1], 1].tolist()
    assay.require(np.allclose(anchors, row['ap_anchor_span_s'], rtol=0., atol=1e-12), 'sync mismatch')
    return dict(wheel_t=t, wheel_x=x, trials=trials), anchors


def run_mouse(row, files, cfg, clock):
    design, gate = cfg['design'], cfg['support']
    stream, anchors = load(row, files, clock)
    spans, cal, evaluation = windows(row['selected']['windows_s_half_open'][-1][1], design)
    coverage = local._phase_coverage(stream['wheel_t'], stream['wheel_x'], stream['trials'],
                                     [*spans.values(), cal, evaluation], clock)
    test = phase(stream, cal[0], evaluation[1], evaluation[0], anchors, design)
    scores = {}
    for i, (length, (start, stop)) in enumerate(spans.items()):
        covered = (anchors[0] <= start and anchors[1] >= evaluation[1]
                   and all(c['wheel_coverage_pass'] and c['complete_trials'] >= gate['min_trials_per_phase']
                           and all(c['trial_events'].values()) for c in (coverage[i], *coverage[-2:])))
        train = phase(stream, start, stop, start + design['shift_s'] + design['neural_bins'], anchors, design)
        scores[length] = {str(h): {k: compare(train, test, h, k, gate, covered) for k in train[-1][h]}
                          for h in design['horizons_s']}
    return dict(subject=row['subject'], coverage=coverage, fit=spans, history=cal,
                evaluation=evaluation, bpod_match=True, sync_anchor_match=True, comparisons=scores)


def summarize(animals, design):
    if len(animals) != 6 or len({a['subject'] for a in animals}) != 6:
        raise ValueError('require all six mice')
    summary = {}
    for length in design['train_seconds']:
        outcomes = {}
        for endpoint in ('net','intensity','onset','task_state'):
            cells = [a['comparisons'][str(length)][str(design['primary_horizon_s'])][endpoint] for a in animals]
            valid = [not c['blockers'] for c in cells]
            # Do not average over different survivor sets.
            means = None
            if all(valid):
                means = {arm: float(np.mean([c['behavior']['eval_mse'][arm] for c in cells]))
                         for arm in cells[0]['behavior']['eval_mse']}
            outcomes[endpoint] = dict(eligible=sum(valid), fit=[c['fit']['paired'] for c in cells],
                                      evaluation=[c['evaluation']['paired'] for c in cells], equal_mouse_loss=means)
        summary[str(length)] = outcomes
    chosen = next((s for s in design['primary_training_candidates'] if summary[str(s)]['net']['eligible'] == 6), None)
    return dict(primary_support=summary, shortest_supported_s=chosen,
                status='behavior_support_only' if chosen else 'support_insufficient',
                neural_authorized=False, neural_bytes=0, neural_supported=None, scored=False, promotion='none')


def main():
    import pyarrow
    cfg = contract.pinned_json(PIN)
    parent = contract.pinned_json(cfg['parent'])
    runtime = dict(python=platform.python_version(), numpy=np.__version__, pyarrow=pyarrow.__version__)
    assay.require(all(parent['runtime']['neural'][k] == v for k, v in runtime.items()), 'runtime mismatch')
    for rel, digest in {**parent['scope']['code_sha256'], **cfg['dependencies']}.items():
        assay.require(sha256((contract.ROOT/rel).read_bytes()).hexdigest() == digest, 'dependency mismatch')
    split = contract.pinned_json(parent['scope']['parents']['short_split'])
    roster = [r for r in split['screened'] if r['disposition'] == 'eligible']
    assay.require([r['subject'] for r in roster] == parent['cohort_order'], 'wrong split')
    clock = contract.pinned_json(local.M0)['clock_gate']
    cache = local.SIDECAR_ROOT.expanduser()
    assay.require(cache.is_dir() and not cache.is_symlink(), 'missing local sidecars')
    if OUT.exists() or OUT.is_symlink():
        raise FileExistsError(OUT.name)
    sources = [local._verified_sidecars(r, cache) for r in roster]
    animals = [run_mouse(row, pair[0], cfg, clock) for row, pair in zip(roster, sources, strict=True)]
    report = dict(schema='magi_hg.pi3_support.results.v1', protocol=PIN, runtime=runtime,
                  source_sha256={Path(p).name: sha256(Path(p).read_bytes()).hexdigest() for p in (__file__, cv.__file__)},
                  sidecars_verified=sum(len(pair[0]) for pair in sources), animals=animals,
                  **summarize(animals, cfg['design']))
    with OUT.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(report['status'], report['shortest_supported_s'], report['sidecars_verified'])


if __name__ == '__main__':
    main()
