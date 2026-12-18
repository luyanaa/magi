"""Offline numerical kernels. No fetch, scan loader, or human execution entry point."""
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[2] / 'results/magi_hg'
PLAN = json.loads((ROOT / 'h1_multivariate_v1_protocol.json').read_text())
ORIGINS = PLAN['origins_after_leading_nss']
WINDOW, H = PLAN['context_tr'], PLAN['horizon_tr']
COV, DYN = PLAN['cov'], PLAN['dyn']


def _context(day, origin):
    block = day[origin - WINDOW:origin]
    if len(block) != WINDOW or not np.isfinite(block).all():
        raise ValueError('incomplete context')
    center = block.mean(0)
    scale = block.std(0)
    if np.any(scale == 0):
        raise ValueError('constant parcel')
    return (block - center) / scale, center, scale


def _diagonal(z):
    x, y = z[:-1], z[1:]
    return np.clip((x * y).sum(0) / (x * x).sum(0), 0, 0.995)


def _history_pairs(days):
    if len(days) != PLAN['k']:
        raise ValueError('history budget mismatch')
    blocks = np.stack([_context(day, t)[0] for day in days for t in ORIGINS])
    # Slice before flattening: neither days nor disjoint contexts are adjacent observations.
    return blocks[:, :-1].reshape(-1, blocks.shape[-1]), blocks[:, 1:].reshape(-1, blocks.shape[-1])


def _regularize(errors):
    second = errors.T @ errors / len(errors)
    diagonal = np.diag(second.diagonal() + COV['ridge'])
    full = (1 - COV['diagonal_shrinkage']) * second
    np.fill_diagonal(full, diagonal.diagonal())
    return diagonal, full


def covariance_forecasts(context, history, eligible_donor=None):
    """Return a single standardized path mean and alternative innovation covariances."""
    d = _diagonal(context)
    mean = d ** np.arange(1, H + 1)[:, None] * context[-1]
    local_diag, local_full = _regularize(context[1:] - context[:-1] * d)
    weight = COV['history_fraction']

    def prior(pairs):
        x, y = pairs
        return _regularize(y - x * d)[1]

    own = prior(history)
    arms = {'C0': local_diag, 'C1': local_full, 'C2': own,
            'C3': (1 - weight) * local_full + weight * own}
    if eligible_donor is not None:
        if any(a.shape != b.shape for a, b in zip(history, eligible_donor, strict=True)):
            raise ValueError('unmatched donor budget')
        arms['C4'] = (1 - weight) * local_full + weight * prior(eligible_donor)
    return mean, d, arms


def _absolute_normal(mean, variance):
    sd = np.sqrt(variance)
    z = mean / sd
    return sd * np.sqrt(2 / np.pi) * np.exp(-0.5 * z * z) + mean * (2 * ndtr(z) - 1)


def path_scores(truth, mean, d, q, normals):
    """Gaussian joint density by triangular innovation whitening, not marginal NLL."""
    error = truth - mean
    innovations = error.copy()
    innovations[1:] -= d * error[:-1]
    chol = np.linalg.cholesky(q)
    white = np.linalg.solve(chol, innovations.T)
    nll = 0.5 * (np.log(2 * np.pi) + (white * white).mean()) + np.log(chol.diagonal()).mean()
    paths = normals @ chol.T
    for h in range(1, H):
        paths[:, :, h] += paths[:, :, h - 1] * d
    a, b = paths
    energy = np.linalg.norm(a - error, axis=(1, 2)).mean() - 0.5 * np.linalg.norm(a - b, axis=(1, 2)).mean()

    # Same-time covariance; lag-l same-parcel covariance is d**l times the earlier variance.
    cov = np.empty((H, *q.shape))
    cov[0] = q
    decay = np.outer(d, d)
    for h in range(1, H):
        cov[h] = q + decay * cov[h - 1]
    var = cov.diagonal(axis1=1, axis2=2)
    i, j = np.triu_indices(len(d), 1)
    space = _absolute_normal(mean[:, i] - mean[:, j], var[:, i] + var[:, j] - 2 * cov[:, i, j])
    u, v = np.triu_indices(H, 1)
    lag_cov = var[u] * d ** (v - u)[:, None]
    time = _absolute_normal(mean[u] - mean[v], var[u] + var[v] - 2 * lag_cov)
    scores = {'joint_nll': float(nll), 'energy': float(energy),
              'coverage_90': float(np.mean(np.abs(error) <= 1.6448536269514722 * np.sqrt(var))),
              'variogram_space': float(np.mean((np.abs(truth[:, i] - truth[:, j]) - space) ** 2)),
              'variogram_time': float(np.mean((np.abs(truth[u] - truth[v]) - time) ** 2))}
    return scores, error.T @ error / H - cov.mean(0)


def _ridge_correction(x, y, d):
    gram = x.T @ x
    gram.flat[::len(d) + 1] += DYN['ridge_per_pair'] * len(x)
    return np.linalg.solve(gram, x.T @ (y - x * d))


def dynamics_scores(z, truth, history):
    """Row-vector convention. Compare rank-matched residual maps with the same initial state."""
    d = _diagonal(z)
    today = _ridge_correction(z[:-1], z[1:], d)
    x, y = history
    prior_d = np.clip((x * y).sum(0) / (x * x).sum(0), 0, 0.995)
    frozen = _ridge_correction(x, y, prior_d)
    weight = DYN['history_fraction']
    scores = {'diagonal': float(np.mean((z[-1] * d ** np.arange(1, H + 1)[:, None] - truth) ** 2))}
    for name, correction in [('local', today), ('frozen', frozen),
                             ('shrink_only', (1 - weight) * today),
                             ('adapted', (1 - weight) * today + weight * frozen)]:
        u, s, vt = np.linalg.svd(correction, full_matrices=False)
        for rank in DYN['ranks']:
            transition = np.diag(d) + (u[:, :rank] * s[:rank]) @ vt[:rank]
            transition /= max(1., np.linalg.norm(transition, 2) / DYN['operator_norm_cap'])
            state = z[-1]
            loss = 0.
            for target in truth:
                state = state @ transition
                loss += np.mean((state - target) ** 2)
            scores[f'{name}_r{rank}'] = float(loss / H)
    return scores


def evaluate_day(day, completed, target, *, dynamics=False):
    """Use only the four specific completed sessions allowed by both calendars."""
    subject, session = target
    rows = json.loads((ROOT / PLAN['history']).read_text())['targets']
    lookup = {(r['subject'], r['target']): r['history'][str(PLAN['k'])] for r in rows}
    keys = [(subject, prior) for prior in lookup[target]]
    if not all(k in completed for k in keys):
        raise ValueError('missing common-prior day')
    pairs = _history_pairs([completed[k] for k in keys])
    if day.shape[1] != PLAN['parcels'] or len(day) < ORIGINS[-1] + H:
        raise ValueError('incomplete target day')
    windows, discrepancies = [], {}
    for origin in ORIGINS:
        z, center, scale = _context(day, origin)
        truth = (day[origin:origin + H] - center) / scale
        if not np.isfinite(truth).all():
            raise ValueError('missing truth')
        if dynamics:
            windows.append(dynamics_scores(z, truth, pairs))
            continue
        mean, d, arms = covariance_forecasts(z, pairs)
        rng = np.random.default_rng([COV['seed'], list(lookup).index(target), origin])
        normals = rng.standard_normal((2, COV['draw_pairs'], H, len(d)))
        window = {}
        for key, q in arms.items():
            window[key], gap = path_scores(truth, mean, d, q, normals)
            if key in discrepancies:
                discrepancies[key] += gap
            else:
                discrepancies[key] = gap
        windows.append(window)
    if dynamics:
        return {key: float(np.mean([w[key] for w in windows])) for key in windows[0]}
    result = {}
    for key, gap in discrepancies.items():
        result[key] = {m: float(np.mean([w[key][m] for w in windows])) for m in windows[0][key]}
        result[key]['covariance_rmse'] = float(np.sqrt(np.mean((gap / len(windows)) ** 2)))
    return result


def primary_summary(scores, *, dynamics=False):
    """Distinguish the primary comparison from simpler ways to regularize coupling."""
    if not dynamics:
        return _summarize({k: r['C3']['joint_nll'] - r['C1']['joint_nll'] for k, r in scores.items()})
    rank = DYN['primary_rank']
    comparisons = {
        control: _summarize({k: r[f'adapted_r{rank}'] - r[control] for k, r in scores.items()})
        for control in (f'local_r{rank}', 'diagonal', f'shrink_only_r{rank}')
    }
    return {'comparisons': comparisons, 'support': all(c['support'] for c in comparisons.values())}


def _summarize(diffs):
    subjects = PLAN['subjects']
    required = {(s, f'ses-func{n:02d}') for s in subjects for n in PLAN['target_sessions']}
    if diffs.keys() != required:
        raise ValueError('incomplete target grid')
    if not np.isfinite(list(diffs.values())).all():
        raise ValueError('nonfinite primary score')

    def medians(drop=None):
        return {s: float(np.median([v for k, v in diffs.items() if k[0] == s and k != drop]))
                for s in subjects}

    individual = medians()
    deleted = [sum(medians(k).values()) / len(subjects) for k in diffs]
    return {'medians': individual, 'equal_subject': sum(individual.values()) / len(subjects),
            'drop_one_day_range': [min(deleted), max(deleted)],
            'support': max(individual.values()) < 0 and max(deleted) < 0}
