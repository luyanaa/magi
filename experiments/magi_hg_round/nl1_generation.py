"""PG2-lineage free-generation metrics for the sealed NL1 comparison.

The statistics replicate experiments/zebrafish_v2_round/pg2_slow_fast_generation.py
exactly: same centering, normalization, Hann periodogram doubling rule, lag set,
prefixes, tail threshold and epsilon floor.  NL1 adds only two path-MSE metrics.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist, pdist

SCORING = {
    'lags_frames': [2, 9, 18],
    'spatial_probe_prefix': 16,
    'psd_probe_prefix': 16,
    'diagnostic_tail_fit_sd': 5.0,
    'epsilon_variance': 1e-12,
}
METRIC_KEYS = ('amplitude', 'spatial_cov', 'temporal_cov', 'acf', 'path_es', 'psd_tv',
               'tail_rate', 'reference_tail_rate', 'mse', 'mean_draw_mse')


def path_statistics(paths: np.ndarray) -> dict:
    draws, frames, _ = paths.shape
    amplitude = np.sqrt(np.einsum('mtc,mtc->c', paths, paths) / (draws * frames))
    centered = paths - paths.mean(axis=1, keepdims=True)
    k = SCORING['spatial_probe_prefix']
    spatial = centered[:, :, :k].reshape(draws * frames, k)
    cov = (spatial.T @ spatial) / (draws * (frames - 1))
    lag_cov = np.stack([np.einsum('mtc,mtc->c', centered[:, lag:], centered[:, :-lag]) / (draws * (frames - lag))
                        for lag in SCORING['lags_frames']])
    variance = np.einsum('mtc,mtc->c', centered, centered) / (draws * frames)
    floor = SCORING['epsilon_variance']
    subset = centered[:, :, :SCORING['psd_probe_prefix']] * np.hanning(frames)[None, :, None]
    power = np.square(np.abs(np.fft.rfft(subset, axis=1)[:, 1:, :])).mean(axis=0)
    power[:len(power) - int(frames % 2 == 0)] *= 2.0
    return {
        'amplitude': amplitude,
        'spatial_cov': cov,
        'temporal_cov': lag_cov,
        'acf': lag_cov / np.maximum(variance, floor),
        'psd': power / np.maximum(power.sum(axis=0), floor),
        'tail': float(np.mean(np.abs(paths) > SCORING['diagnostic_tail_fit_sd'])),
    }


@dataclass(frozen=True)
class Ensemble:
    flat: np.ndarray
    half_pair_distance: float
    statistics: dict


def ensemble(paths: np.ndarray) -> Ensemble:
    flat = paths.reshape(len(paths), -1)
    return Ensemble(flat, float(0.5 * pdist(flat).mean()), path_statistics(paths))


def score(ens: Ensemble, truth: np.ndarray, reference: dict) -> dict[str, float]:
    pred = ens.statistics
    errors = {key: float(np.sqrt(np.mean(np.square(pred[key] - reference[key]))))
              for key in ('amplitude', 'spatial_cov', 'temporal_cov', 'acf')}
    diff = ens.flat - truth.reshape(1, -1)
    per_draw_mse = np.einsum('ij,ij->i', diff, diff) / truth.size
    mean_path = ens.flat.mean(axis=0)
    mdiff = mean_path - truth.reshape(-1)
    return {
        **errors,
        'path_es': float((cdist(ens.flat, truth.reshape(1, -1)).mean() - ens.half_pair_distance) / np.sqrt(truth.size)),
        'psd_tv': float(0.5 * np.abs(pred['psd'] - reference['psd']).sum(axis=0).mean()),
        'tail_rate': pred['tail'],
        'reference_tail_rate': reference['tail'],
        'mse': float(np.mean(np.square(mdiff))),
        'mean_draw_mse': float(per_draw_mse.mean()),
    }


def reference_of(truth: np.ndarray) -> dict:
    """Reference statistics of one heldout truth window, shape (frames, probes)."""
    return path_statistics(truth[None, :, :])


def window_summary(windows: list[dict[str, float]]) -> dict:
    return {'mean': {key: float(np.mean([row[key] for row in windows])) for key in windows[0]},
            'windows': windows}
