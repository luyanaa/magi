"""Offline supplement: a published program is not a fish acquisition clock."""
from __future__ import annotations

import argparse
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from . import z_stim_support as prior

LOCK = prior.ROOT / 'results/magi_hg/z_stim_sequence_v1_lock.json'
LOCK_SHA256 = '7f4faa14a8ea5c7d2c78cf69869c95211c09626f109cbdd44629f7736c1f43b2'


def audit(path: Path) -> dict:
    lock = LOCK.read_bytes()
    prior.require(sha256(lock).hexdigest() == LOCK_SHA256, 'Sequence scope changed')
    cfg = json.loads(lock)
    protocol = prior.read_protocol()
    prior.require(prior.PROTOCOL_SHA256 == cfg['prior_protocol_sha256'] and
                  prior._sha256(LOCK.with_name('z_stim_support_v1_results.json')) == cfg['prior_result_sha256'],
                  'Parent audit changed')
    prior.require(path.is_file() and not path.is_symlink() and path.stat().st_size == cfg['bytes'],
                  'Wrong original file or length')
    raw = path.read_bytes()
    prior.require(md5(raw).hexdigest() == cfg['md5'], 'Release checksum mismatch')
    sequence = np.load(BytesIO(raw), allow_pickle=False)
    prior.require(sequence.ndim == 1 and set(np.unique(sequence)) == {'dark', 'light'},
                  'No supported two-state program')
    dark = sequence == 'dark'
    edges = np.flatnonzero(np.diff(dark, prepend=False, append=False))
    starts, stops = edges[::2], edges[1::2]
    iti = np.diff(starts)
    lo, hi = protocol['timing_support']['nominal_interval_s']
    taps = protocol['kernel_support']['kernel_lengths_s']
    designs = {}
    for tag, left, right in [('full', 0, len(sequence)), ('nominal', lo, hi)]:
        ons = starts[(starts >= left) & (starts < right)] - left
        designs[tag] = {
            'indices': [left, right], 'dark_samples': int(dark[left:right].sum()),
            'onsets': int(ons.size),
            'fir_onset_only': {str(k): prior._kernel_case(k, ons.tolist(), right-left) for k in taps},
        }
    # With constant pulse width, an onset lag can duplicate an offset lag.
    on, _ = prior._fir_design(starts.tolist(), len(sequence), 10)
    off, _ = prior._fir_design(stops.tolist(), len(sequence), 10)
    joint = prior._design_metrics(np.column_stack((on, off[:, 1:])))
    return {
        'schema': 'magi_hg.z_stim.sequence_results.v1', 'lock_sha256': LOCK_SHA256,
        'runner_sha256': prior._sha256(Path(__file__)), 'sha256': sha256(raw).hexdigest(),
        'release_md5': cfg['md5'], 'bytes': len(raw), 'shape': list(sequence.shape), 'dtype': sequence.dtype.str,
        'dark_intervals_half_open': np.column_stack((starts, stops)).tolist(),
        'distinct_onset_intervals': np.unique(iti).tolist(),
        'iti_diversity_pass': bool(np.unique(iti).size >= protocol['trial_support']['minimum_distinct_itis']),
        'designs_in_program_samples_only': designs, 'joint_onset_offset_10_taps': joint,
        'mapping': 'One sample per second and common zero are hypothetical. No mapping to individual fish, notebook filename or realized stimulus established.',
        'verified_fish_events': 0, 'trial_level_scoring_supported': False,
        'kernel_scoring_supported': False, 'intervention_claim_supported': False,
        'scored': False, 'promotion': 'none',
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    print(json.dumps(audit(parser.parse_args().file), indent=2, allow_nan=False))
