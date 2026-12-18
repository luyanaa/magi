"""Run one sealed, synthetic-only row-9 calibration lane."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib import import_module
import json
import os
import platform

import numpy as np
import scipy

from . import launch_contract as contract

PROTOCOL = {
    'path': 'results/magi_hg/nl3_row9_synthetic_calibration_v1_protocol.json',
    'sha256': '628b5abe76423c04a5819b4f943307faf3ad15c7e8737125d91a94489e5dfecf',
    'commit': 'dddfaac056238c06fb68b5a24dc827b654e1eae2',
}
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
SOURCES = ('nl3_row9_calibration.py', 'nl3_row9_synthetic.py', 'nl3_statespace.py',
           'nl2_analysis.py', 'nl2_statespace.py', 'nl1_models.py', 'nl0_residual_diagnostics.py',
           'launch_contract.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lane', choices=('nll', 'path_es'))
    parser.add_argument('--jobs', type=int, default=1, help='single-threaded workers (default: 1)')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    threads = {k: os.environ.get(k) for k in THREADS}
    if any(v != '1' for v in threads.values()):
        parser.error('set all three BLAS/OMP thread variables to 1 before launching')
    cfg = contract.pinned_json(PROTOCOL)
    destination = contract.ROOT / cfg[args.lane]['artifact']
    if destination.exists():
        raise FileExistsError(destination.name)
    stem = f'nl3_row9_{args.lane}_calibration'
    root = contract.ROOT / 'experiments/magi_hg_round'
    digests = {path: sha256((root / path).read_bytes()).hexdigest() for path in (*SOURCES, stem + '.py')}
    lane = import_module(f'.{stem}', __package__)
    result = lane.run(cfg, jobs=args.jobs)
    artifact = {
        'schema': f'magi_hg.nl3.row9_synthetic_calibration.{args.lane}.result.v1',
        'lane': args.lane, 'status': 'complete', 'protocol': PROTOCOL, 'scope': cfg['scope'],
        'code_sha256': digests,
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                    'threads': threads, 'jobs': args.jobs},
        **result,
    }
    encoded = json.dumps(artifact, indent=2, allow_nan=False) + '\n'
    with destination.open('x', encoding='utf-8') as out:
        out.write(encoded)
    print(f'[row9 calibration:{args.lane}] complete: {destination.name}', flush=True)


if __name__ == '__main__':
    main()
