"""Synthetic verification for H1-Dyn direct dynamics audit and lock/audit logic."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from experiments.magi_hg_round import h1_dyn
from experiments.magi_hg_round import h1_dyn_audit
from experiments.magi_hg_round import h1_multivariate as h1


def test_direct_dynamics_audit_matches_h1_multivariate_exactly():
    rng = np.random.default_rng(20261220)
    day = rng.normal(size=(814, 100))
    history = [rng.normal(size=(814, 100)) for _ in range(4)]
    completed = {('sub-MSC01', f'ses-func0{i}'): h for i, h in enumerate(history, start=1)}
    ref = h1.evaluate_day(day, completed, ('sub-MSC01', 'ses-func05'), dynamics=True)
    got = h1_dyn.direct_dynamics_audit(day, history)
    assert set(ref) == set(got)
    max_diff = max(abs(ref[k] - got[k]) for k in ref)
    assert max_diff <= 1e-12


def test_h1_dyn_preflight_simulation_with_temp_lock(monkeypatch, tmp_path):
    lock_file = tmp_path / 'h1_dyn_lock.json'
    proto = json.loads((h1.ROOT / 'h0_l_r2c_v1_protocol.json').read_text())
    deps = {
        'experiments/magi_hg_round/h1_multivariate.py': sha256(
            (h1_dyn.ROOT / 'experiments/magi_hg_round/h1_multivariate.py').read_bytes()
        ).hexdigest(),
    }
    import nibabel as nib
    import platform
    import scipy

    payload = {
        'schema': 'magi_hg.h1_dyn.execution_lock.v1',
        'runtime': {
            'python': platform.python_version(),
            'numpy': np.__version__,
            'scipy': scipy.__version__,
            'nibabel': nib.__version__,
            'architecture': platform.machine(),
        },
        'sha256': deps,
    }
    raw = json.dumps(payload, indent=2).encode()
    lock_file.write_bytes(raw)
    pin = sha256(raw).hexdigest()
    monkeypatch.setattr(h1_dyn, 'LOCK', lock_file)
    scans, targets, _, _ = h1_dyn._inputs(pin)
    rng = np.random.default_rng(19)
    sim = h1_dyn._evaluate(scans, targets, lambda key: (rng.normal(size=(814, 100)), {}))
    assert len(sim['days']) == 12
    assert sim['max_audit_diff'] <= 1e-12
    assert set(sim['primary']['comparisons']) == {'local_r2', 'diagonal', 'shrink_only_r2'}
