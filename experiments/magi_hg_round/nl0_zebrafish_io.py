"""Read only the NL0 allowlisted trace/panel slices after identity checks."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import stat

import h5py
import hdf5plugin  # noqa: F401 - register the pinned HDF5 codecs
import numpy as np

from .nl0_residual_diagnostics import DiagnosticError


def _panel_digest(ids: list[int]) -> str:
    return sha256(json.dumps(ids, separators=(',', ':')).encode('ascii')).hexdigest()


def validate_panels(protocol: dict, receipt: dict) -> dict:
    validated = {}
    for entry in protocol['data']['fish']:
        fish = entry['id']
        row = receipt['fish'][fish]
        if row['traces_sha256'] != entry['traces_sha256']:
            raise DiagnosticError(f'{fish}: panel receipt does not bind the trace')
        panels = {}
        for role, size_key in (('context', 'context_size'), ('probe', 'hidden_probe_size')):
            ids = row[f'{role}_roi_indices']
            if (len(ids) != protocol['panels'][size_key] or any(type(i) is not int for i in ids)
                    or ids != sorted(set(ids)) or min(ids) < 0 or max(ids) >= entry['shape'][0]
                    or _panel_digest(ids) != entry[f'{role}_panel_sha256']):
                raise DiagnosticError(f'{fish}: invalid {role} panel receipt')
            panels[role] = ids
        if set(panels['context']).intersection(panels['probe']):
            raise DiagnosticError(f'{fish}: context and hidden probe panels overlap')
        validated[fish] = panels
    return validated


@contextmanager
def _regular_file(path: Path):
    if not path.is_absolute() or '..' in path.parts:
        raise DiagnosticError('Expected an absolute, normalized local trace path')
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, dir_flags)
    try:
        for part in path.parts[1:-1]:
            child = os.open(part, dir_flags, dir_fd=fd)
            os.close(fd)
            fd = child
        raw_fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(raw_fd, 'rb') as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise DiagnosticError('Trace is not a regular file')
            yield stream
    finally:
        os.close(fd)


class Trace:
    def __init__(self, dataset: h5py.Dataset, fish: str, panels: dict, info: dict, ledger: list):
        self._dataset, self._panels, self._info, self._ledger = dataset, panels, info, ledger
        self.fish = fish
        self._read_slices: set[tuple[str, str]] = set()
        self._targets_released = False

    def _read(self, phase: str, role: str, lo: int, hi: int) -> np.ndarray:
        a, b = self._info[phase + '_frames']
        if (not a <= lo < hi <= b or any(lo < end and start < hi for start, end in self._info['embargo_frames'])
                or (phase, role) in self._read_slices):
            raise DiagnosticError(f'{self.fish}: unauthorized or repeated {phase}/{role} slice')
        ids = self._panels[role]
        entry = {'event': 'decode_slice', 'fish': self.fish, 'phase': phase, 'role': role,
                 'frames_half_open': [lo, hi], 'roi_count': len(ids), 'complete': False}
        self._ledger.append(entry)
        raw = self._dataset[ids, lo:hi].T
        if raw.shape != (hi-lo, len(ids)) or not np.isfinite(raw).all():
            raise DiagnosticError(f'{self.fish}: incomplete or nonfinite {phase}/{role} slice')
        self._read_slices.add((phase, role))
        entry['complete'] = True
        return raw

    def read_fit(self) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self._info['fit_frames']
        return self._read('fit', 'context', lo, hi), self._read('fit', 'probe', lo, hi)

    def read_context(self, phase: str) -> np.ndarray:
        if phase not in ('calibration', 'score') or ('fit', 'probe') not in self._read_slices:
            raise DiagnosticError(f'{self.fish}: context release is outside the authorized phase order')
        return self._read(phase, 'context', *self._info[phase + '_frames'])

    def release_targets(self) -> None:
        if self._targets_released or not {('calibration', 'context'), ('score', 'context')} <= self._read_slices:
            raise DiagnosticError(f'{self.fish}: targets cannot be released before context replay')
        self._targets_released = True
        self._ledger.append({'event': 'release_heldout_targets', 'fish': self.fish})

    def read_targets(self, phase: str) -> np.ndarray:
        if not self._targets_released or phase not in ('calibration', 'score'):
            raise DiagnosticError(f'{self.fish}: heldout probes are not yet released for scoring')
        lo, hi = self._info[phase + '_origins']
        horizon = self._info['primary_horizon_frames']
        return self._read(phase, 'probe', lo+horizon, hi+horizon)


@contextmanager
def admit(root: Path, data: dict, entry: dict, panels: dict, info: dict, ledger: list):
    fish = entry['id']
    if entry['file'] != f'{fish}/traces.h5' or Path(fish).parts != (fish,) or fish in ('.', '..'):
        raise DiagnosticError('Unexpected trace location in the sealed allowlist')
    try:
        with _regular_file(root / entry['file']) as stream:
            digest = file_digest(stream, 'sha256').hexdigest()
            if digest != entry['traces_sha256']:
                raise DiagnosticError(f'{fish}: trace SHA-256 mismatch')
            stream.seek(0)
            with h5py.File(stream, 'r') as handle:
                name = data['dataset']
                if not isinstance(handle.get(name, getlink=True), h5py.HardLink):
                    raise DiagnosticError(f'{fish}: traces must be an in-file hard link')
                ds = handle[name]
                if (not isinstance(ds, h5py.Dataset) or ds.is_virtual or ds.external
                        or ds.shape != tuple(entry['shape']) or ds.dtype != np.dtype(data['dtype'])):
                    raise DiagnosticError(f'{fish}: traces have the wrong layout, storage, shape or dtype')
                ledger.append({'event': 'trace_admitted', 'fish': fish, 'file': entry['file'],
                               'sha256': digest, 'shape': list(ds.shape), 'dtype': ds.dtype.name,
                               'panel_sha256': {role: entry[f'{role}_panel_sha256'] for role in ('context', 'probe')}})
                yield Trace(ds, fish, panels, info, ledger)
    except OSError as exc:
        raise DiagnosticError(f'{fish}: cannot open, verify, or decode the allowed trace ({type(exc).__name__})') from None
