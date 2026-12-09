"""NL1 admission: NL0 hardening, plus one post-release full-phase probe read.

Differences from NL0: prediction targets reach origin+1 but generation truths
reach origin+55, so after target release each heldout phase's probe panel is
decoded once as a single full-phase slice.  One read per (phase, role) remains
the ledger discipline; embargo slices are never part of any phase interval.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .nl0_residual_diagnostics import DiagnosticError
from .nl0_zebrafish_io import Trace as NL0Trace, admit as _nl0_admit, validate_panels  # noqa: F401


class Trace(NL0Trace):
    def read_targets(self, phase: str) -> np.ndarray:
        raise DiagnosticError(f'{self.fish}: NL1 uses read_probe_phase after release, not NL0 origin reads')

    def read_probe_phase(self, phase: str) -> np.ndarray:
        if not self._targets_released or phase not in ('calibration', 'score'):
            raise DiagnosticError(f'{self.fish}: heldout probes are not yet released for scoring')
        lo, hi = self._info[phase + '_frames']
        return self._read(phase, 'probe', lo, hi)


@contextmanager
def admit(root: Path, data: dict, entry: dict, panels: dict, info: dict, ledger: list):
    with _nl0_admit(root, data, entry, panels, info, ledger) as base:
        trace = Trace(base._dataset, base.fish, base._panels, base._info, base._ledger)
        yield trace
