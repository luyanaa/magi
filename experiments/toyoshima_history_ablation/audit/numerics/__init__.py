"""Independent numeric re-derivation of the current+H (BH) ablation.

This module is the audit-side reference for
``experiments/toyoshima_history_ablation``.  It reads no producer code and no
original signal: everything is rebuilt from the frozen state-sufficiency
snapshot (exact ``Fraction`` strings for ``U_tilde``/``s2``, canonical episode
``block_refs``) plus the canonical ``source_plan.json`` metadata.

Pieces
------
``inputs``     pinned-input verification (input plan SHA -> snapshot/source plan).
``reference``  local state restoration, donor eligibility, exact weights, the
               source-sign category set K, weighted OLS by SVD rank test and QR solve,
               target predictions, weighted leverage, nested losses, the common
               complete-estimable domain and the 8 stratum summaries.
``compare``    field-by-field reconciliation of one producer result document
               against the reference (float tolerance 1e-10; exact comparison of
               ids, Fraction strings, memberships, statuses and inherited B0-B3).
``cli``        ``python -m experiments.toyoshima_history_ablation.audit.numerics.cli``
               with ``--phase smoke|full --go --expected-input-sha`` and the
               optional, create-only ``--receipt`` path.

Scope of authority: this package is an independent *reference* consumer.  The
producer's BH numbers are compared against it, never imported as expected
values; the inherited B0-B3 predictions/losses are reused exactly from the
snapshot and are never refit here.
"""

from __future__ import annotations

__all__ = ["inputs", "reference", "compare", "cli"]
