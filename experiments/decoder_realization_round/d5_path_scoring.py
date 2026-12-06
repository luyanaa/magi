"""Shared origin-aligned frame diagnostics for D5 paths."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping

import numpy as np


def sampled_origin_scores(
    paths: np.ndarray,
    y: np.ndarray,
    origins: np.ndarray,
    score: Callable[[np.ndarray, np.ndarray], Mapping[str, float]],
) -> Iterator[Mapping[str, float]]:
    """Score frame paths against their own observed continuation, never across origins."""
    _, count, frames, _ = paths.shape
    if count != len(origins):
        raise ValueError("The rollout origin axis must match origins")
    for index in range(0, count, max(1, count // 4)):
        u = int(origins[index])
        truth = y[u + 1 : u + frames + 1]
        if truth.shape != paths.shape[2:]:
            raise ValueError(f"Incomplete observed path at origin {u}")
        yield score(paths[:, index], truth)
