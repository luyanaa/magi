from pathlib import Path
import sys

import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1] / "experiments" / "decoder_realization_round"
sys.path.insert(0, str(ROUND_DIR))
from d5_path_scoring import sampled_origin_scores


def test_frame_scores_pair_the_same_origin_after_subsampling():
    y = (np.arange(96, dtype=float) ** 2)[:, None]
    origins = np.arange(4, 84, 10)
    paths = np.stack([y[u + 1 : u + 7] for u in origins])[None, ...]
    scores = list(sampled_origin_scores(
        paths, y, origins,
        lambda samples, truth: {"mse": float(np.mean((samples - truth) ** 2))},
    ))
    assert scores == [{"mse": 0.0}] * 4
