"""B0 follow-up: donor response dispersion at identical physical lags.

This fit-only diagnostic uses the verified Toyoshima development cohort. It
neither reruns the transfer benchmark nor estimates between-animal biology.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
for directory in (REPO_ROOT, REPO_ROOT / "experiments" / "decoder_realization_round"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decoder import CausalHuberDecomposer, CausalPCAChart, MultiAnimalChartAtlas  # noqa: E402
from decoder.continuous_time_prior import (  # noqa: E402
    PhysicalClockMacroPrior,
    _fit_donor_var1_params,
    _fit_donor_var2_params,
    causal_resample_sequence,
    extract_hurwitz_generator,
)
from d7_1_2_toyoshima_transfer import _load_toyoshima_all_24  # noqa: E402

LAGS_S = (5, 10, 20)


def run_diagnostic() -> dict:
    recs = _load_toyoshima_all_24()
    views = []
    for rec in recs:
        start, stop = rec["full_split"][:2]
        y_fit = rec["y"][start:stop]
        chart = CausalPCAChart(dim=3).fit(y_fit)
        views.append((rec, chart.components_, chart.project(y_fit)))
    atlas = MultiAnimalChartAtlas(dim=3, n_gpa_iters=6).fit([
        {"V": loading, "labels": rec["labels"]} for rec, loading, _ in views
    ])
    by_animal: dict[str, list[dict[str, np.ndarray]]] = {}
    for rec, loading, native in views:
        rot = atlas.align_animal(loading, rec["labels"], mode="label_procrustes")["R"]
        pos = atlas.rotate_macro_sequence(native, rot)
        fast, slow = CausalHuberDecomposer().fit(pos, rec["cycle_frames"]).transform(pos)
        rate, H = rec["rate_hz"], rec["H_step"]
        donor = {"animal_id": rec["animal_id"], "rate_hz": rate, "H_step": H,
                 "z_x_fit": pos, "z_s_fit": fast, "z_o_fit": slow}
        F1, F2 = (PhysicalClockMacroPrior(arm)
                  .fit_from_aligned_trajectories([donor], H, rate).ct_params_["F_raw"]
                  for arm in ("B0-D1", "B0-D2"))
        dim = pos.shape[1]
        resampled = causal_resample_sequence(pos, rate, 4.0)
        a1, a2, _, _ = _fit_donor_var2_params(resampled, 20)
        companion = np.block([[a1, a2], [np.eye(dim), np.zeros((dim, dim))]])
        # A fixed initial velocity means z(t-H) changes by the same perturbation
        # as z(t) in the discrete companion. The CT lift holds v(t) fixed.
        var1, bias, cov = _fit_donor_var1_params(resampled, 20)
        F_matched, _, _, _ = extract_hurwitz_generator(var1, bias, cov, dt=5.0)
        response = {key: [] for key in ("B0-C", "B0-D1", "B0-D2",
                                        "4Hz_VAR1_before_projection", "4Hz_VAR1_after_projection")}
        for h in LAGS_S:
            response["B0-C"].append(np.linalg.matrix_power(companion, h // 5)[:dim, :].reshape(dim, 2, dim).sum(axis=1))
            response["B0-D1"].append(expm(h * F1))
            response["B0-D2"].append(expm(h * F2)[:dim, :dim])
            response["4Hz_VAR1_before_projection"].append(np.linalg.matrix_power(var1, h // 5))
            response["4Hz_VAR1_after_projection"].append(expm(h * F_matched))
        by_animal.setdefault(rec["animal_id"], []).append({k: np.stack(v) for k, v in response.items()})

    values = {}
    for name in response:
        matrices = np.stack([np.mean([r[name] for r in rows], axis=0) for rows in by_animal.values()])
        diff = matrices - matrices.mean(axis=0)
        values[name] = dict(zip(LAGS_S, np.mean(np.sum(diff ** 2, axis=(2, 3)), axis=0).tolist()))
    return {"schema": "magi_v2.b0_effective_transfer_dispersion.v1", "n_recordings": len(recs),
            "n_animals_equal_weight": len(by_animal), "lags_s": LAGS_S,
            "coordinates": "fit-only standardized, whitened 3D position chart with label-anchored atlas",
            "estimand": "mean squared Frobenius dispersion of position response holding velocity fixed",
            "no_exact_common_grid": ["B0-A", "B0-B"], "dispersion": values}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_diagnostic()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["dispersion"], indent=2), flush=True)


if __name__ == "__main__":
    main()
