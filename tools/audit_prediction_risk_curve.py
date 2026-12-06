#!/usr/bin/env python3
"""Analytic multi-step prediction-risk curve R_p(tau) of the surrogate.

Answers the question raised by the C5b prediction ratio: does the recursive
filter's advantage over the finite-past oracle at p = 512 (pred8 = 0.756)
follow from the *larger* information set?  For the data-calibrated Gaussian
surrogate we compute

    R_p(tau) = tr Cov(Z_{t+tau} | Z_{t-p+1:t})

analytically from the exact projected autocovariance (no Monte Carlo) for a
grid of past lengths p and horizons tau, and report the ratios
R_p(tau) / R_512(tau).  If R_256(8) / R_512(8) is close to the observed
0.756, the ratio is explained by history length alone; if not, the model is
using information beyond the p = 512 oracle (its filter state accumulates
the whole history).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from audit_innovations_realization import (  # noqa: E402
    _block_matrix, environment_var1_delay, finite_past_oracle,
    projected_autocovariance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--past-grid", type=int, nargs="+",
                        default=[128, 256, 384, 512])
    parser.add_argument("--horizons", type=int, nargs="+", default=[8, 21, 41])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    operator, stationary, projector, width, info = environment_var1_delay(args)
    components = projector.shape[1]
    total_lags = max(args.past_grid) + max(args.horizons) + 4
    autocovariance = projected_autocovariance(
        operator, stationary, projector, width, total_lags)

    risks: dict[str, dict[str, float]] = {}
    for past in args.past_grid:
        oracle = finite_past_oracle(autocovariance, past,
                                    [0] + list(args.horizons))
        conditional = oracle["conditional_covariance"]
        entry = {}
        for index, horizon in enumerate(args.horizons, start=1):
            block = conditional[index * components:(index + 1) * components,
                                index * components:(index + 1) * components]
            entry[str(horizon)] = float(np.trace(block))
        risks[str(past)] = entry

    reference_past = str(512 if 512 in args.past_grid else max(args.past_grid))
    ratios = {
        past: {horizon: (entry[horizon] / risks[reference_past][horizon]
                         if risks[reference_past][horizon] > 0 else None)
               for horizon in entry}
        for past, entry in risks.items()}

    output = {
        "schema": "surrogate_prediction_risk_curve_v1",
        "sample": info,
        "width": int(width),
        "horizons": [int(h) for h in args.horizons],
        "past_grid": [int(p) for p in args.past_grid],
        "risk_R_p_tau": risks,
        "ratio_to_p512": ratios,
        "observed_pred8_ratio": 0.756,
        "interpretation": "if ratio_to_p512['256']['8'] matches the observed "
                          "0.756 the advantage comes from history length; if "
                          "it is larger, the recursive filter uses more than "
                          "the p=512 oracle's information set",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, default=str))
    print(f"{'p':>6s} " + " ".join(f"R_p({h})" for h in args.horizons)
          + "   ratios vs p=512")
    for past, entry in risks.items():
        values = " ".join(f"{entry[str(h)]:10.5f}" for h in args.horizons)
        ratio = " ".join(f"{ratios[past][str(h)]:8.4f}"
                         if ratios[past][str(h)] is not None else "     nan"
                         for h in args.horizons)
        print(f"{past:>6s} {values}   {ratio}")
    print(f"\nobserved pred8 ratio in C5b: 0.756")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
