"""D0 benchmark orchestrator: merge spontaneous and evoked tracks under one protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
for p in (REPO_ROOT, ROUND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from d0_spontaneous_world import SpontaneousWorldConfig, run as run_spontaneous

DEFAULT_OUT_PATH = ROUND_DIR / "d0_results.json"
SPONTANEOUS_PATH = ROUND_DIR / "d0_spontaneous_results.json"
EVOKED_PATH = ROUND_DIR / "d0_evoked_results.json"


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "magi_d.d0_benchmark.v2",
        "tracks": ["D0-spontaneous", "D0-evoked"],
        "spontaneous": SpontaneousWorldConfig().__dict__,
        "evoked": {"draws": 8, "T": 600, "models": ["H/off", "H/on"], "worlds": ["A", "B", "C", "D"]},
        "seed": 20261206,
    }
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"spec": spec, "protocol_sha256": hashlib.sha256(raw).hexdigest()}


def _gate_summary(spont: dict[str, Any], evoked: dict[str, Any] | None) -> dict[str, Any]:
    tr = spont["tau_recovery"]
    vd = spont["variance_decomposition"]
    cl = spont["autonomous_closure"]
    semi_err = cl.get("semigroup_rel_error_mean")
    gates = {
        "tau_median_rel_error_lt_20pct": bool(tr["passes_20pct"]),
        "variance_decomposition_monotone_all_three": bool(all(v["monotone"] for v in vd.values())),
        "variance_decomposition_cross_invariance": bool(all(v.get("cross_invariant", False) for v in vd.values())),
        "closure_acf_le_1.5x_oracle": bool(cl["rollout_persist_acf_mse"] <= 1.5 * max(cl["oracle_acf_mse"], 1e-12)),
        "closure_corr_le_1.5x_oracle": bool(cl["rollout_persist_corr_mse"] <= 1.5 * max(cl["oracle_corr_mse"], 1e-12)),
        "closure_var_drift_in_0.5_2.0": bool(0.5 <= cl["var_drift_ratio_persist"] <= 2.0),
        "closure_semigroup_err_lt_10pct": bool(semi_err is not None and semi_err < 0.10),
    }
    if evoked is not None:
        coupling = evoked.get("coupling", {})
        tc = coupling.get("target_contrast") or {}
        acf_h = evoked.get("acf_hierarchy", {})
        ep_conv = evoked.get("epistemic_variance_convergence", {})
        c_vars = list((ep_conv.get("C") or {}).values())
        d_vars = list((ep_conv.get("D") or {}).values())
        gates.update(
            {
                "evoked_delta_acf_covers_50pct_vy_gap": bool((acf_h.get("delta_acf_over_vy_gap") or 0.0) >= 0.50),
                "evoked_intact_kernel_corr_gt_0.5": bool((coupling.get("intact_kernel_corr") or 0.0) > 0.5),
                "evoked_channel_permuted_corr_lt_0.2x_intact": bool(
                    (coupling.get("channel_permuted_kernel_corr") or 1.0)
                    <= 0.2 * (coupling.get("intact_kernel_corr") or 1.0)
                ),
                "evoked_shuffled_target_corr_lt_0.2x_intact": bool(
                    (coupling.get("shuffled_target_kernel_corr") or 1.0)
                    <= 0.2 * (coupling.get("intact_kernel_corr") or 1.0)
                ),
                "evoked_target_contrast_gt_1": bool((tc.get("intact_target_over_off") or 0.0) > 1.0),
                "evoked_epistemic_var_nondegenerate": bool(
                    c_vars and d_vars and max(c_vars[-1], d_vars[-1]) > 1e-4 and c_vars[-1] > 1e-4 and d_vars[-1] > 1e-4
                ),
                "evoked_finite": bool(evoked.get("finite", False)),
            }
        )
    return gates


def run(output_path: Path = DEFAULT_OUT_PATH, force_spontaneous: bool = False) -> dict[str, Any]:
    proto = frozen_protocol_descriptor()
    if force_spontaneous or not SPONTANEOUS_PATH.is_file():
        spont = run_spontaneous(SpontaneousWorldConfig(), seed=int(proto["spec"]["seed"]))
        SPONTANEOUS_PATH.write_text(json.dumps(spont, indent=2), encoding="utf-8")
    else:
        spont = json.loads(SPONTANEOUS_PATH.read_text(encoding="utf-8"))
    evoked = json.loads(EVOKED_PATH.read_text(encoding="utf-8")) if EVOKED_PATH.is_file() else None
    payload = {
        "schema": "magi_d.d0_results.v1",
        "protocol": proto,
        "spontaneous": spont,
        "evoked": evoked,
        "gates": _gate_summary(spont, evoked),
    }
    output_path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge D0-spontaneous and D0-evoked results.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--force-spontaneous", action="store_true")
    args = parser.parse_args()
    res = run(args.output, force_spontaneous=args.force_spontaneous)
    print(json.dumps(res["gates"], indent=1))


if __name__ == "__main__":
    main()
