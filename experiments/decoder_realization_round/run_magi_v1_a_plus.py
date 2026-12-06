"""Run one A+ protocol into a new strict-JSON artifact with a pre-run source lock."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np
import scipy

ROUND = Path(__file__).resolve().parent
ROOT = ROUND.parents[1]
H6 = ROOT / "experiments" / "toyoshima_rollout_h6_round"
DEFAULT_SEEDS = {"synthetic": 20261207, "dev": 20261207, "toyoshima": 20261207,
                 "var-anchor": 20261206, "dfm-blackout": 20261206}


def _source_paths(scope: str) -> list[Path]:
    common = [Path(__file__).resolve(), *sorted((ROOT / "decoder").glob("*.py"))]
    modules = {
        "synthetic": ("a1_dual_gate",),
        "dev": ("a1_dual_gate", "d8_3_support_aware_selection", "d9_1_few_shot_digital_twin",
                "d5_1_2_baselines_and_calibration", "d5_path_scoring"),
        "toyoshima": ("a1_dual_gate", "a2_local_covariance", "d9_1_few_shot_digital_twin",
                      "d9_2_population_covariance_prior", "d7_1_2_toyoshima_transfer",
                      "d5_1_2_baselines_and_calibration", "d5_path_scoring"),
        "var-anchor": ("a2_var_anchor", "d5_1_2_baselines_and_calibration", "d5_3_integrated_magi_d",
                       "d5_path_scoring"),
        "dfm-blackout": ("a2_dfm_blackout", "d8_1_interruption_recovery"),
    }[scope]
    paths = common + [ROUND / f"{name}.py" for name in modules]
    if scope != "synthetic":
        paths.extend((
            ROUND / "d1_real_state_decoder_oracle.py", ROUND / "d2_orthogonal_coupled_residual.py",
            H6 / "h6_core.py", H6 / "h6_late_path_replication_card.py", H6 / "h6_c15_long_cohort_batch1_card.py",
            H6.parent / "toyoshima_state_kernel_b1_design" / "model_protocol.json",
        ))
    return sorted(set(paths))


def _lock(scope: str, seed: int) -> dict:
    spec = {
        "schema": "magi_d.a_plus_source_lock.v1", "scope": scope, "seed": seed,
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in _source_paths(scope)},
    }
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    return {**spec, "lock_sha256": hashlib.sha256(canonical).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=DEFAULT_SEEDS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")

    sys.path.insert(0, str(ROOT))
    seed = DEFAULT_SEEDS[args.scope]
    lock = _lock(args.scope, seed)
    print(f"[MAGI A+] {args.scope}: pre-run lock {lock['lock_sha256']}", flush=True)
    start = time.perf_counter()
    if args.scope in ("synthetic", "dev", "toyoshima"):
        import a1_dual_gate
        if args.scope == "synthetic":
            result = a1_dual_gate.synthetic_evidence()
        elif args.scope == "dev":
            result = a1_dual_gate.run_dev(seed)
        else:
            result = a1_dual_gate.run_toyoshima(seed)
    else:
        name = "a2_var_anchor" if args.scope == "var-anchor" else "a2_dfm_blackout"
        with tempfile.TemporaryDirectory(prefix="magi_a2_") as temp:
            result = importlib.import_module(name).run_benchmark(Path(temp) / "result.json", seed=seed)

    if _lock(args.scope, seed) != lock:
        raise RuntimeError("A locked source changed during execution; discard this run")
    content = json.dumps({**result, "lock": lock, "elapsed_s": time.perf_counter() - start},
                         ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(content + "\n")
    print(f"[MAGI A+] {args.scope}: saved {args.output}; gates={result.get('gates', {})}", flush=True)


if __name__ == "__main__":
    main()
