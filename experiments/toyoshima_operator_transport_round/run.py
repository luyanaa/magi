"""CLI for Card 1 of the toyoshima operator-transport round."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "PYTHONDONTWRITEBYTECODE"):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.toyoshima_predictive_state_round import core, run as old_run
from experiments.toyoshima_operator_transport_round import card1
from experiments.toyoshima_operator_transport_round import transport_core as tc

HERE = Path(__file__).resolve().parent
RESULTS_NAME = {("card1", "smoke"): "card1_smoke_results.json", ("card1", "full"): "card1_results.json"}
RECEIPT_NAME = {("card1", "smoke"): "card1_smoke_receipt.json", ("card1", "full"): "card1_receipt.json"}
CODE_RELS = (
    "experiments/toyoshima_operator_transport_round/transport_core.py",
    "experiments/toyoshima_operator_transport_round/card1.py",
    "experiments/toyoshima_operator_transport_round/run.py",
)


def code_pins() -> dict[str, str]:
    return {relative: tc.sha256_file(tc.ROOT / relative) for relative in CODE_RELS}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Toyoshima operator-transport round Card 1 CLI")
    parser.add_argument("card", choices=("card1",))
    parser.add_argument("--phase", choices=("smoke", "full"), default="full")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    try:
        context = tc.load_context()
        result = card1.run_card1(args.phase, context)
        results_path = HERE / RESULTS_NAME[(args.card, args.phase)]
        results_sha = old_run.write_create_only(results_path, result, overwrite=args.overwrite)
        finished = time.perf_counter()
        receipt = {
            "schema": "toyoshima_operator_transport_round_card1_receipt_v1",
            "card": args.card,
            "phase": args.phase,
            "argv": list(sys.argv if argv is None else argv),
            "status": "success",
            "exit_status": 0,
            "started_utc": started_utc,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": float(finished - started),
            "output": str(results_path.relative_to(tc.ROOT)),
            "output_sha256": results_sha,
            "protocol_sha256": tc.PROTOCOL_SHA256,
            "design_sha256": tc.DESIGN_SHA256,
            "preflight_sha256": tc.PREFLIGHT_SHA256,
            "preflight_script_sha256": tc.PREFLIGHT_SCRIPT_SHA256,
            "new_protocol_pins": core.verify_protocol_pins(context.protocol),
            "design_source_pin": context.protocol["design_sources"]["frozen_design"],
            "code_pins": code_pins(),
            "runtime": old_run.runtime_info(),
            "coverage": result["summary"]["coverage"],
            "status_counts": result["summary"]["status_counts"],
            "lambda_counts": result["summary"]["lambda_counts"],
            "metrics": result["summary"]["metrics"],
            "checks": result["summary"]["checks"],
            "smoke_target_animals": list(tc.SMOKE_ANIMALS) if args.phase == "smoke" else None,
            "note": "smoke phase is implementation/status/serialization only and is not a scientific result" if args.phase == "smoke" else "Card 1 full execution",
        }
        receipt_path = HERE / RECEIPT_NAME[(args.card, args.phase)]
        old_run.write_create_only(receipt_path, receipt, overwrite=args.overwrite)
        print(
            json.dumps(
                {
                    "status": "success",
                    "card": args.card,
                    "phase": args.phase,
                    "exit_status": 0,
                    "output": str(results_path),
                    "output_sha256": results_sha,
                    "receipt": str(receipt_path),
                    "coverage": result["summary"]["coverage"],
                    "lambda_counts": result["summary"]["lambda_counts"],
                    "metrics": result["summary"]["metrics"],
                    "checks": result["summary"]["checks"],
                },
                ensure_ascii=False,
                indent=1,
            )
        )
        return 0
    except Exception as error:
        traceback.print_exc()
        print(f"{args.card} {args.phase} FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
