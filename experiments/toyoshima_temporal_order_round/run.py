"""CLI for Cards 1, 2, and 3 of the toyoshima temporal-order round."""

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
sys.dont_write_bytecode = True

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.toyoshima_predictive_state_round import core, run as old_run
from experiments.toyoshima_temporal_order_round import card1, card2, card3

HERE = Path(__file__).resolve().parent
RESULTS_NAME = {
    ("card1", "smoke"): "card1_smoke_results.json",
    ("card1", "full"): "card1_results.json",
    ("card2", "smoke"): "card2_smoke_results.json",
    ("card2", "full"): "card2_results.json",
    ("card3", "smoke"): "card3_smoke_results.json",
    ("card3", "full"): "card3_results.json",
}
RECEIPT_NAME = {
    ("card1", "smoke"): "card1_smoke_receipt.json",
    ("card1", "full"): "card1_receipt.json",
    ("card2", "smoke"): "card2_smoke_receipt.json",
    ("card2", "full"): "card2_receipt.json",
    ("card3", "smoke"): "card3_smoke_receipt.json",
    ("card3", "full"): "card3_receipt.json",
}


def nested_pins(protocol: dict[str, Any]) -> dict[str, str]:
    prior = card1.read_json(core.project_path(str(protocol["pinned_inputs"]["prior_protocol"]["path"])))
    return core.verify_protocol_pins(prior)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Toyoshima temporal-order round Card 1/2/3 CLI")
    parser.add_argument("card", choices=("card1", "card2", "card3"))
    parser.add_argument("--phase", choices=("smoke", "full"), default="full")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    try:
        context = card1.load_context()
        if args.card == "card1":
            result, meta = card1.run_card1(args.phase, context)
            note = "full Card 1 execution"
        elif args.card == "card2":
            result, meta = card2.run_card2(args.phase, context)
            note = "full Card 2 execution"
        else:
            result, meta = card3.run_card3(args.phase, context)
            note = "full Card 3 execution"
        results_path = HERE / RESULTS_NAME[(args.card, args.phase)]
        results_sha = old_run.write_create_only(results_path, result, overwrite=args.overwrite)
        finished = time.perf_counter()
        receipt = {
            "schema": f"toyoshima_temporal_order_round_{args.card}_receipt_v1",
            "card": args.card,
            "phase": args.phase,
            "argv": list(sys.argv if argv is None else argv),
            "status": "success",
            "exit_status": 0,
            "started_utc": started_utc,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": float(finished - started),
            "output": str(results_path.relative_to(card1.ROOT)),
            "output_sha256": results_sha,
            "protocol_sha256": card1.PROTOCOL_SHA256,
            "design_sha256": card1.DESIGN_SHA256,
            "new_protocol_pins": core.verify_protocol_pins(context.protocol),
            "prior_protocol_nested_pins": nested_pins(context.protocol),
            "runtime": old_run.runtime_info(),
            "coverage": result["summary"]["coverage"],
            "status_counts": result["summary"]["coverage"]["status_counts"],
            "lambda_counts": result["summary"]["lambda_counts"],
            "metrics": result["summary"]["metrics"],
            "checks": result["summary"]["checks"],
            "smoke_target_animals": list(card1.SMOKE_ANIMALS) if args.phase == "smoke" else None,
            "note": "smoke phase is implementation wiring/serialization only and is not a scientific result" if args.phase == "smoke" else note,
        }
        receipt_path = HERE / RECEIPT_NAME[(args.card, args.phase)]
        old_run.write_create_only(receipt_path, receipt, overwrite=args.overwrite)
        print(json.dumps({"status": "success", "phase": args.phase, "output": str(results_path), "output_sha256": results_sha, "coverage": result["summary"]["coverage"], "lambda_counts": result["summary"]["lambda_counts"], "metrics": result["summary"]["metrics"]}, ensure_ascii=False, indent=1))
        return 0
    except Exception as error:
        traceback.print_exc()
        print(f"{args.card} {args.phase} FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
