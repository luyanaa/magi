"""Create-only CLI for the toyoshima history-ablation study."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from experiments.toyoshima_history_ablation import history_core as core

ROOT = core.ROOT
INPUT_PLAN_REL = core.INPUT_PLAN_REL
INPUT_PLAN_SHA256 = "efbc16d52e06fd3feddbdb4b6a30f160ddd4daf29af184e8c567ab7c1c5053d1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    args = parser.parse_args(argv)
    manifest = core.resolve_path(INPUT_PLAN_REL)
    actual = core.sha256_file(manifest)
    if actual != INPUT_PLAN_SHA256:
        raise core.PinError(f"input_plan SHA mismatch: {actual} != {INPUT_PLAN_SHA256}")
    if args.phase == "smoke":
        result_path = manifest.parent / "smoke_results.json"
        receipt_path = manifest.parent / "smoke_receipt.json"
    else:
        result_path = manifest.parent / "results.json"
        receipt_path = manifest.parent / "run_receipt.json"
    payload = core.run_pipeline(manifest, result_path, receipt_path, args.phase, root=ROOT)
    summary = {
        "phase": args.phase,
        "result": str(result_path),
        "receipt": str(receipt_path),
        "row_counts": payload["receipt"]["row_counts"],
        "output_sha256": payload["receipt"]["output_sha256"],
        "code_pin_checks": payload["receipt"]["code_pin_checks"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
