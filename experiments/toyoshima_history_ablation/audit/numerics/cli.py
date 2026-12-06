"""Read-only CLI for the independent BH numerics reconciliation.

Modes
-----
reference only (no ``--result``):
    Recompute psi/eligibility/weights/BH fit/predictions/losses/strata from the
    frozen snapshot and report the lineage checks (B0-B3 inheritance, exact
    weights, donor membership, category support, inherited fit ranks).

reconcile (``--result PATH``):
    Additionally compare a producer result document against the reference with
    float64 absolute/relative tolerance 1e-10, exact comparison of ids,
    Fraction strings, memberships and inherited B0-B3 values.

Every invocation requires ``--phase``, ``--go`` and ``--expected-input-sha``.
The expected SHA is the SHA-256 of the input plan itself, which pins every
frozen input; the same pin therefore works for both smoke and full runs and
never needs editing between phases.  The observed producer-result SHA is
recorded in stdout/receipt instead of being required in advance.

``--receipt`` is create-only: an existing path is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.toyoshima_history_ablation.audit.numerics import compare as compare_module
from experiments.toyoshima_history_ablation.audit.numerics import inputs as inputs_module
from experiments.toyoshima_history_ablation.audit.numerics import reference as ref

SCHEMA = "toyoshima_history_ablation_numerics_receipt_v1"
MODULE_DIR = Path(__file__).resolve().parent
CODE_FILES = ("inputs.py", "reference.py", "compare.py", "cli.py")


def _code_hashes() -> dict:
    return {
        name: inputs_module.sha256_file(MODULE_DIR / name)
        for name in CODE_FILES
    }


def _runtime() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "thread_environment": {
            key: os.environ.get(key)
            for key in (
                "PYTHONDONTWRITEBYTECODE",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
    }


def _lineage_findings(lineage: dict) -> list[dict]:
    """Non-empty provenance/disagreement lists and non-zero deltas."""

    findings = []
    for key, value in lineage.items():
        if isinstance(value, list) and value:
            findings.append({"check": key, "count": len(value), "sample": value[:5]})
        elif isinstance(value, float) and value > ref.TOLERANCE:
            findings.append({"check": key, "value": value})
    return findings


def _document(args, pins, reference, comparison) -> dict:
    summary = ref.summarize(reference) if reference is not None else None
    findings = _lineage_findings(reference["lineage"]) if reference is not None else None
    if findings:
        status = "LINEAGE_MISMATCH"
    elif comparison is not None:
        status = comparison["status"]
    else:
        status = "INDEPENDENT_REFERENCE_ONLY"
    return {
        "schema": SCHEMA,
        "status": status,
        "phase": args.phase,
        "go": bool(args.go),
        "input_plan": {
            "path": str(args.input_plan),
            "expected_sha256": args.expected_input_sha,
            "observed_sha256": pins["input_plan"]["sha256"] if pins is not None else None,
        },
        "pinned_inputs": pins["pins"] if pins is not None else [],
        "result": pins["result"] if pins is not None else None,
        "code_sha256": _code_hashes(),
        "runtime": _runtime(),
        "reference_summary": summary,
        "lineage_findings": findings,
        "lineage": reference["lineage"] if reference is not None else None,
        "producer_comparison": comparison,
        "notes": [
            "state values restored from exact Fraction strings of the frozen snapshot",
            "no original .npy signal, calcium label, or movie file was read",
            "old state-sufficiency study and the new producer are read-only here",
            "inherited B0-B3 predictions/losses are compared as fixed observations, never refit",
            "BH is solved independently with source-only scaling, SVD rank and QR",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.toyoshima_history_ablation.audit.numerics.cli",
        description="Independent numeric reference/reconciliation for the BH ablation.",
    )
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    parser.add_argument("--go", action="store_true", help="explicit execution gate")
    parser.add_argument("--expected-input-sha", required=True, help="SHA-256 of the input plan")
    parser.add_argument("--input-plan", default=str(inputs_module.DEFAULT_INPUT_PLAN))
    parser.add_argument("--result", default=None, help="producer results/smoke_results JSON")
    parser.add_argument("--receipt", default=None, help="create-only receipt path")
    args = parser.parse_args(argv)

    if not args.go:
        print(json.dumps({"status": "REFUSED", "error": "--go is required"}, indent=2))
        return 2

    try:
        resolved = inputs_module.load_pinned_inputs(Path(args.input_plan), args.expected_input_sha)
    except inputs_module.InputError as exc:
        print(json.dumps({"status": "REFUSED", "error": str(exc)}, indent=2))
        return 2

    result_document = None
    result_sha = None
    if args.result:
        result_path = Path(args.result)
        try:
            result_sha = inputs_module.sha256_file(result_path)
            result_document = inputs_module.read_json(result_path)
        except inputs_module.InputError as exc:
            print(json.dumps({"status": "REFUSED", "error": str(exc)}, indent=2))
            return 2

    pins = {
        "pins": resolved.pins,
        "input_plan": {
            "path": str(args.input_plan),
            "sha256": inputs_module.sha256_file(Path(args.input_plan)),
        },
        "result": None if args.result is None else {"path": str(args.result), "sha256": result_sha},
    }

    try:
        snapshot = ref.Snapshot(resolved.snapshot_results, resolved.source_plan)
    except ref.ReferenceError as exc:
        print(json.dumps({"status": "REFUSED", "error": str(exc)}, indent=2))
        return 2

    reference = ref.build_reference(snapshot, args.phase)

    comparison = None
    if result_document is not None:
        comparison = compare_module.compare(result_document, reference, snapshot, args.phase)

    document = _document(args, pins, reference, comparison)

    exit_code = 0
    if comparison is not None and comparison["mismatch_count"]:
        exit_code = 1
    if document["lineage_findings"]:
        exit_code = 1

    if args.receipt:
        receipt_path = Path(args.receipt)
        if receipt_path.parent and not receipt_path.parent.exists():
            print(json.dumps({"status": "REFUSED", "error": f"receipt directory missing: {receipt_path.parent}"}, indent=2))
            return 2
        payload = dict(document)
        payload["command"] = [sys.executable] + list(sys.argv)
        payload["created_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            with receipt_path.open("x", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
        except FileExistsError:
            print(
                json.dumps(
                    {
                        "status": "REFUSED",
                        "error": f"receipt path already exists (create-only): {receipt_path}",
                    },
                    indent=2,
                )
            )
            return 2

    print(json.dumps(document, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
