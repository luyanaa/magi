"""Independent Gate2 audit CLI; invoke only as a package module with ``-m``."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

from experiments.toyoshima_state_sufficiency.audit.independent_adapter import (
    PreExtractionError,
    audit_metadata_inputs,
    run_independent_reference,
)
from experiments.toyoshima_state_sufficiency.audit.result_comparison import (
    ResultMismatch,
    compare_producer_result,
)

_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")


def _load_result(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreExtractionError(f"cannot read producer result {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PreExtractionError("producer result must be a JSON object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_create_only(path: Path, payload: dict[str, Any]) -> None:
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
    except FileExistsError as exc:
        raise PreExtractionError(f"create-only audit receipt already exists: {path}") from exc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independent read-only metadata preflight or explicitly GO-gated result audit"
    )
    parser.add_argument("--root", type=Path, help="repository root (default: inferred from this module)")
    parser.add_argument("--metadata-only", action="store_true", help="hash dependencies, verify NPY headers and literal labels; never load signal values")
    parser.add_argument("--phase", choices=("smoke", "full"), help="audit an already-produced phase result")
    parser.add_argument("--go", action="store_true", help="explicit Main authorization to load the configured float32 arrays")
    parser.add_argument("--result", type=Path, help="producer smoke_results.json or results.json")
    parser.add_argument("--expected-input-sha", help="SHA-256 of Main's metadata run_receipt.json; required for result audit")
    parser.add_argument("--receipt", type=Path, help="optional create-only JSON audit receipt; never overwritten")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    metadata_mode = args.metadata_only
    result_mode = args.phase is not None
    if metadata_mode == result_mode:
        parser.error("choose exactly one of --metadata-only or --phase smoke/full")
    if metadata_mode and (args.go or args.result is not None or args.expected_input_sha is not None):
        parser.error("--metadata-only cannot be combined with --go, --result, or --expected-input-sha")
    if result_mode and (not args.go or args.result is None or args.expected_input_sha is None):
        parser.error("--phase smoke/full requires --go, --result, and --expected-input-sha")
    if args.expected_input_sha is not None and not _SHA256.fullmatch(args.expected_input_sha):
        parser.error("--expected-input-sha must be a 64-character SHA-256 hex digest")

    try:
        bundle = audit_metadata_inputs(args.root)
        if metadata_mode:
            report: dict[str, Any] = {
                "status": "METADATA_ONLY_AUDIT_PASS",
                "metadata": bundle.metadata_receipt(),
            }
        else:
            result_path = args.result
            if not result_path.is_absolute():
                result_path = bundle.root / result_path
            producer_result = _load_result(result_path)
            reference = run_independent_reference(bundle, reviewed_go=True)
            comparison = compare_producer_result(
                reference,
                producer_result,
                bundle,
                args.phase,
                expected_input_sha=args.expected_input_sha,
            )
            report = {
                "status": comparison.status,
                "metadata": bundle.metadata_receipt(),
                "producer_result": {
                    "path": result_path.as_posix(),
                    "sha256": _sha256(result_path),
                },
                "comparison": comparison.as_dict(),
            }
        if args.receipt is not None:
            receipt_path = args.receipt
            if not receipt_path.is_absolute():
                receipt_path = bundle.root / receipt_path
            _write_create_only(receipt_path, report)
            report["audit_receipt"] = receipt_path.as_posix()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except (PreExtractionError, ResultMismatch, OSError, ValueError) as exc:
        print(f"independent audit failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
