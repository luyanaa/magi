"""Create-only CLI for the fixed current-quadratic (BQ) study.

The CLI reads only the frozen real input manifest. Synthetic runs use the core
pipeline with explicit temporary paths and are never routed through this CLI.
"""

from __future__ import annotations

import argparse
import json

from experiments.toyoshima_current_quadratic.current_quadratic_core import (
    MANIFEST_REL,
    PipelineError,
    ROOT,
    run_pipeline,
)
from experiments.toyoshima_history_ablation.history_core import read_json, sha256_file

PINS_REL = "experiments/toyoshima_current_quadratic/code_pins.json"
PROTOCOL_REL = "experiments/toyoshima_current_quadratic/protocol.json"
EXPECTED_MANIFEST_SHA = "54dd07426b86a31b7cbaf826bfff8ee2f9c8159373a14bb4657ab588983e85e1"
EXPECTED_PROTOCOL_SHA = "6eaf0f19b9c99af301f329d967100bdc8782d1497cfcab357bfb130bb85c69c1"


def verify_frozen_contract() -> None:
    for relative, expected in ((MANIFEST_REL, EXPECTED_MANIFEST_SHA), (PROTOCOL_REL, EXPECTED_PROTOCOL_SHA)):
        actual = sha256_file(ROOT / relative)
        if actual != expected:
            raise PipelineError(f"frozen contract SHA mismatch for {relative}: {actual} != {expected}")


def verify_code_pins() -> dict[str, str]:
    pins = read_json(ROOT / PINS_REL)
    files = pins.get("files")
    if not isinstance(files, dict) or not files:
        raise PipelineError("code_pins.json has no files")
    checked: dict[str, str] = {}
    for relative, expected in files.items():
        target = ROOT / relative
        actual = sha256_file(target)
        if actual != str(expected):
            raise PipelineError(f"code SHA mismatch for {relative}: {actual} != {expected}")
        checked[str(relative)] = actual
    checked[f"sha256:{PINS_REL}"] = sha256_file(ROOT / PINS_REL)
    return checked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="toyoshima-current-quadratic")
    parser.add_argument("--phase", required=True, choices=("smoke", "full"))
    args = parser.parse_args(argv)
    verify_frozen_contract()
    verify_code_pins()
    summary = run_pipeline(ROOT / MANIFEST_REL, args.phase)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
