"""Read-only loading of the frozen input pins for the BH ablation numerics audit.

The audit consumes only the artifacts named by the new study's ``input_plan.json``
(which itself pins the frozen state-sufficiency snapshot and its source plan).
Every declared SHA-256 is verified before the JSON is parsed.  No producer module
and no old-study numerics module is imported.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_INPUT_PLAN = REPO_ROOT / "experiments/toyoshima_history_ablation/input_plan.json"

ROLE_SNAPSHOT = "authoritative_frozen_result_snapshot"
ROLE_SOURCE_PLAN = "canonical_metadata_source_plan"


class InputError(RuntimeError):
    """Raised when a frozen input is missing, unparsable, or fails its pin."""


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def read_json(path: Path) -> dict:
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError as exc:
        raise InputError(f"missing input file: {path}") from exc
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputError(f"unparsable JSON input: {path}: {exc}") from exc


def resolve_path(text: str) -> Path:
    path = Path(text)
    return path if path.is_absolute() else REPO_ROOT / path


class ResolvedInputs:
    """Verified frozen inputs plus the observed pin table."""

    def __init__(self, input_plan: dict, input_plan_path: Path, pins: list[dict], documents: dict):
        self.input_plan = input_plan
        self.input_plan_path = input_plan_path
        self.pins = pins
        self.documents = documents

    @property
    def snapshot_results(self) -> dict:
        return self.documents[ROLE_SNAPSHOT]

    @property
    def source_plan(self) -> dict:
        return self.documents[ROLE_SOURCE_PLAN]


def load_pinned_inputs(input_plan_path: Path, expected_input_plan_sha: str) -> ResolvedInputs:
    """Verify the input plan pin, then every pin the plan declares."""

    input_plan_path = Path(input_plan_path)
    observed_plan_sha = sha256_file(input_plan_path)
    if observed_plan_sha != expected_input_plan_sha:
        raise InputError(
            f"input plan SHA mismatch: expected {expected_input_plan_sha}, observed {observed_plan_sha}"
        )
    plan = read_json(input_plan_path)

    pins: list[dict] = []
    documents: dict = {}
    for entry in plan.get("frozen_inputs", []):
        role = entry.get("role")
        raw_path = entry.get("path")
        if not role or not raw_path:
            raise InputError(f"malformed frozen_inputs entry: {entry!r}")
        path = resolve_path(raw_path)
        if not path.exists():
            raise InputError(f"pinned input missing for role {role}: {path}")
        observed = sha256_file(path)
        declared = entry.get("sha256")
        if declared is not None and observed != declared:
            raise InputError(
                f"pinned input SHA mismatch for role {role}: declared {declared}, observed {observed}"
            )
        pins.append({"role": role, "path": raw_path, "sha256": observed})
        if role in (ROLE_SNAPSHOT, ROLE_SOURCE_PLAN):
            documents[role] = read_json(path)

    for role in (ROLE_SNAPSHOT, ROLE_SOURCE_PLAN):
        if role not in documents:
            raise InputError(f"input plan does not pin required role {role}")

    return ResolvedInputs(plan, input_plan_path, pins, documents)
