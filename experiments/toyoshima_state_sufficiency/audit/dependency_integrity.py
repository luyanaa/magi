"""Integrity-only checks for pinned metadata and data dependency files.

This module hashes raw file bytes and never decodes NumPy arrays or computes
features. Hashing a .npy file is byte-integrity verification only; it is not a
signal extraction path and must not be used to infer numeric values.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass(frozen=True)
class DependencyExpectation:
    path: str
    sha256: str
    roles: tuple[str, ...]


@dataclass(frozen=True)
class DependencyResult:
    path: str
    expected_sha256: str
    observed_sha256: str | None
    roles: tuple[str, ...]
    exists: bool
    matches: bool


@dataclass(frozen=True)
class IntegrityReport:
    method: str
    checked_files: int
    missing_files: tuple[str, ...]
    mismatched_files: tuple[str, ...]
    results: tuple[DependencyResult, ...]

    @property
    def passed(self) -> bool:
        return not self.missing_files and not self.mismatched_files

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "checked_files": self.checked_files,
            "passed": self.passed,
            "missing_files": list(self.missing_files),
            "mismatched_files": list(self.mismatched_files),
            "results": [asdict(result) for result in self.results],
        }


def _add_declared(
    declarations: dict[str, tuple[str, set[str]]],
    path: Any,
    digest: Any,
    role: str,
) -> None:
    if not isinstance(path, str) or not path:
        raise ValueError(f"dependency path missing for {role}")
    if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
        raise ValueError(f"invalid SHA-256 for {role}: {digest!r}")
    normalized = str(Path(path))
    lower_digest = digest.lower()
    prior = declarations.get(normalized)
    if prior is not None and prior[0] != lower_digest:
        raise ValueError(f"conflicting SHA-256 declarations for {normalized}")
    if prior is None:
        declarations[normalized] = (lower_digest, {role})
    else:
        prior[1].add(role)


def collect_declared_dependencies(
    source_plan: Mapping[str, Any],
    protocol: Mapping[str, Any],
    *,
    expected_protocol_sha256: str | None = None,
) -> tuple[DependencyExpectation, ...]:
    """Collect every path/hash pair declared by the pinned plan and protocol."""
    declarations: dict[str, tuple[str, set[str]]] = {}
    for key, item in source_plan.get("dependencies", {}).items():
        _add_declared(declarations, item.get("path"), item.get("sha256"), f"source_plan.dependencies.{key}")
    for item in protocol.get("source_dependencies", []):
        _add_declared(declarations, item.get("path"), item.get("sha256"), f"protocol.source_dependencies.{item.get('role', 'unknown')}")
    for key, item in protocol.get("canonical_artifacts", {}).items():
        _add_declared(declarations, item.get("path"), item.get("sha256"), f"protocol.canonical_artifacts.{key}")
    for record in source_plan.get("records", []):
        sample_id = str(record.get("sample_id", "?"))
        for kind in ("signal", "labels"):
            item = record.get(kind, {})
            _add_declared(
                declarations,
                item.get("path"),
                item.get("sha256"),
                f"source_plan.records.{sample_id}.{kind}",
            )
    if expected_protocol_sha256 is not None:
        _add_declared(
            declarations,
            "experiments/toyoshima_state_sufficiency/protocol.json",
            expected_protocol_sha256,
            "caller.expected_protocol_sha256",
        )
    return tuple(
        DependencyExpectation(path=path, sha256=digest, roles=tuple(sorted(roles)))
        for path, (digest, roles) in sorted(declarations.items())
    )


def _resolve(path: str, repository_root: Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = repository_root / candidate
    return candidate.resolve()


def _sha256_raw(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_declared_dependencies(
    dependencies: Iterable[DependencyExpectation],
    repository_root: str | Path,
) -> IntegrityReport:
    """Check existence and SHA-256 of declared files using raw bytes only."""
    root = Path(repository_root).resolve()
    results: list[DependencyResult] = []
    missing: list[str] = []
    mismatched: list[str] = []
    for dependency in dependencies:
        path = _resolve(dependency.path, root)
        exists = path.is_file()
        observed = _sha256_raw(path) if exists else None
        matches = observed == dependency.sha256.lower()
        if not exists:
            missing.append(dependency.path)
        elif not matches:
            mismatched.append(dependency.path)
        results.append(
            DependencyResult(
                path=dependency.path,
                expected_sha256=dependency.sha256.lower(),
                observed_sha256=observed,
                roles=dependency.roles,
                exists=exists,
                matches=matches,
            )
        )
    return IntegrityReport(
        method="raw-byte SHA-256 only; no array decoding or feature extraction",
        checked_files=len(results),
        missing_files=tuple(sorted(missing)),
        mismatched_files=tuple(sorted(mismatched)),
        results=tuple(results),
    )


def verify_pinned_inputs(
    source_plan_path: str | Path,
    protocol_path: str | Path,
    *,
    expected_protocol_sha256: str | None = None,
) -> IntegrityReport:
    """Load metadata JSON and verify all pinned dependency paths/hashes.

    Relative dependency paths are resolved from the repository root, which is
    inferred from ``experiments/toyoshima_state_sufficiency/source_plan.json``.
    """
    plan_path = Path(source_plan_path).resolve()
    proto_path = Path(protocol_path).resolve()
    with plan_path.open("r", encoding="utf-8") as stream:
        source_plan = json.load(stream)
    with proto_path.open("r", encoding="utf-8") as stream:
        protocol = json.load(stream)
    if plan_path.name != "source_plan.json" or plan_path.parent.name != "toyoshima_state_sufficiency":
        raise ValueError("source_plan_path must point to the canonical state-sufficiency source_plan.json")
    root = plan_path.parents[2]
    dependencies = collect_declared_dependencies(
        source_plan,
        protocol,
        expected_protocol_sha256=expected_protocol_sha256,
    )
    # Ensure the caller supplied protocol path is the one named by the contract.
    declared_proto = Path("experiments/toyoshima_state_sufficiency/protocol.json")
    if _resolve(str(declared_proto), root) != proto_path:
        raise ValueError("protocol_path does not resolve to the canonical protocol.json")
    return verify_declared_dependencies(dependencies, root)
