"""Evidence storage only: there is deliberately no unified experiment runner."""
from __future__ import annotations

import hashlib
import json
import platform
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_registration(card_id: str, round_number: int) -> dict:
    if card_id not in {"C01", "C02", "C03", "C04", "C05", "C06"}:
        raise ValueError("unknown card")
    if round_number not in (1, 2, 3):
        raise ValueError("at most three experiment rounds are authorized")
    path = BASE / "cards" / f"{card_id}.round{round_number}.json"
    registration = json.loads(path.read_text(encoding="utf-8"))
    if registration["card_id"] != card_id or registration["round"] != round_number:
        raise ValueError("registration/card mismatch")
    return registration


def save_experiment(card_id: str, round_number: int, report: dict,
                    arrays: dict[str, np.ndarray], *, source: str) -> None:
    registration = load_registration(card_id, round_number)
    destination = BASE / "artifacts" / card_id / f"round{round_number}"
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite experiment evidence: {destination}")
    source_path = Path(source).resolve()
    registration_path = BASE / "cards" / f"{card_id}.round{round_number}.json"
    clarification_path = BASE / "cards" / "ROUND1_CLARIFICATIONS.md"
    json.dumps(report, allow_nan=False)
    for key, value in arrays.items():
        if np.asarray(value).dtype.hasobject:
            raise TypeError(f"object arrays are forbidden: {key}")
    destination.mkdir(parents=True)
    np.savez(destination / "arrays.npz", **arrays)
    report = dict(report)
    report["provenance"] = {
        "card_id": card_id,
        "round": round_number,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "registration_sha256": sha256_file(registration_path),
        "source_sha256": sha256_file(source_path),
        "io_sha256": sha256_file(Path(__file__)),
        "clarification_sha256": sha256_file(clarification_path),
        "arrays_sha256": sha256_file(destination / "arrays.npz"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "command": shlex.join([".venv/bin/python",
                               str(source_path.relative_to(ROOT)), *sys.argv[1:]]),
        "limits": "local CPU; no original benchmark/training; at most3 rounds",
        "registration": registration,
    }
    (destination / "registration.json").write_text(
        registration_path.read_text(encoding="utf-8"), encoding="utf-8")
    (destination / "source_snapshot.py").write_text(
        source_path.read_text(encoding="utf-8"), encoding="utf-8")
    (destination / "io_snapshot.py").write_text(
        Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    (destination / "clarifications.md").write_text(
        clarification_path.read_text(encoding="utf-8"), encoding="utf-8")
    (destination / "result.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({"card_id": card_id, "round": round_number,
                      "result": str((destination / "result.json").relative_to(ROOT)),
                      "metrics": report.get("metrics"),
                      "verdict": report.get("verdict")},
                     indent=2, sort_keys=True, allow_nan=False))


def read_experiment(card_id: str, round_number: int) -> tuple[dict, dict[str, np.ndarray]]:
    destination = BASE / "artifacts" / card_id / f"round{round_number}"
    report = json.loads((destination / "result.json").read_text(encoding="utf-8"))
    provenance = report["provenance"]
    if sha256_file(destination / "arrays.npz") != provenance["arrays_sha256"]:
        raise ValueError("saved arrays changed after execution")
    if sha256_file(destination / "registration.json") != provenance["registration_sha256"]:
        raise ValueError("saved registration changed after execution")
    current_registration = BASE / "cards" / f"{card_id}.round{round_number}.json"
    if sha256_file(current_registration) != provenance["registration_sha256"]:
        raise ValueError("active registration differs from the executed registration")
    if sha256_file(destination / "source_snapshot.py") != provenance["source_sha256"]:
        raise ValueError("saved source changed after execution")
    if sha256_file(destination / "io_snapshot.py") != provenance["io_sha256"]:
        raise ValueError("saved evidence helper changed after execution")
    if sha256_file(destination / "clarifications.md") != provenance["clarification_sha256"]:
        raise ValueError("saved pre-execution clarification changed")
    with np.load(destination / "arrays.npz", allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    return report, arrays
