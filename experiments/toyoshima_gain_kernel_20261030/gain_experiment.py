"""Frozen, bounded real-data Toyoshima gain experiment runner.

Only reads the approved old frozen snapshots and writes beneath this new experiment
root. The old output/cache-generation APIs are intentionally not imported.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import sys
import tarfile
import shutil
from pathlib import Path
from typing import Any

import numpy as np

import pure_core as core

ROOT = Path(__file__).parent
OLD_DEFAULT = ROOT.parent / "toyoshima_control_20261029"
PROTOCOL_PATH = ROOT / "protocol.json"
INPUT_TAR = ROOT / "inputs_v2.tar"
INPUT_INDEX = ROOT / "input_archive_manifest_v2.json"
FREEZE_PATH = ROOT / "freeze_manifest_v2.json"
PREFIT_AUDIT_PATH = ROOT / "prefit_audit_v2.json"
PREFIT_REPAIR_PATH = ROOT / "prefit_repair_record.json"
SUPERSEDED_FREEZE = ROOT / "freeze_manifest.json"
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")
BYTECODE_ENV = "PYTHONDONTWRITEBYTECODE"
INPUT_ARM_NAMES = ("shared_input_only", "offset_only", "input_gain_primary",
                   "drift_nuisance_control", "phase_template_control",
                   "five_coefficient_flexibility_reference")
SECONDARY_ARM_NAMES = ("shared_AR_level", "offset_only", "input_block_gain")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def as_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): as_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return as_builtin(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def write_json(path: Path, value: Any) -> None:
    payload = json.dumps(as_builtin(value), ensure_ascii=False, sort_keys=True,
                         indent=2, allow_nan=False).encode("utf-8") + b"\n"
    path.write_bytes(payload)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def add_tar_bytes(tar: tarfile.TarFile, name: str, payload: bytes) -> dict:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    info.mtime = 0
    info.mode = 0o444
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    tar.addfile(info, io.BytesIO(payload))
    return {"path": name, "bytes": len(payload), "sha256": sha256_bytes(payload)}

def runtime_descriptor(require_threads: bool = True) -> dict:
    settings = {name: os.environ.get(name) for name in THREAD_ENV}
    bytecode_disabled = os.environ.get(BYTECODE_ENV) == "1"
    if require_threads and any(settings[name] != "1" for name in THREAD_ENV):
        raise RuntimeError(f"thread limits must all be 1; observed {settings}")
    if require_threads and not bytecode_disabled:
        raise RuntimeError(f"{BYTECODE_ENV} must be 1")
    return {
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
        "numpy_version": importlib.metadata.version("numpy"),
        "scipy_version": importlib.metadata.version("scipy"),
        "byteorder": sys.byteorder,
        "blas_thread_environment": settings,
        "python_bytecode_write_disabled": bytecode_disabled,
    }


def source_expectations(protocol: dict) -> dict[str, str]:
    boundary = protocol["source_boundary"]
    return {
        "source/dataset/manifest.json": boundary["previous_dataset_manifest_sha256"],
        "source/protocol.json": boundary["previous_protocol_sha256"],
        "source/analysis_core.py": boundary["previous_pure_core_sha256"],
        "source/training_cache/manifest.json": boundary["previous_training_cache_manifest_sha256"],
        "source/source_lineage_review.json": boundary["previous_source_lineage_sha256"],
    }


def bundle_payload(old_root: Path, relative: str, expected_sha: str,
                   bundle_manifest: dict) -> bytes:
    bundle_path = old_root / bundle_manifest["bundle_path"]
    if not bundle_path.is_file():
        raise FileNotFoundError(f"required loose member {relative} is absent and the frozen bundle is unavailable")
    if bundle_path.stat().st_size != int(bundle_manifest["bundle_size_bytes"]):
        raise ValueError("frozen bundle byte count mismatch")
    if sha256_file(bundle_path) != bundle_manifest["bundle_sha256"]:
        raise ValueError("frozen bundle SHA-256 mismatch")
    member_record = next((item for item in bundle_manifest["members"] if item["path"] == relative), None)
    if not member_record or member_record["sha256"] != expected_sha:
        raise ValueError(f"frozen bundle does not pin required member {relative}")
    with tarfile.open(bundle_path, "r:") as archive:
        member = archive.getmember(relative)
        if not member.isfile():
            raise ValueError(f"frozen bundle member is not a regular file: {relative}")
        handle = archive.extractfile(member)
        if handle is None:
            raise ValueError(f"cannot read frozen bundle member: {relative}")
        payload = handle.read()
    if len(payload) != int(member_record["size_bytes"]) or sha256_bytes(payload) != expected_sha:
        raise ValueError(f"frozen bundle member hash mismatch: {relative}")
    return payload


def verified_source_payload(old_root: Path, source_relative: str, archive_name: str,
                            expected_sha: str, bundle_manifest: dict | None) -> tuple[str, bytes]:
    path = old_root / source_relative
    if path.is_file():
        payload = path.read_bytes()
    else:
        if bundle_manifest is None:
            raise FileNotFoundError(f"required loose source is absent and no verified bundle manifest is available: {source_relative}")
        payload = bundle_payload(old_root, source_relative, expected_sha, bundle_manifest)
    actual = sha256_bytes(payload)
    if actual != expected_sha:
        raise ValueError(f"source hash mismatch for {source_relative}: {actual}")
    return archive_name, payload


def prepare_inputs(source_root: Path, output_tar: Path = INPUT_TAR,
                   output_index: Path = INPUT_INDEX) -> dict:
    if output_tar.exists() or output_index.exists():
        raise FileExistsError("input archive outputs already exist; completed/partial evidence is immutable")
    protocol = read_json(PROTOCOL_PATH)
    old_root = source_root
    expected = source_expectations(protocol)
    bundle_manifest = None
    bundle_bytes = None
    bundle_manifest_path = old_root / "frozen_evidence_bundle_manifest.json"

    def load_bundle_if_needed() -> dict | None:
        nonlocal bundle_manifest, bundle_bytes
        if bundle_manifest is not None:
            return bundle_manifest
        if not bundle_manifest_path.is_file():
            return None
        payload = bundle_manifest_path.read_bytes()
        if sha256_bytes(payload) != protocol["source_boundary"]["previous_frozen_bundle_manifest_sha256"]:
            raise ValueError("frozen bundle manifest hash mismatch")
        manifest = json.loads(payload)
        if manifest.get("bundle_sha256") != protocol["source_boundary"]["previous_frozen_bundle_archive_sha256"]:
            raise ValueError("frozen bundle archive hash differs from the approved prior snapshot")
        bundle_manifest, bundle_bytes = manifest, payload
        return bundle_manifest

    def fetch_source(relative: str, member: str, expected_sha: str) -> tuple[str, bytes]:
        if not (old_root / relative).is_file():
            load_bundle_if_needed()
        return verified_source_payload(old_root, relative, member, expected_sha, bundle_manifest)

    source_payloads: list[tuple[str, bytes]] = []
    fixed_sources = [
        ("dataset/manifest.json", "source/dataset/manifest.json"),
        ("protocol.json", "source/protocol.json"),
        ("analysis_core.py", "source/analysis_core.py"),
        ("training_cache/manifest.json", "source/training_cache/manifest.json"),
        ("source_lineage_review.json", "source/source_lineage_review.json"),
    ]
    for relative, member in fixed_sources:
        source_payloads.append(fetch_source(relative, member, expected[member]))
    dataset_manifest = json.loads(dict(source_payloads)["source/dataset/manifest.json"])
    training_cache_manifest = json.loads(dict(source_payloads)["source/training_cache/manifest.json"])
    if training_cache_manifest["core_sha256"] != protocol["source_boundary"]["previous_pure_core_sha256"]:
        raise ValueError("frozen training cache manifest core hash mismatch")
    if training_cache_manifest["protocol_sha256"] != protocol["source_boundary"]["previous_protocol_sha256"]:
        raise ValueError("frozen training cache manifest protocol hash mismatch")
    if len(training_cache_manifest["entries"]) != 24:
        raise ValueError("frozen training cache manifest does not list 24 records")
    if len(dataset_manifest["records"]) != 24:
        raise ValueError("frozen dataset manifest does not have the expected 24 records")
    cache_by_id = {item["sample_id"]: item for item in training_cache_manifest["entries"]}
    if set(cache_by_id) != {row["sample_id"] for row in dataset_manifest["records"]}:
        raise ValueError("training-cache manifest does not cover exactly the 24 dataset records")
    for row in dataset_manifest["records"]:
        source_relative = row["snapshot"]
        member = "source/" + source_relative
        source_payloads.append(fetch_source(source_relative, member, row["snapshot_sha256"]))
    for sample_id, item in sorted(cache_by_id.items(), key=lambda pair: int(pair[0])):
        source_relative = "training_cache/" + item["file"]
        member = "source/" + source_relative
        source_payloads.append(fetch_source(source_relative, member, item["sha256"]))
    if bundle_bytes is not None:
        source_payloads.append(("source/frozen_evidence_bundle_manifest.json", bundle_bytes))
    for member_name, path in (
            ("design/protocol.json", PROTOCOL_PATH),
            ("code/gain_experiment.py", ROOT / "gain_experiment.py"),
            ("code/pure_core.py", ROOT / "pure_core.py")):
        source_payloads.append((member_name, path.read_bytes()))

    for basis in protocol["literature_basis"]:
        for source in basis["source_files"]:
            path = ROOT / source["path"]
            if not path.is_file():
                raise FileNotFoundError(f"pinned literature source missing: {source['path']}")
            payload = path.read_bytes()
            if sha256_bytes(payload) != source["sha256"]:
                raise ValueError(f"pinned literature source hash mismatch: {source['path']}")
            source_payloads.append(("study/" + source["path"], payload))
    metadata_path = ROOT / "metadata_feasibility.json"
    metadata_payload = metadata_path.read_bytes()
    source_payloads.append(("design/metadata_feasibility.json", metadata_payload))
    repair_payload = PREFIT_REPAIR_PATH.read_bytes()
    json.loads(repair_payload)
    source_payloads.append(("design/prefit_repair_record.json", repair_payload))
    members = []
    names: set[str] = set()
    with tarfile.open(output_tar, "w:") as archive:
        for name, payload in source_payloads:
            if name in names:
                raise ValueError(f"duplicate input archive path: {name}")
            names.add(name)
            add_tar_bytes(archive, name, payload)
            members.append({"path": name, "bytes": len(payload), "sha256": sha256_bytes(payload)})
    manifest = {
        "schema": "toyoshima_gain_kernel_input_archive_v1",
        "source_kind": "Hash-verified frozen supplied data/cache plus pinned source documents; no raw CSV",
        "members": members,
        "archive_bytes": output_tar.stat().st_size,
        "archive_sha256": sha256_file(output_tar),
        "metadata_feasibility_sha256": sha256_bytes(metadata_payload),
        "source_manifest_record_count": len(dataset_manifest["records"]),
        "source_training_cache_record_count": len(cache_by_id),
        "source_manifest_roles": {
            "training_cache_manifest": "source/training_cache/manifest.json; pins donor sufficient-moment files actually used",
            "dataset_manifest": "source/dataset/manifest.json",
        },
        "fitting_source_contract": "source/training_cache/record_{sample_id}.npz; names, calibration_mean/scale, and mx_10/my_10/cov_10/cross_10/count_10; no within_record output NPZ is a fitting input",
    }
    write_json(output_index, manifest)
    return manifest


class InputArchive:
    def __init__(self, archive_path: Path = INPUT_TAR, index_path: Path = INPUT_INDEX,
                 verify_all: bool = True):
        self.archive_path = archive_path
        self.index = read_json(index_path)
        if sha256_file(archive_path) != self.index["archive_sha256"]:
            raise ValueError("input archive SHA-256 mismatch")
        if archive_path.stat().st_size != int(self.index["archive_bytes"]):
            raise ValueError("input archive byte count mismatch")
        self.tar = tarfile.open(archive_path, "r:")
        self.member_map = {member.name: member for member in self.tar.getmembers() if member.isfile()}
        expected = {item["path"]: item for item in self.index["members"]}
        if set(self.member_map) != set(expected):
            raise ValueError("input archive member set does not match index")
        self.expected = expected
        if verify_all:
            for name, item in expected.items():
                payload = self.read_member(name)
                if len(payload) != int(item["bytes"]) or sha256_bytes(payload) != item["sha256"]:
                    raise ValueError(f"input member hash mismatch: {name}")
        self.dataset = json.loads(self.read_member("source/dataset/manifest.json"))
        self.training_cache_manifest = json.loads(self.read_member("source/training_cache/manifest.json"))
        self.source_protocol = json.loads(self.read_member("source/protocol.json"))
        self.protocol = read_json(PROTOCOL_PATH)
        if sha256_bytes(self.read_member("design/protocol.json")) != sha256_file(PROTOCOL_PATH):
            raise ValueError("archived current protocol differs from the running protocol")
        if sha256_bytes(self.read_member("code/gain_experiment.py")) != sha256_file(ROOT / "gain_experiment.py"):
            raise ValueError("archived implementation differs from the running implementation")
        if sha256_bytes(self.read_member("code/pure_core.py")) != sha256_file(ROOT / "pure_core.py"):
            raise ValueError("archived pure core differs from the running pure core")
        self.cache_paths = {item["sample_id"]: "source/training_cache/" + item["file"]
                            for item in self.training_cache_manifest["entries"]}
        self.record_rows = {row["sample_id"]: row for row in self.dataset["records"]}
        self._cache_small: dict[str, dict] = {}

    def read_member(self, name: str) -> bytes:
        member = self.member_map.get(name)
        if member is None:
            raise KeyError(f"input archive has no member {name}")
        handle = self.tar.extractfile(member)
        if handle is None:
            raise ValueError(f"cannot read input archive member {name}")
        return handle.read()

    def cache(self, sample_id: str) -> dict:
        if sample_id in self._cache_small:
            return self._cache_small[sample_id]
        payload = self.read_member(self.cache_paths[sample_id])
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            required = ("names", "calibration_mean", "calibration_scale", "mx_10", "my_10",
                        "cov_10", "cross_10", "count_10")
            missing = [key for key in required if key not in archive.files]
            if missing:
                raise ValueError(f"h10 cache lacks required arrays: {sample_id} {missing}")
            result = {key: archive[key].copy() for key in required}
        self._cache_small[sample_id] = result
        return result

    def record_data(self, sample_id: str) -> dict:
        row = self.record_rows[sample_id]
        payload = self.read_member("source/" + row["snapshot"])
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            return {key: archive[key].copy() for key in archive.files}

    def close(self) -> None:
        self.tar.close()


def verify_protocol_and_freeze(allow_unfrozen: bool = False) -> tuple[dict, dict | None]:
    protocol = read_json(PROTOCOL_PATH)
    if protocol.get("status") != "FROZEN_EXPLORATORY_BEFORE_NEW_FITS":
        raise ValueError("protocol status is not frozen exploratory")
    if allow_unfrozen:
        return protocol, None
    freeze = read_json(FREEZE_PATH)
    expected = {
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "implementation_sha256": sha256_file(ROOT / "gain_experiment.py"),
        "pure_core_sha256": sha256_file(ROOT / "pure_core.py"),
        "runtime_descriptor_sha256": sha256_bytes(canonical_json(runtime_descriptor())),
        "input_archive_sha256": sha256_file(INPUT_TAR),
        "input_archive_index_sha256": sha256_file(INPUT_INDEX),
        "metadata_feasibility_sha256": sha256_file(ROOT / "metadata_feasibility.json"),
        "prefit_audit_sha256": sha256_file(PREFIT_AUDIT_PATH),
        "prefit_repair_record_sha256": sha256_file(PREFIT_REPAIR_PATH),
        "superseded_prefit_freeze_sha256": sha256_file(SUPERSEDED_FREEZE),
    }
    for key, value in expected.items():
        if freeze.get(key) != value:
            raise ValueError(f"freeze manifest mismatch for {key}")
    return protocol, freeze


def create_freeze() -> dict:
    if FREEZE_PATH.exists():
        raise FileExistsError("freeze manifest already exists; do not overwrite it")
    protocol = read_json(PROTOCOL_PATH)
    if protocol.get("status") != "FROZEN_EXPLORATORY_BEFORE_NEW_FITS":
        raise ValueError("approved protocol is not marked frozen")
    input_index = read_json(INPUT_INDEX)
    if sha256_file(INPUT_TAR) != input_index["archive_sha256"]:
        raise ValueError("cannot freeze an unverified input archive")
    if sha256_file(ROOT / "metadata_feasibility.json") != input_index["metadata_feasibility_sha256"]:
        raise ValueError("metadata feasibility changed after input archive creation")
    prefit_path = PREFIT_AUDIT_PATH
    if not prefit_path.is_file():
        raise FileNotFoundError("metadata-only prefit audit must be completed before freeze")
    prefit = read_json(prefit_path)
    if prefit.get("status") != "passed_metadata_only_no_response_arrays_or_fits":
        raise ValueError("prefit audit is not a passed metadata-only audit")
    repair_record = read_json(PREFIT_REPAIR_PATH)
    if repair_record.get("status") != "prefit_code_repair_no_neural_fit":
        raise ValueError("prefit repair record does not document a pre-neural-fit repair")
    verified_inputs = InputArchive()
    verified_inputs.close()
    runtime = runtime_descriptor()
    result = {
        "schema": "toyoshima_gain_kernel_freeze_v2",
        "state": "REFROZEN_BEFORE_ANY_NEW_NEURAL_FIT_AFTER_PREFIT_CODE_REPAIR",
        "frozen_before_any_new_neural_fit": True,
        "supersedes_prefit_freeze_path": "freeze_manifest.json",
        "superseded_prefit_freeze_sha256": sha256_file(SUPERSEDED_FREEZE),
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "implementation_sha256": sha256_file(ROOT / "gain_experiment.py"),
        "pure_core_sha256": sha256_file(ROOT / "pure_core.py"),
        "runtime_descriptor": runtime,
        "runtime_descriptor_sha256": sha256_bytes(canonical_json(runtime)),
        "input_archive_sha256": input_index["archive_sha256"],
        "input_archive_index_sha256": sha256_file(INPUT_INDEX),
        "metadata_feasibility_sha256": sha256_file(ROOT / "metadata_feasibility.json"),
        "prefit_audit_sha256": sha256_file(prefit_path),
        "prefit_repair_record_sha256": sha256_file(PREFIT_REPAIR_PATH),
        "literature_source_hashes": [
            {"doi": basis["doi"], "id": basis["id"],
             "files": basis["source_files"]} for basis in protocol["literature_basis"]
        ],
        "no_host_fingerprint": True,
    }
    write_json(FREEZE_PATH, result)
    return result




def selected_rows(input_data: InputArchive, scenario: str) -> list[dict]:
    if scenario == "primary20":
        ids = set(input_data.protocol["cohort"]["primary_sample_ids"])
    elif scenario == "row_clock_all24_far_only":
        ids = set(input_data.record_rows)
    else:
        raise ValueError(f"unknown scenario {scenario}")
    return [input_data.record_rows[sample] for sample in sorted(ids, key=int)]


def compute_windows(row: dict) -> dict:
    cycles = core.cycle_count(row)
    result = {"N": cycles}
    if cycles >= 10:
        result.update({
            "early_calibration": [core.cycle_boundary(row, 0), core.cycle_boundary(row, 2)],
            "guard_1": [core.cycle_boundary(row, 2), core.cycle_boundary(row, 3)],
            "near_assessment": [core.cycle_boundary(row, 3), core.cycle_boundary(row, 5)],
            "recent_calibration": [core.cycle_boundary(row, cycles - 5), core.cycle_boundary(row, cycles - 3)],
            "guard_2": [core.cycle_boundary(row, cycles - 3), core.cycle_boundary(row, cycles - 2)],
            "far_assessment": [core.cycle_boundary(row, cycles - 2), core.cycle_boundary(row, cycles)],
        })
    elif cycles >= 5:
        result.update({
            "early_calibration": [core.cycle_boundary(row, 0), core.cycle_boundary(row, 2)],
            "guard": [core.cycle_boundary(row, 2), core.cycle_boundary(row, 3)],
            "far_assessment": [core.cycle_boundary(row, cycles - 2), core.cycle_boundary(row, cycles)],
        })
    else:
        result["status"] = "insufficient_complete_cycles"
    return result


def expected_manifest_repeats(rows: list[dict]) -> dict:
    by_animal: dict[str, list[dict]] = {}
    for row in rows:
        by_animal.setdefault(row["animal"], []).append(row)
    repeated = {animal: sorted((row["sample_id"] for row in animal_rows), key=int)
                for animal, animal_rows in by_animal.items() if len(animal_rows) > 1}
    cross, within = [], []
    for animal, sample_ids in repeated.items():
        strata = {int(next(row["anesthesia"] for row in rows if row["sample_id"] == sample))
                  for sample in sample_ids}
        (within if len(strata) == 1 else cross).append(animal)
    return {"all_repeated_animal_records": repeated,
            "cross_stratum_repeated_animal_ids": sorted(cross, key=int),
            "within_stratum_repeated_animal_ids": sorted(within, key=int)}


def h10_source_window(row: dict) -> dict:
    cycles = core.cycle_count(row)
    train_cycles = int(np.floor(2.0 * cycles / 3.0))
    train_end = int(np.floor(row["first_frame"] + train_cycles * 2.0 * row["half_period_frames"]))
    target_start = int(np.floor(row["first_frame"])) + int(np.rint(20.0 * row["fps"])) + int(np.rint(10.0 * row["fps"]))
    return {"old_train_cycles": train_cycles, "train_end_exclusive": train_end,
            "h10_target_start_inclusive": target_start, "h10_target_end_exclusive": train_end,
            "h10_nominal_target_count": max(0, train_end - target_start)}


def grouped_donors(input_data: InputArchive, target_row: dict, scenario_rows: list[dict],
                   neuron: str, min_source: int = 140) -> tuple[dict | None, dict]:
    candidates: list[dict] = []
    by_animal: dict[str, list[dict]] = {}
    for source in scenario_rows:
        if int(source["anesthesia"]) != int(target_row["anesthesia"]):
            continue
        if source["animal"] == target_row["animal"]:
            continue
        cache = input_data.cache(source["sample_id"])
        labels = cache["names"].astype(str).tolist()
        source_window = h10_source_window(source)
        if neuron not in labels:
            candidates.append({"sample_id": source["sample_id"], "animal": source["animal"],
                               "anesthesia": int(source["anesthesia"]), "status": "channel_absent",
                               "count": 0, "source_window": source_window})
            continue
        item = core.moment(cache, labels.index(neuron), 10)
        count = 0 if item is None else int(item["count"])
        status = "used" if item is not None and count >= min_source else "below_source_minimum"
        candidates.append({"sample_id": source["sample_id"], "animal": source["animal"],
                           "anesthesia": int(source["anesthesia"]), "status": status,
                           "count": count, "source_window": source_window})
        if status == "used":
            by_animal.setdefault(source["animal"], []).append({"sample_id": source["sample_id"],
                                                                "moment": item, "count": count})
    animal_stats = []
    animal_detail = []
    for animal in sorted(by_animal, key=int):
        records = by_animal[animal]
        animal_stats.append(core.combine_moments([item["moment"] for item in records]))
        animal_detail.append({"animal": animal, "sample_ids": [item["sample_id"] for item in records],
                              "record_counts": [item["count"] for item in records],
                              "record_weighting": "equal records"})
    stats = core.combine_moments(animal_stats) if len(animal_stats) >= 3 else None
    detail = {"target_anesthesia": int(target_row["anesthesia"]),
              "candidate_records_same_anesthesia_only": True,
              "candidate_records": candidates, "donor_animals": animal_detail,
              "donor_animal_count": len(animal_stats),
              "used_source_record_ids": [candidate["sample_id"] for candidate in candidates
                                         if candidate["status"] == "used"],
              "target_animal_excluded_record_ids_all_strata": sorted(
                  [source["sample_id"] for source in input_data.dataset["records"]
                   if source["animal"] == target_row["animal"]], key=int),
              "distinct_donor_rule": "equal valid source records within animal, then equal animals",
              "status": "supported" if stats is not None else "fewer_than_3_donor_animals"}
    return stats, detail


def audit_repeat_weighting(input_data: InputArchive) -> dict:
    rows = selected_rows(input_data, "primary20")
    target = input_data.record_rows["1"]
    cache1, cache23, cache24 = (input_data.cache(sample_id) for sample_id in ("1", "23", "24"))
    names1 = cache1["names"].astype(str).tolist()
    names23, names24 = set(cache23["names"].astype(str)), set(cache24["names"].astype(str))
    common = set(names1) & names23 & names24
    candidates = [name for name in ("BAGL", "BAGR") if name in common]
    choice = None
    moments = None
    for name in candidates:
        c23, c24 = input_data.cache("23"), input_data.cache("24")
        m23 = core.moment(c23, c23["names"].astype(str).tolist().index(name), 10)
        m24 = core.moment(c24, c24["names"].astype(str).tolist().index(name), 10)
        if m23 is not None and m24 is not None and m23["count"] >= 140 and m24["count"] >= 140:
            choice, moments = name, (m23, m24)
            break
    repeat_label_presence = {}
    for label in ("ASEL", "ASER", "BAGL", "BAGR"):
        records = []
        for sample_id, cache, label_set in (("23", cache23, names23), ("24", cache24, names24)):
            if label in label_set:
                label_names = cache["names"].astype(str).tolist()
                item = core.moment(cache, label_names.index(label), 10)
                records.append({"sample_id": sample_id, "present": True,
                                "count_10": item["count"] if item is not None else None})
            else:
                records.append({"sample_id": sample_id, "present": False, "count_10": None})
        repeat_label_presence[label] = {
            "present_source_record_ids": [item["sample_id"] for item in records if item["present"]],
            "source_record_count": sum(item["present"] for item in records),
            "records": records,
        }
    if choice is None:
        return {"status": "no_shared_BAGL_BAGR_23_24_channel_meets_source_minimum",
                "sample1_anesthesia": target["anesthesia"],
                "repeat_source_presence_by_label": repeat_label_presence,
                "ASEL_ASER_source_presence_23_24": {
                    label: {"sample23_present": label in names23, "sample24_present": label in names24,
                            "used_for_repeat_weighting_proof": False}
                    for label in ("ASEL", "ASER")}}
    stats, detail = grouped_donors(input_data, target, rows, choice)
    ids23 = [sample_id for item in detail["donor_animals"] if item["animal"] == "23"
             for sample_id in item["sample_ids"]]
    if ids23 != ["23", "24"]:
        raise ValueError(f"sample 1 donor audit did not combine manifest repeats 23/24: {ids23}")
    repeat_mean = (moments[0]["mean_x"] + moments[1]["mean_x"]) / 2.0
    repeat_group = core.combine_moments([moments[0], moments[1]])
    if not np.allclose(repeat_group["mean_x"], repeat_mean, rtol=0.0, atol=1e-12):
        raise ValueError("23/24 equal-record moment combination failed")
    if stats is None:
        raise ValueError("sample 1 representative donor population unexpectedly unsupported")
    equal_animal_mean = np.mean([core.combine_moments([item["moment"] for item in group])["mean_x"]
                                 for group in [
                                     [entry for entry in _valid_group_records(detail, input_data, choice, animal)]
                                     for animal in [d["animal"] for d in detail["donor_animals"]]
                                 ]], axis=0)
    if not np.allclose(stats["mean_x"], equal_animal_mean, rtol=0.0, atol=1e-12):
        raise ValueError("equal-animal donor moment weighting failed")
    return {"status": "verified", "target_sample_id": "1", "target_anesthesia": int(target["anesthesia"]),
            "literal_neuron": choice, "repeat_animal": "23", "repeat_source_sample_ids": ids23,
            "repeat_source_role": "BAGL/BAGR hierarchy proof; ASEL/ASER are separate descriptive labels",
            "repeat_source_presence_by_label": repeat_label_presence,
            "ASEL_ASER_source_presence_23_24": {
                label: {"sample23_present": label in names23, "sample24_present": label in names24,
                        "used_for_repeat_weighting_proof": False}
                for label in ("ASEL", "ASER")},
            "repeat_record_counts": [moments[0]["count"], moments[1]["count"]],
            "record_then_animal_weighting": detail["distinct_donor_rule"],
            "donor_animal_count": detail["donor_animal_count"],
            "donor_animals": detail["donor_animals"], "donor_record_candidates": detail["candidate_records"],
            "target_animal_excluded_record_ids_all_strata": detail["target_animal_excluded_record_ids_all_strata"]}


def _valid_group_records(detail: dict, input_data: InputArchive,
                         neuron: str, animal: str) -> list[dict]:
    result = []
    for candidate in detail["candidate_records"]:
        if candidate["animal"] != animal or candidate["status"] != "used":
            continue
        cache = input_data.cache(candidate["sample_id"])
        names = cache["names"].astype(str).tolist()
        result.append({"sample_id": candidate["sample_id"],
                       "moment": core.moment(cache, names.index(neuron), 10)})
    return result


def preflight(input_data: InputArchive) -> dict:
    protocol = input_data.protocol
    metadata = read_json(ROOT / "metadata_feasibility.json")
    rows = input_data.dataset["records"]
    actual_repeats = expected_manifest_repeats(rows)
    for key, expected in protocol["cohort"].items():
        if key in actual_repeats and actual_repeats[key] != expected:
            raise ValueError(f"repeat metadata erratum mismatch for {key}: {actual_repeats[key]}")
    primary_ids = set(protocol["cohort"]["primary_sample_ids"])
    actual_primary = [row for row in rows if row["sample_id"] in primary_ids]
    if len(actual_primary) != 20 or len({row["animal"] for row in actual_primary}) != 17:
        raise ValueError("primary cohort manifest count/animal count mismatch")
    all_windows = {row["sample_id"]: compute_windows(row) for row in rows}
    if any(all_windows[row["sample_id"]]["N"] < 10 for row in actual_primary):
        raise ValueError("primary record lacks approved mutually disjoint cycle blocks")
    if any(all_windows[row["sample_id"]]["N"] < 5 for row in rows):
        raise ValueError("an all-24 conditional row-clock record lacks its declared far blocks")
    expected_rows = {item["sample_id"]: item for item in metadata["cohort_and_window_feasibility"]["primary_per_record"]}
    for row in actual_primary:
        expected = expected_rows[row["sample_id"]]
        windows = all_windows[row["sample_id"]]
        input_counts = {key: windows[window][1] - windows[window][0]
                        for key, window in (("early", "early_calibration"), ("near", "near_assessment"),
                                            ("recent", "recent_calibration"), ("far", "far_assessment"))}
        if input_counts != expected["input_only_frames"]:
            raise ValueError(f"primary input-only frame-count mismatch for sample {row['sample_id']}")
        lags = int(np.rint(20.0 * row["fps"])) + int(np.rint(10.0 * row["fps"]))
        origin_counts = {key: max(0, windows[window][1] - windows[window][0] - lags)
                         for key, window in (("early", "early_calibration"), ("near", "near_assessment"),
                                             ("recent", "recent_calibration"), ("far", "far_assessment"))}
        if origin_counts != expected["conditional_AR_level_10s_origins"]:
            raise ValueError(f"secondary 10-s origin-count mismatch for sample {row['sample_id']}")
    sensitivity = metadata["cohort_and_window_feasibility"]["far_only_all24_row_clock_sensitivity"]
    for field, window in (("early_calibration", "early_calibration"), ("far_assessment", "far_assessment")):
        counts = [all_windows[row["sample_id"]][window][1] - all_windows[row["sample_id"]][window][0]
                  for row in rows]
        actual = [min(counts), max(counts), sum(counts)]
        if actual != sensitivity["input_only_frames"][field + "_min_max_sum"]:
            raise ValueError(f"all-24 input-only frame-count mismatch for {field}")
        origin_counts = [max(0, all_windows[row["sample_id"]][window][1] -
                             all_windows[row["sample_id"]][window][0] -
                             int(np.rint(20.0 * row["fps"])) - int(np.rint(10.0 * row["fps"])))
                         for row in rows]
        actual_origins = [min(origin_counts), max(origin_counts), sum(origin_counts)]
        if actual_origins != sensitivity["conditional_AR_level_10s_origins"][field + "_min_max_sum"]:
            raise ValueError(f"all-24 conditional origin-count mismatch for {field}")
    return {"status": "passed_metadata_only_no_response_arrays_or_fits",
            "dataset_records": len(rows), "primary_records": len(actual_primary),
            "primary_animals": len({row["animal"] for row in actual_primary}),
            "primary_N_min_max": [min(all_windows[row["sample_id"]]["N"] for row in actual_primary),
                                  max(all_windows[row["sample_id"]]["N"] for row in actual_primary)],
            "all24_records": len(rows), "all24_animals": len({row["animal"] for row in rows}),
            "all24_N_min_max": [min(window["N"] for window in all_windows.values()),
                                max(window["N"] for window in all_windows.values())],
            "manifest_repeat_erratum_verified": actual_repeats,
            "exact_window_counts_compared_to_metadata_feasibility": True}


def design_schedule_arrays(protocol: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    card = protocol["finite_design_input_only_diagnostic_card"]
    dt = float(card["common_grid"]["dt_seconds"])
    output = {}
    for name in ("fixed30_binary", "fixed30_three_level", "aperiodic_binary", "aperiodic_three_level"):
        spec = card[name]
        dwell = np.asarray(spec["dwell_seconds"], dtype=float)
        concentration = np.asarray(spec["concentration_mM"], dtype=float)
        if dwell.size != int(card["common_grid"]["interval_count"]) or concentration.size != dwell.size:
            raise ValueError(f"D4 interval shape mismatch for {name}")
        samples_per_interval = np.rint(dwell / dt).astype(int)
        if not np.allclose(samples_per_interval * dt, dwell, rtol=0.0, atol=1e-12):
            raise ValueError("D4 dwell schedule is not exact on the declared grid")
        u = np.repeat((concentration - 50.0) / 25.0, samples_per_interval)
        if u.size != int(card["common_grid"]["samples"]):
            raise ValueError(f"D4 common-grid sample count mismatch for {name}")
        output[name] = (u.astype(np.float64), np.arange(u.size, dtype=np.float64) * dt)
    return output


def design_audit(protocol: dict) -> dict:
    card = protocol["finite_design_input_only_diagnostic_card"]
    schedules = design_schedule_arrays(protocol)
    dt = float(card["common_grid"]["dt_seconds"])
    taus = [float(tau) for tau in protocol["inputs"]["filter_time_constants_seconds"]]
    results = {}
    for name, (u, time) in schedules.items():
        states = [u]
        for tau in taus:
            pole = np.exp(-dt / tau)
            state = np.empty_like(u)
            previous = 0.0
            for index, input_value in enumerate(u):
                previous = pole * previous + (1.0 - pole) * input_value
                state[index] = previous
            states.append(state)
        linear = np.column_stack(states)
        nonlinear = np.column_stack((u, u * u, *states[1:]))
        matrices = {"linear_filterbank_5": linear, "with_static_u_squared_6": nonlinear}
        audit = {}
        for key, matrix in matrices.items():
            singular = np.linalg.svd(matrix, compute_uv=False)
            tolerance = max(matrix.shape) * np.finfo(np.float64).eps * singular[0]
            rank = int(np.sum(singular > tolerance))
            condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else None
            centered = matrix - np.mean(matrix, axis=0, keepdims=True)
            scales = np.sqrt(np.mean(centered * centered, axis=0))
            if np.any(scales <= 0):
                standardized_condition = None
            else:
                z = centered / scales
                z_singular = np.linalg.svd(z, compute_uv=False)
                z_tolerance = max(z.shape) * np.finfo(np.float64).eps * z_singular[0]
                standardized_rank = int(np.sum(z_singular > z_tolerance))
                standardized_condition = float(z_singular[0] / z_singular[-1]) if z_singular[-1] > 0 else None
            audit[key] = {"shape": list(matrix.shape), "singular_values": singular.tolist(),
                          "rank": rank, "rank_tolerance": float(tolerance),
                          "condition_2": condition, "centered_population_sd": scales.tolist(),
                          "centered_standardized_rank": standardized_rank if np.all(scales > 0) else None,
                          "centered_standardized_condition_2": standardized_condition}
        audit["binary_static_alias_exact"] = bool(np.array_equal(u * u, -u)) if "binary" in name else None
        results[name] = audit
    return {"schema": "toyoshima_gain_kernel_d4_command_only_v1",
            "status": "technical_reproduction_of_unfrozen_planning_audit_only",
            "neural_response_data_used": False, "duration_seconds": card["common_grid"]["duration_seconds"],
            "dt_seconds": dt, "sample_count": card["common_grid"]["samples"],
            "tau_seconds": taus, "schedules": results,
            "limits": ["Command-only matrix rank/condition is not calcium-history rank, latent identifiability, controllability, or real protocol validation.",
                       "The matrix uses the four fixed schedules observed during unfrozen design; no seed/order optimization or response simulation occurred."]}


def _fit_target_correction(y: np.ndarray, base: np.ndarray, x: np.ndarray | None,
                           alpha: float, minimum: int, label: str) -> dict:
    y = np.asarray(y, dtype=float)
    base = np.asarray(base, dtype=float)
    if x is None:
        valid = np.isfinite(y) & np.isfinite(base)
        xv = np.empty((int(valid.sum()), 0), dtype=float)
    else:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        valid = np.isfinite(y) & np.isfinite(base) & np.isfinite(x).all(axis=1)
        xv = x[valid]
    n = int(valid.sum())
    result = {"status": "unestimable", "reason": "", "n_calibration": n,
              "mean_x": [], "sd_x": [], "theta_standardized": [],
              "intercept_centered": None, "intercept_original": None,
              "rank": None, "condition_standardized": None, "alpha": alpha,
              "estimand_component": label}
    if n < minimum:
        result["reason"] = "below_minimum_calibration_support"
        return result
    residual = y[valid] - base[valid]
    intercept_center = float(np.mean(residual))
    if x is None or xv.shape[1] == 0:
        result.update({"status": "fitted", "reason": "", "intercept_centered": intercept_center,
                       "intercept_original": intercept_center, "rank": 1,
                       "condition_standardized": 1.0})
        return result
    means = np.mean(xv, axis=0)
    centered = xv - means
    scales = np.sqrt(np.mean(centered * centered, axis=0))
    thresholds = 1e-12 * np.maximum(1.0, np.max(np.abs(xv), axis=0))
    if np.any(~np.isfinite(scales)) or np.any(scales <= thresholds):
        result["reason"] = "centered_component_population_sd_at_or_below_numeric_threshold"
        result["mean_x"] = means.tolist()
        result["sd_x"] = scales.tolist()
        result["sd_threshold"] = thresholds.tolist()
        return result
    standardized = centered / scales
    design = np.column_stack((np.ones(n), standardized))
    singular = np.linalg.svd(design, compute_uv=False)
    tol = max(design.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.sum(singular > tol))
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else None
    result.update({"mean_x": means.tolist(), "sd_x": scales.tolist(), "sd_threshold": thresholds.tolist(),
                   "rank": rank, "condition_standardized": condition,
                   "rank_tolerance": float(tol)})
    required_rank = standardized.shape[1] + 1
    if rank < required_rank:
        result["reason"] = "rank_deficient_calibration_design"
        return result
    gram = standardized.T @ standardized / n + alpha * np.eye(standardized.shape[1])
    rhs = standardized.T @ (residual - intercept_center) / n
    theta = np.linalg.solve(gram, rhs)
    if not np.isfinite(theta).all() or not np.isfinite(intercept_center):
        result["reason"] = "nonfinite_calibration_solution"
        return result
    raw_delta = theta / scales
    intercept_original = intercept_center - float(means @ raw_delta)
    result.update({"status": "fitted", "reason": "", "intercept_centered": intercept_center,
                   "intercept_original": intercept_original, "theta_standardized": theta.tolist(),
                   "raw_correction": raw_delta.tolist()})
    if label == "input_component_gain":
        result["delta_g"] = float(raw_delta[0])
        result["effective_gain_g"] = 1.0 + float(raw_delta[0])
    elif label == "phase_template_gain":
        result["delta_p"] = float(raw_delta[0])
        result["effective_gain_p"] = 1.0 + float(raw_delta[0])
    elif label == "drift_correction":
        result["delta_d"] = float(raw_delta[0])
    elif label == "full_input_shape_correction":
        result["delta_beta"] = raw_delta.tolist()
    return result


def _apply_correction(base: np.ndarray, x: np.ndarray | None, fit: dict) -> np.ndarray:
    if fit.get("status") != "fitted":
        return np.full(base.shape, np.nan)
    prediction = np.asarray(base, dtype=float) + float(fit["intercept_centered"])
    if x is not None and len(fit.get("theta_standardized", [])):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        means = np.asarray(fit["mean_x"], dtype=float)
        scales = np.asarray(fit["sd_x"], dtype=float)
        theta = np.asarray(fit["theta_standardized"], dtype=float)
        prediction = prediction + ((x - means) / scales) @ theta
    return prediction


def _fit_source(stats: dict | None, columns: np.ndarray) -> dict:
    if stats is None:
        return {"status": "unsupported_donors", "fit": None, "reason": "fewer_than_3_donor_animals"}
    try:
        return {"status": "fitted", "fit": core.fit_ridge(stats, columns, 0.001), "reason": ""}
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        return {"status": "source_fit_failed", "fit": None,
                "reason": f"{type(error).__name__}: {error}"}


def _valid_normalized(data: dict, cache: dict) -> np.ndarray:
    calcium = np.asarray(data["calcium"], dtype=float)
    mean = np.asarray(cache["calibration_mean"], dtype=float)
    scale = np.asarray(cache["calibration_scale"], dtype=float)
    normalized = np.full(calcium.shape, np.nan, dtype=float)
    valid = np.isfinite(mean) & np.isfinite(scale) & (scale > 0)
    normalized[:, valid] = (calcium[:, valid] - mean[valid]) / scale[valid]
    return normalized


def _bounds_to_indices(bounds: list[int]) -> np.ndarray:
    return np.arange(int(bounds[0]), int(bounds[1]), dtype=np.int64)


def _primary_features(common: np.ndarray) -> dict:
    return {"drift": common[:, 0], "U": common[:, 1:6], "phase": common[:, 11:17]}


def _metrics(truth: np.ndarray, prediction: np.ndarray, mask: np.ndarray,
             minimum: int) -> dict:
    count = int(mask.sum())
    if count < minimum:
        return {"status": "insufficient_assessment_support", "reason": "valid_target_frames_below_minimum",
                "valid_frames": count, "mse": None, "mae": None}
    loss = core.losses(truth[mask], prediction[mask])
    return {"status": "scored", "valid_frames": count, **loss}

def _unscored_fit_metric(fit: dict, count: int) -> dict:
    return {"status": fit.get("status", "unestimable"),
            "reason": fit.get("reason", "fit_status_missing"),
            "valid_frames": count, "mse": None, "mae": None}


def _matched_arm_metrics(predictions: np.ndarray, truth: np.ndarray, truth_valid: np.ndarray,
                         names: list[str], fit_maps: list[dict], arm_names: tuple[str, ...],
                         minimum: int) -> tuple[dict[str, dict], list[int]]:
    per_channel = {}
    matched = []
    for channel, fit_map in enumerate(fit_maps):
        mask = np.asarray(truth_valid[:, channel], dtype=bool)
        count = int(mask.sum())
        statuses = {arm: fit_map.get(arm, {}) for arm in arm_names}
        fitted = [arm for arm in arm_names if statuses[arm].get("status") == "fitted"]
        bad = [arm for index, arm in enumerate(arm_names)
               if arm in fitted and not np.isfinite(predictions[index, mask, channel]).all()]
        results = {}
        if bad:
            failure = "nonfinite_prediction_on_valid_truth_frames:" + ",".join(bad)
            for arm in arm_names:
                fit = statuses[arm]
                if fit.get("status") == "fitted":
                    results[arm] = {"status": "unscorable_numerical_failure", "reason": failure,
                                    "valid_frames": count, "mse": None, "mae": None}
                else:
                    results[arm] = _unscored_fit_metric(fit, count)
        else:
            for index, arm in enumerate(arm_names):
                fit = statuses[arm]
                if fit.get("status") != "fitted":
                    results[arm] = _unscored_fit_metric(fit, count)
                else:
                    results[arm] = _metrics(truth[:, channel], predictions[index, :, channel],
                                             mask, minimum)
        per_channel[names[channel]] = results
        if all(results[arm]["status"] == "scored" for arm in arm_names):
            matched.append(channel)
    return per_channel, matched


def _primary_case(input_data: InputArchive, protocol: dict, scenario: str,
                  target_row: dict, scenario_rows: list[dict]) -> tuple[dict, dict]:
    sample_id = target_row["sample_id"]
    target_cache = input_data.cache(sample_id)
    target_data = input_data.record_data(sample_id)
    names = target_data["names"].astype(str).tolist()
    if names != target_cache["names"].astype(str).tolist():
        raise ValueError(f"target snapshot/cache literal names mismatch: {sample_id}")
    means = target_cache["calibration_mean"].astype(float)
    scales = target_cache["calibration_scale"].astype(float)
    normalized = _valid_normalized(target_data, target_cache)
    known = core.known_series(target_row, protocol)
    windows = compute_windows(target_row)
    primary = scenario == "primary20"
    cal_early = _bounds_to_indices(windows["early_calibration"])
    cal_recent = _bounds_to_indices(windows["recent_calibration"]) if primary else None
    near = _bounds_to_indices(windows["near_assessment"]) if primary else None
    far = _bounds_to_indices(windows["far_assessment"])
    arrays: dict[str, np.ndarray] = {
        "names": np.asarray(names, dtype=np.str_), "calibration_mean": means,
        "calibration_scale": scales, "cal_early_frames": cal_early,
        "far_frames": far, "truth_cal_early": normalized[cal_early],
        "known_cal_early": known[cal_early], "valid_truth_cal_early": np.isfinite(normalized[cal_early]),
        "valid_known_cal_early": np.isfinite(known[cal_early]).all(axis=1),
        "truth_far": normalized[far], "known_far": known[far],
        "valid_truth_far": np.isfinite(normalized[far]),
        "valid_known_far": np.isfinite(known[far]).all(axis=1),
    }
    if primary:
        arrays.update({"cal_recent_frames": cal_recent, "near_frames": near,
                       "truth_cal_recent": normalized[cal_recent], "known_cal_recent": known[cal_recent],
                       "valid_truth_cal_recent": np.isfinite(normalized[cal_recent]),
                       "valid_known_cal_recent": np.isfinite(known[cal_recent]).all(axis=1),
                       "truth_near": normalized[near], "known_near": known[near],
                       "valid_truth_near": np.isfinite(normalized[near]),
                       "valid_known_near": np.isfinite(known[near]).all(axis=1)})
    source_input_beta = np.full((len(names), 6), np.nan)
    source_input_scale = np.full((len(names), 6), np.nan)
    source_input_intercept = np.full(len(names), np.nan)
    source_phase_beta = np.full((len(names), 7), np.nan)
    source_phase_intercept = np.full(len(names), np.nan)
    source_phase_scale = np.full((len(names), 7), np.nan)
    source_joint_beta = np.full((len(names), 12), np.nan)
    source_joint_intercept = np.full(len(names), np.nan)
    source_joint_scale = np.full((len(names), 12), np.nan)
    prediction_arrays: dict[str, np.ndarray] = {}
    windows_to_score = (["early_near", "early_far", "recent_far"] if primary else ["early_far"])
    for name in windows_to_score:
        frame_count = len(near) if name.endswith("near") else len(far)
        prediction_arrays["pred_" + name] = np.full((6, frame_count, len(names)), np.nan)
    secondary_predictions: dict[str, np.ndarray] = {}
    history_lags = [0, 1, 2, 5, 10, 20]
    secondary_partitions = [("cal_early", cal_early)]
    if primary:
        secondary_partitions.append(("near", near))
    secondary_partitions.append(("far", far))
    arrays["s_history_lag_frames"] = np.rint(np.asarray(history_lags) * target_row["fps"]).astype(np.int64)
    for partition, frames in secondary_partitions:
        if partition == "cal_early":
            bounds = windows["early_calibration"]
        else:
            bounds = windows[partition + "_assessment"]
        batch = core.segment_examples(target_row, normalized, known, tuple(bounds), 10.0, history_lags)
        arrays["s_" + partition + "_origins"] = batch["origins"]
        arrays["s_" + partition + "_targets"] = batch["targets"]
        arrays["s_" + partition + "_history"] = batch["history"]
        arrays["s_" + partition + "_truth"] = batch["truth"]
        arrays["s_" + partition + "_common"] = batch["common"]
        arrays["s_" + partition + "_valid"] = (np.isfinite(batch["truth"]) &
                                                    np.isfinite(batch["history"]).all(axis=2) &
                                                    np.isfinite(batch["common"]).all(axis=1)[:, None])
        arrays["s_" + partition + "_realized_horizon_seconds"] = np.asarray(batch["realized_horizon_seconds"])
    # Secondary 10-s predictions are indexed by TRIMMED target positions: the batch
    # drops round(20 s)-worth of leading history and round(10 s) of trailing horizon,
    # so len(s_<partition>_targets) < len(near|far). Allocate with the trimmed length
    # so prediction rows line up with s_<partition>_truth / s_<partition>_valid.
    secondary_windows = ([("near", "secondary_early_near")] if primary else []) + [("far", "secondary_early_far")]
    for partition, outkey in secondary_windows:
        secondary_predictions[outkey] = np.full(
            (len(SECONDARY_ARM_NAMES), len(arrays["s_" + partition + "_targets"]), len(names)), np.nan)
    target_fits: dict[str, list[dict]] = {"early": [], "recent": []}
    secondary_fits: list[dict] = []
    channel_reports: list[dict] = []
    min_source = int(protocol["primary_input_only_readout"]["minimum_support"]["source_h10_valid_examples_per_record_channel"])
    min_cal = int(protocol["primary_input_only_readout"]["minimum_support"]["target_calibration_valid_frames_per_record_channel"])
    min_assess = int(protocol["primary_input_only_readout"]["minimum_support"]["target_assessment_valid_frames_per_record_channel"])
    for channel, neuron in enumerate(names):
        stats, donor_detail = grouped_donors(input_data, target_row, scenario_rows, neuron, min_source)
        input_source = _fit_source(stats, np.arange(6, 12, dtype=np.int64))
        phase_source = _fit_source(stats, np.asarray([6, 17, 18, 19, 20, 21, 22], dtype=np.int64))
        joint_source = _fit_source(stats, np.arange(0, 12, dtype=np.int64))
        fit_record = {"literal_neuron": neuron, "donors": donor_detail,
                      "input_source_status": input_source["status"], "input_source_reason": input_source["reason"],
                      "phase_source_status": phase_source["status"], "phase_source_reason": phase_source["reason"],
                      "joint_source_status": joint_source["status"], "joint_source_reason": joint_source["reason"]}
        if input_source["fit"] is not None:
            fit = input_source["fit"]
            source_input_beta[channel] = fit["coefficient"][6:12]
            source_input_scale[channel] = fit["scale"]
            source_input_intercept[channel] = fit["intercept"]
        if phase_source["fit"] is not None:
            fit = phase_source["fit"]
            source_phase_beta[channel] = np.r_[fit["coefficient"][6], fit["coefficient"][17:23]]
            source_phase_scale[channel] = fit["scale"]
            source_phase_intercept[channel] = fit["intercept"]
        if joint_source["fit"] is not None:
            fit = joint_source["fit"]
            source_joint_beta[channel] = fit["coefficient"][0:12]
            source_joint_scale[channel] = fit["scale"]
            source_joint_intercept[channel] = fit["intercept"]
        fits_by_cal = {}
        for cal_name, cal_frames in (("early", cal_early),) + ((("recent", cal_recent),) if primary else ()):
            y_cal = normalized[cal_frames, channel]
            common_cal = known[cal_frames]
            features = _primary_features(common_cal)
            fits = {arm: {"status": "unestimable", "reason": "unsupported_source", "n_calibration": 0}
                    for arm in INPUT_ARM_NAMES}
            if input_source["fit"] is not None:
                beta = input_source["fit"]["coefficient"]
                intercept = input_source["fit"]["intercept"]
                base = intercept + features["drift"] * beta[6]
                component = features["U"] @ beta[7:12]
                shared = base + component
                fits["shared_input_only"] = {"status": "fitted", "reason": "", "n_calibration": int(np.isfinite(y_cal).sum()),
                                               "intercept_centered": 0.0, "mean_x": [], "sd_x": [],
                                               "theta_standardized": [], "source_status": input_source["status"]}
                fits["offset_only"] = _fit_target_correction(y_cal, shared, None, 0.001, min_cal, "offset")
                fits["input_gain_primary"] = _fit_target_correction(y_cal, shared, component, 0.001, min_cal, "input_component_gain")
                fits["drift_nuisance_control"] = _fit_target_correction(y_cal, shared, features["drift"], 0.001, min_cal, "drift_correction")
                if phase_source["fit"] is not None:
                    pfit = phase_source["fit"]
                    pbase = pfit["intercept"] + features["drift"] * pfit["coefficient"][6]
                    p = features["phase"] @ pfit["coefficient"][17:23]
                    phase_readout = pbase + p
                    fits["phase_template_control"] = _fit_target_correction(y_cal, phase_readout, p, 0.001, min_cal, "phase_template_gain")
                else:
                    fits["phase_template_control"] = {"status": "unestimable", "reason": "phase_source_unavailable", "n_calibration": int(np.isfinite(y_cal).sum())}
                shape_fit = _fit_target_correction(y_cal, shared, features["U"], 0.001, min_cal, "full_input_shape_correction")
                if shape_fit.get("status") == "fitted":
                    shape_fit["beta_target"] = (beta[7:12] + np.asarray(shape_fit["raw_correction"])).tolist()
                fits["five_coefficient_flexibility_reference"] = shape_fit
            fits_by_cal[cal_name] = fits
            if input_source["fit"] is not None:
                # Scored-window inventory is frozen as early_near/early_far/recent_far:
                # recent calibration is only ever compared on far (near precedes recent in
                # time, so scoring near with a later calibration is not a defined contrast).
                if primary and cal_name == "early":
                    assessments = (("near", near), ("far", far))
                else:
                    assessments = (("far", far),)
                for assessment in assessments:
                    assessment_name, frames = assessment
                    predkey = "pred_" + (cal_name + "_" + assessment_name)
                    common_test = known[frames]
                    ftest = _primary_features(common_test)
                    base = input_source["fit"]["intercept"] + ftest["drift"] * input_source["fit"]["coefficient"][6]
                    component = ftest["U"] @ input_source["fit"]["coefficient"][7:12]
                    shared = base + component
                    for arm_index, arm in enumerate(INPUT_ARM_NAMES):
                        fit_info = fits[arm]
                        if fit_info.get("status") != "fitted":
                            continue
                        if arm == "shared_input_only":
                            pred = shared
                        elif arm == "phase_template_control":
                            pfit = phase_source["fit"]
                            if pfit is None:
                                continue
                            pbase = pfit["intercept"] + ftest["drift"] * pfit["coefficient"][6]
                            p = ftest["phase"] @ pfit["coefficient"][17:23]
                            pred = _apply_correction(pbase + p, p, fit_info)
                        elif arm == "offset_only":
                            pred = _apply_correction(shared, None, fit_info)
                        elif arm == "input_gain_primary":
                            pred = _apply_correction(shared, component, fit_info)
                        elif arm == "drift_nuisance_control":
                            pred = _apply_correction(shared, ftest["drift"], fit_info)
                        else:
                            pred = _apply_correction(shared, ftest["U"], fit_info)
                        prediction_arrays[predkey][arm_index, :, channel] = pred
        target_fits["early"].append(fits_by_cal["early"])
        if primary:
            target_fits["recent"].append(fits_by_cal["recent"])

        batch_cal = {key: arrays["s_cal_early_" + key] for key in ("history", "common", "truth")}
        joint_info = joint_source["fit"]
        if joint_info is not None:
            xcal = np.column_stack((batch_cal["history"][:, channel, :], batch_cal["common"]))
            ycal = batch_cal["truth"][:, channel]
            beta = joint_info["coefficient"][:12]
            base_cal = (xcal[:, :6] @ beta[:6] + xcal[:, 6] * beta[6] + joint_info["intercept"])
            qcal = xcal[:, 7:12] @ beta[7:12]
            all_base_cal = base_cal + qcal
            secondary_fit = {
                "shared_AR_level": {"status": "fitted", "reason": "", "n_calibration": int(np.isfinite(ycal).sum()),
                                     "intercept_centered": 0.0, "mean_x": [], "sd_x": [], "theta_standardized": []},
                "offset_only": _fit_target_correction(ycal, all_base_cal, None, 0.001, min_cal, "offset"),
                "input_block_gain": _fit_target_correction(ycal, all_base_cal, qcal, 0.001, min_cal, "conditional_input_block_gain"),
            }
        else:
            secondary_fit = {arm: {"status": "unestimable", "reason": "joint_source_unavailable", "n_calibration": 0}
                             for arm in SECONDARY_ARM_NAMES}
        secondary_fits.append(secondary_fit)
        if joint_info is not None:
            for partition, outkey in secondary_windows:
                hist = arrays[f"s_{partition}_history"][:, channel, :]
                common_test = arrays[f"s_{partition}_common"]
                x = np.column_stack((hist, common_test))
                beta = joint_info["coefficient"][:12]
                abase = x[:, :6] @ beta[:6] + x[:, 6] * beta[6] + joint_info["intercept"]
                q = x[:, 7:12] @ beta[7:12]
                base = abase + q
                for arm_index, arm in enumerate(SECONDARY_ARM_NAMES):
                    fit_info = secondary_fit[arm]
                    if fit_info.get("status") != "fitted":
                        continue
                    if arm == "shared_AR_level":
                        pred = base
                    elif arm == "offset_only":
                        pred = _apply_correction(base, None, fit_info)
                    else:
                        pred = _apply_correction(base, q, fit_info)
                    secondary_predictions[outkey][arm_index, :, channel] = pred
        channel_reports.append({"literal_neuron": neuron, "channel_index": channel,
                                "source": fit_record, "primary_fits": fits_by_cal,
                                "secondary_fits": secondary_fits[-1]})

    arrays.update({"src_input_beta": source_input_beta, "src_input_scale": source_input_scale,
                   "src_input_intercept": source_input_intercept,
                   "src_phase_beta": source_phase_beta, "src_phase_scale": source_phase_scale,
                   "src_phase_intercept": source_phase_intercept,
                   "src_joint_beta": source_joint_beta, "src_joint_scale": source_joint_scale,
                   "src_joint_intercept": source_joint_intercept})
    arrays.update(prediction_arrays)
    arrays.update(secondary_predictions)
    # Store exact masks independently of successful model fits.
    arrays["valid_cal_early"] = np.isfinite(arrays["truth_cal_early"])
    arrays["valid_far"] = np.isfinite(arrays["truth_far"])
    if primary:
        arrays["valid_cal_recent"] = np.isfinite(arrays["truth_cal_recent"])
        arrays["valid_near"] = np.isfinite(arrays["truth_near"])
    metrics = _case_metrics(arrays, names, channel_reports, primary, min_assess)
    for label, description in metrics["ASEL_ASER_descriptive"].items():
        description["record_context"] = {
            "sample_id": sample_id, "animal": target_row["animal"],
            "anesthesia": int(target_row["anesthesia"]),
            "windows_frame_indices_halfopen": windows,
            "primary_arms": list(INPUT_ARM_NAMES),
            "secondary_arms": list(SECONDARY_ARM_NAMES),
        }
    meta = {
        "schema": "toyoshima_gain_kernel_record_case_v1", "scenario": scenario,
        "sample_id": sample_id, "animal": target_row["animal"],
        "anesthesia": int(target_row["anesthesia"]), "fps": target_row["fps"],
        "first_frame": target_row["first_frame"], "half_period_frames": target_row["half_period_frames"],
        "frames": target_row["frames"], "complete_cycles_N": windows["N"],
        "windows_frame_indices_halfopen": windows, "primary_input_arms": list(INPUT_ARM_NAMES),
        "secondary_conditional_arms": list(SECONDARY_ARM_NAMES),
        "scenario_has_near_and_recent": primary,
        "target_fits_by_channel": {"early": target_fits["early"], "recent": target_fits["recent"] if primary else None},
        "secondary_fits_by_channel": secondary_fits,
        "channels": channel_reports, "metrics": metrics,
        "normalization": "target/source supplied record prefix mean and centered population SD stored in per-record cache; Y_norm=(ratio-mean)/scale; invalid means/scales retained unscored",
        "source_target_alignment": "h10 cache common predictors are at the same Y target frame, verified from old pure core; primary is stimulus-locked same-time readout",
        "donor_exclusion": "same actual anesthesia; exclude all target-animal records across strata; actual manifest rows define groups; at least three distinct donor animals",
        "interpretation": "Exploratory processed-ratio readout; effective gain is record-channel specific and fold-scale dependent, not pure animal physiology or physical kernel.",
    }
    return arrays, meta


def _case_metrics(arrays: dict, names: list[str], channels: list[dict], primary: bool,
                  min_assess: int) -> dict:
    results = {"primary": {}, "secondary": {}}
    group_members = {
        "all_named": set(names),
        "prespecified_sensory": {name for name in ("ASEL", "ASER", "BAGL", "BAGR") if name in names},
        "ASEL_only": {"ASEL"} if "ASEL" in names else set(),
        "ASER_only": {"ASER"} if "ASER" in names else set(),
    }
    group_expected = {"all_named": len(names), "prespecified_sensory": 4,
                      "ASEL_only": 1, "ASER_only": 1}
    primary_data = []
    window_specs = []
    if primary:
        window_specs.append(("early", "near", "pred_early_near", "truth_near", "valid_near"))
    window_specs.append(("early", "far", "pred_early_far", "truth_far", "valid_far"))
    if primary:
        window_specs.append(("recent", "far", "pred_recent_far", "truth_far", "valid_far"))
    for cal_name, assess_name, predkey, truthkey, maskkey in window_specs:
        predictions = arrays[predkey]
        truth = arrays[truthkey]
        truth_valid = arrays[maskkey]
        fit_maps = [channel["primary_fits"].get(cal_name, {}) for channel in channels]
        per_channel, matched = _matched_arm_metrics(
            predictions, truth, truth_valid, names, fit_maps, INPUT_ARM_NAMES, min_assess)
        groups = {}
        for group, members in group_members.items():
            group_indices = [index for index in matched if names[index] in members]
            arms = {}
            for arm_index, arm in enumerate(INPUT_ARM_NAMES):
                if not group_indices:
                    arms[arm] = {"status": "undefined_no_matched_channels", "mse": None, "mae": None,
                                 "matched_channels": 0}
                    continue
                # Each channel first contributes its own frame-mean loss; channel aggregation is descriptive.
                arm_losses = [per_channel[names[index]][arm] for index in group_indices]
                arms[arm] = {"status": "scored", "mse": float(np.mean([item["mse"] for item in arm_losses])),
                             "mae": float(np.mean([item["mae"] for item in arm_losses])),
                             "matched_channels": len(group_indices)}
            groups[group] = {"expected_channels": group_expected[group],
                             "observed_channels": len([name for name in names if name in members]),
                             "matched_channels": len(group_indices),
                             "coverage_fraction_of_expected": len(group_indices) / group_expected[group] if group_expected[group] else None,
                             "arms": arms}
        primary_data.append({"calibration": cal_name, "assessment": assess_name,
                             "matched_channel_names": [names[index] for index in matched],
                             "per_channel": per_channel, "groups": groups,
                             "all_named_channel_coverage": {"expected": len(names), "matched": len(matched)}})
    results["primary"] = primary_data
    sec_data = []
    secondary_specs = [("far", "secondary_early_far", "s_far_truth", "s_far_valid")]
    if primary:
        secondary_specs.insert(0, ("near", "secondary_early_near", "s_near_truth", "s_near_valid"))
    for assess_name, predkey, truthkey, maskkey in secondary_specs:
        predictions = arrays[predkey]
        truth = arrays[truthkey]
        truth_valid = arrays[maskkey]
        fit_maps = [channel.get("secondary_fits", {}) for channel in channels]
        per_channel, matched = _matched_arm_metrics(
            predictions, truth, truth_valid, names, fit_maps, SECONDARY_ARM_NAMES, min_assess)
        groups = {}
        for group, members in group_members.items():
            group_indices = [index for index in matched if names[index] in members]
            arms = {}
            for arm in SECONDARY_ARM_NAMES:
                if not group_indices:
                    arms[arm] = {"status": "undefined_no_matched_channels", "mse": None, "mae": None,
                                 "matched_channels": 0}
                else:
                    losses = [per_channel[names[index]][arm] for index in group_indices]
                    arms[arm] = {"status": "scored", "mse": float(np.mean([item["mse"] for item in losses])),
                                 "mae": float(np.mean([item["mae"] for item in losses])),
                                 "matched_channels": len(group_indices)}
            groups[group] = {"expected_channels": group_expected[group],
                             "observed_channels": len([name for name in names if name in members]),
                             "matched_channels": len(group_indices),
                             "coverage_fraction_of_expected": len(group_indices) / group_expected[group] if group_expected[group] else None,
                             "arms": arms}
        sec_data.append({"calibration": "early", "assessment": assess_name,
                         "matched_channel_names": [names[index] for index in matched],
                         "per_channel": per_channel, "groups": groups,
                         "all_named_channel_coverage": {"expected": len(names), "matched": len(matched)}})
    results["secondary"] = sec_data
    results["recency_paired_far"] = _recency_paired_far(
        arrays, names, channels, group_members, group_expected, primary, min_assess)
    # Explicit label-level coverage, even if absent, unsupported, unestimable, or undefined.
    results["ASEL_ASER_descriptive"] = {}
    for label in ("ASEL", "ASER"):
        present = label in names
        result_rows = []
        if present:
            for partition in primary_data:
                result_rows.append({"analysis": "primary", "calibration": partition["calibration"],
                                    "assessment": partition["assessment"],
                                    "per_arm": partition["per_channel"][label]})
            for partition in sec_data:
                result_rows.append({"analysis": "secondary", "calibration": partition["calibration"],
                                    "assessment": partition["assessment"],
                                    "per_arm": partition["per_channel"][label]})
            if primary:
                recency = results["recency_paired_far"]
                result_rows.append({
                    "analysis": "primary_recency_paired_far",
                    "status": recency["status"],
                    "per_arm": recency.get("per_channel", {}).get(label,
                                                                    {"status": "label_not_present"}),
                })
        channel_case = next((channel for channel in channels if channel["literal_neuron"] == label), None)
        results["ASEL_ASER_descriptive"][label] = {
            "present_in_target_record": present, "status": "present" if present else "absent_label",
            "target_record_channel_index": names.index(label) if present else None,
            "support_and_coverage": result_rows,
            "channel_case": channel_case,
        }
    return results


def _recency_paired_far(arrays: dict, names: list[str], channels: list[dict],
                        group_members: dict, group_expected: dict,
                        primary: bool, minimum: int) -> dict:
    if not primary:
        return {"status": "not_applicable_far_only_no_recent_calibration",
                "assessment": "far", "matched_channels": 0, "groups": {}}
    arms = ("offset_only", "input_gain_primary", "drift_nuisance_control",
            "phase_template_control", "five_coefficient_flexibility_reference")
    arm_indices = {arm: INPUT_ARM_NAMES.index(arm) for arm in arms}
    truth, valid = arrays["truth_far"], arrays["valid_far"]
    early_prediction, recent_prediction = arrays["pred_early_far"], arrays["pred_recent_far"]
    per_channel = {}
    matched = []
    for channel, name in enumerate(names):
        mask = np.asarray(valid[:, channel], dtype=bool)
        count = int(mask.sum())
        early_fits = channels[channel]["primary_fits"].get("early", {})
        recent_fits = channels[channel]["primary_fits"].get("recent", {})
        early_metrics, recent_metrics = {}, {}
        missing = [arm for arm in arms
                   if early_fits.get(arm, {}).get("status") != "fitted"
                   or recent_fits.get(arm, {}).get("status") != "fitted"]
        if missing:
            for arm in arms:
                early_fit, recent_fit = early_fits.get(arm, {}), recent_fits.get(arm, {})
                if early_fit.get("status") == "fitted":
                    early_metrics[arm] = {"status": "unscorable_paired_recency",
                                          "reason": "recent_counterpart_not_estimable",
                                          "valid_frames": count, "mse": None, "mae": None}
                else:
                    early_metrics[arm] = _unscored_fit_metric(early_fit, count)
                if recent_fit.get("status") == "fitted":
                    recent_metrics[arm] = {"status": "unscorable_paired_recency",
                                           "reason": "early_counterpart_not_estimable",
                                           "valid_frames": count, "mse": None, "mae": None}
                else:
                    recent_metrics[arm] = _unscored_fit_metric(recent_fit, count)
            status, reason = "unestimable", "paired_arms_not_fitted:" + ",".join(missing)
        else:
            bad = []
            for arm in arms:
                index = arm_indices[arm]
                if not np.isfinite(early_prediction[index, mask, channel]).all():
                    bad.append("early:" + arm)
                if not np.isfinite(recent_prediction[index, mask, channel]).all():
                    bad.append("recent:" + arm)
            if bad:
                reason = "nonfinite_prediction_on_valid_truth_frames:" + ",".join(bad)
                for arm in arms:
                    for destination in (early_metrics, recent_metrics):
                        destination[arm] = {"status": "unscorable_numerical_failure",
                                            "reason": reason, "valid_frames": count,
                                            "mse": None, "mae": None}
                status = "unscorable_numerical_failure"
            else:
                for arm in arms:
                    index = arm_indices[arm]
                    early_metrics[arm] = _metrics(
                        truth[:, channel], early_prediction[index, :, channel], mask, minimum)
                    recent_metrics[arm] = _metrics(
                        truth[:, channel], recent_prediction[index, :, channel], mask, minimum)
                status = ("paired_scored" if all(
                    early_metrics[arm]["status"] == "scored"
                    and recent_metrics[arm]["status"] == "scored" for arm in arms)
                          else "insufficient_assessment_support")
                reason = "" if status == "paired_scored" else "valid_target_frames_below_minimum"
        per_channel[name] = {
            "status": status, "reason": reason, "valid_frames_same_far_truth": count,
            "early_fit_status": {arm: early_fits.get(arm, {}).get("status", "missing_fit_record")
                                 for arm in arms},
            "recent_fit_status": {arm: recent_fits.get(arm, {}).get("status", "missing_fit_record")
                                  for arm in arms},
            "early": early_metrics, "recent": recent_metrics,
        }
        if status == "paired_scored":
            matched.append(channel)
    groups = {}
    for group, members in group_members.items():
        indices = [index for index in matched if names[index] in members]
        arm_results = {}
        for arm in arms:
            if not indices:
                arm_results[arm] = {
                    "status": "undefined_no_jointly_matched_channels",
                    "matched_channels": 0, "early": {"mse": None, "mae": None},
                    "recent": {"mse": None, "mae": None},
                }
                continue
            early_losses = [per_channel[names[index]]["early"][arm] for index in indices]
            recent_losses = [per_channel[names[index]]["recent"][arm] for index in indices]
            arm_results[arm] = {
                "status": "scored", "matched_channels": len(indices),
                "early": {"mse": float(np.mean([item["mse"] for item in early_losses])),
                          "mae": float(np.mean([item["mae"] for item in early_losses]))},
                "recent": {"mse": float(np.mean([item["mse"] for item in recent_losses])),
                           "mae": float(np.mean([item["mae"] for item in recent_losses]))},
            }
        groups[group] = {
            "expected_channels": group_expected[group],
            "observed_channels": len([name for name in names if name in members]),
            "matched_channels": len(indices),
            "coverage_fraction_of_expected": len(indices) / group_expected[group]
            if group_expected[group] else None,
            "valid_far_frames_min_max": ([min(int(valid[:, index].sum()) for index in indices),
                                          max(int(valid[:, index].sum()) for index in indices)]
                                         if indices else None),
            "arms": arm_results,
        }
    return {
        "status": "paired_far_common_support",
        "assessment": "far",
        "early_calibration": "[0,2)",
        "recent_calibration": "[N-5,N-3)",
        "truth_and_frame_mask": "Identical truth_far and finite-truth mask for early/recent; all listed arms share joint channel support, and each channel uses the same valid far frames for every arm/calibration.",
        "arms": list(arms),
        "matched_channel_names": [names[index] for index in matched],
        "all_named_channel_coverage": {"expected": len(names), "matched": len(matched)},
        "per_channel": per_channel,
        "groups": groups,
    }

def _compact_record_result(meta: dict) -> dict:
    return {
        "scenario": meta["scenario"], "sample_id": meta["sample_id"],
        "animal": meta["animal"], "anesthesia": meta["anesthesia"],
        "complete_cycles_N": meta["complete_cycles_N"], "channel_count": len(meta["channels"]),
        "source_support": {
            "input_source_channels": sum(channel["source"]["input_source_status"] == "fitted" for channel in meta["channels"]),
            "phase_source_channels": sum(channel["source"]["phase_source_status"] == "fitted" for channel in meta["channels"]),
            "joint_source_channels": sum(channel["source"]["joint_source_status"] == "fitted" for channel in meta["channels"]),
        },
        "metrics": {
            analysis: [{key: entry[key] for key in ("calibration", "assessment", "groups",
                                                      "matched_channel_names", "all_named_channel_coverage")}
                       for entry in meta["metrics"].get(analysis, [])]
            for analysis in ("primary", "secondary")
        },
        "recency_paired_far": meta["metrics"]["recency_paired_far"],
        "ASEL_ASER_descriptive": meta["metrics"]["ASEL_ASER_descriptive"],
    }


def _comparison_summary(record_metas: list[dict]) -> dict:
    # Equal records within animal on the loss scale, then form per-animal contrasts.
    summary = {}
    groups = ("all_named", "prespecified_sensory", "ASEL_only", "ASER_only")
    for scenario in ("primary20", "row_clock_all24_far_only"):
        selected = [item for item in record_metas if item["scenario"] == scenario]
        strata = sorted({int(item["anesthesia"]) for item in selected})
        scenario_summary = {}
        for anesthesia in strata:
            rows = [item for item in selected if int(item["anesthesia"]) == anesthesia]
            eligible = sorted({item["animal"] for item in rows}, key=int)
            for analysis_key in ("primary", "secondary"):
                partitions = sorted({(entry["calibration"], entry["assessment"])
                                     for item in rows for entry in item["metrics"].get(analysis_key, [])})
                for calibration, assessment in partitions:
                    for group in groups:
                        arms = INPUT_ARM_NAMES if analysis_key == "primary" else SECONDARY_ARM_NAMES
                        animal_losses: dict[str, dict[str, dict[str, list[float]]]] = {}
                        record_coverage = []
                        for item in rows:
                            entry = next((candidate for candidate in item["metrics"].get(analysis_key, [])
                                          if candidate["calibration"] == calibration
                                          and candidate["assessment"] == assessment), None)
                            if entry is None or group not in entry.get("groups", {}):
                                record_coverage.append({
                                    "sample_id": item["sample_id"], "animal": item["animal"],
                                    "status": "missing_metric_partition", "matched_channels": 0,
                                    "expected_channels": None, "coverage_fraction": None})
                                continue
                            group_entry = entry["groups"][group]
                            record_coverage.append({
                                "sample_id": item["sample_id"], "animal": item["animal"],
                                "status": "reported", "matched_channels": group_entry["matched_channels"],
                                "expected_channels": group_entry["expected_channels"],
                                "coverage_fraction": group_entry["coverage_fraction_of_expected"]})
                            for arm in arms:
                                for metric in ("mse", "mae"):
                                    value = group_entry["arms"][arm].get(metric)
                                    if value is not None:
                                        animal_losses.setdefault(item["animal"], {}).setdefault(
                                            arm, {}).setdefault(metric, []).append(float(value))
                        animal_means = {}
                        for animal in eligible:
                            by_arm = animal_losses.get(animal, {})
                            animal_means[animal] = {
                                arm: {metric: (float(np.mean(by_arm.get(arm, {}).get(metric, [])))
                                               if by_arm.get(arm, {}).get(metric) else None)
                                      for metric in ("mse", "mae")}
                                for arm in arms
                            }
                        pairings = [("input_gain_primary", "offset_only"),
                                    ("input_gain_primary", "drift_nuisance_control"),
                                    ("input_gain_primary", "phase_template_control"),
                                    ("input_gain_primary", "five_coefficient_flexibility_reference")]
                        if analysis_key == "secondary":
                            pairings = [("input_block_gain", "offset_only")]
                        contrasts = {}
                        for treatment, control in pairings:
                            relative = []
                            undefined = []
                            for animal in eligible:
                                cell = animal_means.get(animal, {})
                                denominator = cell.get(control, {}).get("mse")
                                numerator = cell.get(treatment, {}).get("mse")
                                if denominator is None or numerator is None or denominator == 0:
                                    undefined.append(animal)
                                else:
                                    relative.append((animal, (denominator - numerator) / denominator))
                            values = [value for _, value in relative]
                            contrasts[f"{treatment}_vs_{control}"] = {
                                "eligible_animal_denominator": len(eligible),
                                "defined_animal_count": len(values), "undefined_animal_ids": undefined,
                                "positive_fraction_all_eligible": (sum(value > 0 for value in values) / len(eligible)
                                                                    if eligible else None),
                                "median_relative_mse_reduction_defined": float(np.median(values)) if values else None,
                                "range_defined": [float(min(values)), float(max(values))] if values else None,
                                "animal_relative_values": [{"animal": animal, "value": value}
                                                           for animal, value in relative],
                                "convention": "descriptive reused-cohort effect size only; undefined stay in denominator; no population p/CI",
                            }
                        key = f"{analysis_key}/{calibration}/{assessment}/{group}"
                        scenario_summary[key] = {
                            "animal_loss_means": animal_means,
                            "eligible_animal_ids": eligible,
                            "record_coverage": record_coverage,
                            "contrasts": contrasts,
                        }
        if scenario == "primary20":
            recency_arms = next((item["recency_paired_far"].get("arms", [])
                                 for item in selected if item["recency_paired_far"].get("arms")), [])
            for anesthesia in strata:
                rows = [item for item in selected if int(item["anesthesia"]) == anesthesia]
                eligible = sorted({item["animal"] for item in rows}, key=int)
                for group in groups:
                    animal_losses: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {}
                    coverage = []
                    for item in rows:
                        recency = item["recency_paired_far"]
                        group_entry = recency.get("groups", {}).get(group)
                        if group_entry is None:
                            coverage.append({"sample_id": item["sample_id"], "animal": item["animal"],
                                             "status": recency["status"], "matched_channels": 0,
                                             "expected_channels": None, "coverage_fraction": None})
                            continue
                        coverage.append({
                            "sample_id": item["sample_id"], "animal": item["animal"],
                            "status": recency["status"],
                            "matched_channels": group_entry["matched_channels"],
                            "expected_channels": group_entry["expected_channels"],
                            "coverage_fraction": group_entry["coverage_fraction_of_expected"],
                            "valid_far_frames_min_max": group_entry["valid_far_frames_min_max"],
                        })
                        for arm in recency_arms:
                            arm_result = group_entry["arms"][arm]
                            if arm_result["status"] != "scored":
                                continue
                            for calibration in ("early", "recent"):
                                for metric in ("mse", "mae"):
                                    value = arm_result[calibration][metric]
                                    if value is not None:
                                        animal_losses.setdefault(item["animal"], {}).setdefault(
                                            arm, {}).setdefault(calibration, {}).setdefault(metric, []).append(
                                                float(value))
                    animal_means = {}
                    for animal in eligible:
                        animal_means[animal] = {}
                        for arm in recency_arms:
                            animal_means[animal][arm] = {}
                            for calibration in ("early", "recent"):
                                metrics = animal_losses.get(animal, {}).get(arm, {}).get(calibration, {})
                                animal_means[animal][arm][calibration] = {
                                    metric: float(np.mean(metrics[metric])) if metrics.get(metric) else None
                                    for metric in ("mse", "mae")
                                }
                    arm_stability = {}
                    for arm in recency_arms:
                        relative = []
                        mae_relative = []
                        undefined = []
                        mae_undefined = []
                        for animal in eligible:
                            early = animal_means[animal][arm]["early"]
                            recent = animal_means[animal][arm]["recent"]
                            early_mse, recent_mse = early["mse"], recent["mse"]
                            if early_mse is None or recent_mse is None or early_mse == 0:
                                undefined.append(animal)
                            else:
                                relative.append((animal, (recent_mse - early_mse) / early_mse))
                            early_mae, recent_mae = early["mae"], recent["mae"]
                            if early_mae is None or recent_mae is None or early_mae == 0:
                                mae_undefined.append(animal)
                            else:
                                mae_relative.append((animal, (recent_mae - early_mae) / early_mae))
                        values = [value for _, value in relative]
                        arm_stability[arm] = {
                            "eligible_animal_denominator": len(eligible),
                            "defined_mse_animal_count": len(values),
                            "undefined_mse_animal_ids": undefined,
                            "undefined_mae_animal_ids": mae_undefined,
                            "median_signed_relative_mse_difference_defined": float(np.median(values)) if values else None,
                            "median_absolute_relative_mse_difference_defined": float(np.median(np.abs(values))) if values else None,
                            "fraction_within_plus_minus_5pct_all_eligible": (
                                sum(abs(value) <= 0.05 for value in values) / len(eligible) if eligible else None),
                            "mse_relative_difference_range_defined": [float(min(values)), float(max(values))] if values else None,
                            "animal_relative_mse_differences_recent_vs_early": [
                                {"animal": animal, "value": value} for animal, value in relative],
                            "animal_mae_means": {
                                animal: {"early": animal_means[animal][arm]["early"]["mae"],
                                         "recent": animal_means[animal][arm]["recent"]["mae"]}
                                for animal in eligible},
                            "animal_relative_mae_differences_recent_vs_early": [
                                {"animal": animal, "value": value} for animal, value in mae_relative],
                            "interpretation": "Descriptive within-reused-cohort stability convention only; not formal equivalence.",
                        }
                    scenario_summary[f"recency_paired_far/{anesthesia}/{group}"] = {
                        "eligible_animal_ids": eligible,
                        "animal_loss_means": animal_means,
                        "record_coverage": coverage,
                        "arms": arm_stability,
                        "paired_support_rule": "same target animal, same far truth/time mask, and joint early/recent supported channel set across every listed arm",
                    }
        summary[scenario] = scenario_summary
    return summary


def _case_arrays_npz(arrays: dict) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def _run_cases(input_data: InputArchive, scenario_names: list[str], output_path: Path,
               run_kind: str) -> dict:
    if output_path.exists():
        raise FileExistsError(f"output archive already exists and is immutable: {output_path.name}")
    protocol = read_json(PROTOCOL_PATH)
    case_index = []
    record_metas = []
    archive_members = []
    with tarfile.open(output_path, "w:") as archive:
        # Establish the durable archive before any record-level fit starts.
        archive_members.append(add_tar_bytes(archive, "run_state.json",
                                             canonical_json({"state": "INCOMPLETE", "run_kind": run_kind})))
        repeat_audit = audit_repeat_weighting(input_data)
        archive_members.append(add_tar_bytes(
            archive, "audits/representative_anesthesia0_repeat_weighting.json",
            canonical_json(repeat_audit)))
        for scenario in scenario_names:
            scenario_rows = selected_rows(input_data, scenario)
            rows = scenario_rows
            smoke_ids = {"primary20": {"1", "9"}, "row_clock_all24_far_only": {"3"}}
            if run_kind == "smoke":
                rows = [row for row in scenario_rows if row["sample_id"] in smoke_ids[scenario]]
            for row in rows:
                key = f"{scenario}/sample_{row['sample_id']}"
                try:
                    arrays, meta = _primary_case(input_data, protocol, scenario, row, scenario_rows)
                    arrays_payload = _case_arrays_npz(arrays)
                    meta_payload = json.dumps(as_builtin(meta), ensure_ascii=False, sort_keys=True,
                                              allow_nan=False, separators=(",", ":")).encode("utf-8")
                    array_name = f"cases/{key}.npz"
                    meta_name = f"cases/{key}.json"
                    archive_members.append(add_tar_bytes(archive, array_name, arrays_payload))
                    archive_members.append(add_tar_bytes(archive, meta_name, meta_payload))
                    case_index.append({"case_key": key, "arrays_path": array_name,
                                       "arrays_bytes": len(arrays_payload), "arrays_sha256": sha256_bytes(arrays_payload),
                                       "metadata_path": meta_name, "metadata_bytes": len(meta_payload),
                                       "metadata_sha256": sha256_bytes(meta_payload)})
                    record_metas.append(_compact_record_result(meta))
                    state = {"state": "INCOMPLETE", "run_kind": run_kind,
                             "completed_case_count": len(case_index), "last_case": key}
                    archive_members.append(add_tar_bytes(
                        archive, f"progress/{len(case_index):04d}.json", canonical_json(state)))
                except Exception as error:
                    failure = {"case_key": key, "exception_type": type(error).__name__, "message": str(error)}
                    archive_members.append(add_tar_bytes(archive, "run_failure.json", canonical_json(failure)))
                    raise
        results = _comparison_summary(record_metas)
        report = {"schema": "toyoshima_gain_kernel_run_results_v1", "run_kind": run_kind,
                  "case_count": len(case_index), "scenario_case_counts": {
                      scenario: sum(item["scenario"] == scenario for item in record_metas)
                      for scenario in scenario_names},
                  "record_results": record_metas, "animal_level_summary": results,
                  "repeat_weighting_audit": repeat_audit,
                  "d4_design_audit": design_audit(protocol),
                  "analysis_limits": protocol["discriminating_predictions_and_limits"]["hard_limits"]}
        report_payload = json.dumps(as_builtin(report), ensure_ascii=False, sort_keys=True,
                                    allow_nan=False, indent=2).encode("utf-8") + b"\n"
        case_index_payload = json.dumps(case_index, sort_keys=True, indent=2).encode("utf-8") + b"\n"
        archive_members.append(add_tar_bytes(archive, "reports/results.json", report_payload))
        archive_members.append(add_tar_bytes(archive, "reports/case_index.json", case_index_payload))
        archive_members.append(add_tar_bytes(
            archive, "run_state_complete.json",
            canonical_json({"state": "COMPLETE", "run_kind": run_kind, "case_count": len(case_index)})))
        completion = {"schema": "toyoshima_gain_kernel_evidence_completion_v1",
                      "state": "COMPLETE", "run_kind": run_kind, "case_count": len(case_index),
                      "member_count_before_completion": len(archive_members),
                      "case_members": case_index, "member_sha256_index": archive_members,
                      "results_sha256": sha256_bytes(report_payload),
                      "case_index_sha256": sha256_bytes(case_index_payload)}
        add_tar_bytes(archive, "completion_manifest.json", canonical_json(completion))
    result = {"state": "COMPLETE", "run_kind": run_kind, "case_count": len(case_index),
              "archive_path": output_path.name, "archive_bytes": output_path.stat().st_size,
              "archive_sha256": sha256_file(output_path),
              "scenario_case_counts": {scenario: sum(item["scenario"] == scenario for item in record_metas)
                                        for scenario in scenario_names}}
    return result


def _verify_evidence_archive(path: Path, expected_sha: str | None = None,
                             external_index: list[dict] | None = None) -> tuple[tarfile.TarFile, dict]:
    if expected_sha and sha256_file(path) != expected_sha:
        raise ValueError("evidence archive SHA-256 mismatch")
    tar = tarfile.open(path, "r:")
    members = {member.name: member for member in tar.getmembers() if member.isfile()}
    completion_member = members.get("completion_manifest.json")
    if completion_member is None:
        raise ValueError("evidence archive lacks completion manifest")
    completion = json.loads(tar.extractfile(completion_member).read())
    if completion.get("state") != "COMPLETE":
        raise ValueError("evidence archive is incomplete")
    internal_index = completion.get("member_sha256_index", [])
    if len(internal_index) != int(completion.get("member_count_before_completion", -1)):
        raise ValueError("internal member SHA index count mismatch")
    indexed_names = [item["path"] for item in internal_index]
    if len(indexed_names) != len(set(indexed_names)) or set(indexed_names) | {"completion_manifest.json"} != set(members):
        raise ValueError("internal member SHA index does not enumerate the archive")
    for item in internal_index:
        member = members.get(item["path"])
        if member is None:
            raise ValueError(f"missing indexed evidence member {item['path']}")
        payload = tar.extractfile(member).read()
        if len(payload) != int(item["bytes"]) or sha256_bytes(payload) != item["sha256"]:
            raise ValueError(f"indexed evidence member hash mismatch: {item['path']}")
    for name, expected_hash in (("reports/results.json", completion["results_sha256"]),
                                ("reports/case_index.json", completion["case_index_sha256"])):
        if sha256_bytes(_member_bytes(tar, name)) != expected_hash:
            raise ValueError(f"completion report hash mismatch: {name}")
    for item in completion["case_members"]:
        for path_key, bytes_key, sha_key in (("arrays_path", "arrays_bytes", "arrays_sha256"),
                                             ("metadata_path", "metadata_bytes", "metadata_sha256")):
            member = members.get(item[path_key])
            if member is None:
                raise ValueError(f"missing case member {item[path_key]}")
            payload = tar.extractfile(member).read()
            if len(payload) != int(item[bytes_key]) or sha256_bytes(payload) != item[sha_key]:
                raise ValueError(f"case member hash mismatch: {item[path_key]}")
    if external_index is not None:
        external_by_name = {item["path"]: item for item in external_index}
        if set(external_by_name) != set(members) or len(external_by_name) != len(external_index):
            raise ValueError("external archive member index does not enumerate the archive")
        for name, item in external_by_name.items():
            payload = _member_bytes(tar, name)
            if len(payload) != int(item["bytes"]) or sha256_bytes(payload) != item["sha256"]:
                raise ValueError(f"external archive member hash mismatch: {name}")
    return tar, completion


def _member_bytes(tar: tarfile.TarFile, name: str) -> bytes:
    member = tar.getmember(name)
    handle = tar.extractfile(member)
    if handle is None:
        raise ValueError(f"cannot read evidence member {name}")
    return handle.read()


def _recompute_primary(arrays: dict, meta: dict) -> dict[str, np.ndarray]:
    names = arrays["names"].astype(str).tolist()
    input_beta = arrays["src_input_beta"]
    input_intercept = arrays["src_input_intercept"]
    phase_beta = arrays["src_phase_beta"]
    phase_intercept = arrays["src_phase_intercept"]
    output = {}
    primary = meta["scenario"] == "primary20"
    # The all24 far-only sensitivity stores no near window, so near must not be
    # looked up there. Mirror the producer's scored-window inventory exactly.
    if primary:
        specs = [("early", "near", "pred_early_near", "known_near"),
                 ("early", "far", "pred_early_far", "known_far"),
                 ("recent", "far", "pred_recent_far", "known_far")]
    else:
        specs = [("early", "far", "pred_early_far", "known_far")]
    for cal_name, assess_name, pred_name, known_name in specs:
        known = arrays[known_name]
        drift, U, phase = known[:, 0], known[:, 1:6], known[:, 11:17]
        pred = np.full((6, len(known), len(names)), np.nan)
        channel_fits = meta["target_fits_by_channel"][cal_name]
        for channel, name in enumerate(names):
            if not np.isfinite(input_beta[channel]).all() or not np.isfinite(input_intercept[channel]):
                continue
            beta = input_beta[channel]
            A = input_intercept[channel] + drift * beta[0]
            K = U @ beta[1:]
            shared = A + K
            fits = channel_fits[channel]
            for arm_index, arm in enumerate(INPUT_ARM_NAMES):
                fit = fits.get(arm, {})
                if fit.get("status") != "fitted":
                    continue
                if arm == "shared_input_only":
                    pred[arm_index, :, channel] = shared
                elif arm == "phase_template_control":
                    if not np.isfinite(phase_beta[channel]).all() or not np.isfinite(phase_intercept[channel]):
                        continue
                    pb = phase_intercept[channel] + drift * phase_beta[channel, 0]
                    P = phase @ phase_beta[channel, 1:]
                    pred[arm_index, :, channel] = _apply_correction(pb + P, P, fit)
                elif arm == "offset_only":
                    pred[arm_index, :, channel] = _apply_correction(shared, None, fit)
                elif arm == "input_gain_primary":
                    pred[arm_index, :, channel] = _apply_correction(shared, K, fit)
                elif arm == "drift_nuisance_control":
                    pred[arm_index, :, channel] = _apply_correction(shared, drift, fit)
                else:
                    pred[arm_index, :, channel] = _apply_correction(shared, U, fit)
        output[pred_name] = pred
    return output


def _recompute_secondary(arrays: dict, meta: dict) -> dict[str, np.ndarray]:
    names = arrays["names"].astype(str).tolist()
    beta = arrays["src_joint_beta"]
    intercept = arrays["src_joint_intercept"]
    primary = meta["scenario"] == "primary20"
    partitions = [("near", "secondary_early_near")] if primary else []
    partitions.append(("far", "secondary_early_far"))
    output = {}
    for partition, predkey in partitions:
        history = arrays[f"s_{partition}_history"]
        common = arrays[f"s_{partition}_common"]
        prediction = np.full((3, len(common), len(names)), np.nan)
        for channel in range(len(names)):
            if not np.isfinite(beta[channel]).all() or not np.isfinite(intercept[channel]):
                continue
            x = np.column_stack((history[:, channel, :], common))
            b = beta[channel]
            A = x[:, :6] @ b[:6] + x[:, 6] * b[6] + intercept[channel]
            Q = x[:, 7:12] @ b[7:12]
            base = A + Q
            fits = meta["secondary_fits_by_channel"][channel]
            for arm_index, arm in enumerate(SECONDARY_ARM_NAMES):
                fit = fits.get(arm, {})
                if fit.get("status") != "fitted":
                    continue
                if arm == "shared_AR_level":
                    prediction[arm_index, :, channel] = base
                elif arm == "offset_only":
                    prediction[arm_index, :, channel] = _apply_correction(base, None, fit)
                else:
                    prediction[arm_index, :, channel] = _apply_correction(base, Q, fit)
        output[predkey] = prediction
    return output


def recompute_evidence(evidence_path: Path) -> dict:
    protocol, freeze = verify_protocol_and_freeze()
    input_data = InputArchive()
    manifest_name = "smoke_run_manifest.json" if evidence_path.name.startswith("smoke_") else "run_manifest.json"
    external = read_json(ROOT / manifest_name)
    if external.get("freeze_manifest_sha256") != sha256_file(FREEZE_PATH):
        raise ValueError("external run manifest does not match the freeze manifest")
    if external.get("input_archive_sha256") != sha256_file(INPUT_TAR):
        raise ValueError("external run manifest does not match inputs.tar")
    tar, completion = _verify_evidence_archive(
        evidence_path, external["run"]["archive_sha256"], external["archive_member_index"])
    index = json.loads(_member_bytes(tar, "reports/case_index.json"))
    if canonical_json(index) != canonical_json(completion["case_members"]):
        raise ValueError("evidence case index and completion manifest disagree")
    if len(index) != int(completion["case_count"]):
        raise ValueError("evidence case index and completion count disagree")
    recomputed_records = []
    for entry in index:
        array_bytes = _member_bytes(tar, entry["arrays_path"])
        meta_bytes = _member_bytes(tar, entry["metadata_path"])
        if sha256_bytes(array_bytes) != entry["arrays_sha256"] or sha256_bytes(meta_bytes) != entry["metadata_sha256"]:
            raise ValueError(f"case index hash mismatch: {entry['case_key']}")
        meta = json.loads(meta_bytes)
        with np.load(io.BytesIO(array_bytes), allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        generated = _recompute_primary(arrays, meta)
        generated.update(_recompute_secondary(arrays, meta))
        maximum_difference = 0.0
        for key, expected in generated.items():
            actual = arrays[key]
            if not np.array_equal(np.isnan(expected), np.isnan(actual)):
                raise ValueError(f"saved/recomputed NaN masks differ in {entry['case_key']} {key}")
            finite = np.isfinite(expected)
            if finite.any():
                difference = float(np.max(np.abs(expected[finite] - actual[finite])))
                maximum_difference = max(maximum_difference, difference)
                if not np.allclose(expected[finite], actual[finite], rtol=1e-11, atol=1e-12):
                    raise ValueError(f"saved/recomputed predictions differ in {entry['case_key']} {key}")
        recomputed_records.append({"case_key": entry["case_key"], "maximum_prediction_difference": maximum_difference})
    stored_report = json.loads(_member_bytes(tar, "reports/results.json"))
    if stored_report["case_count"] != len(recomputed_records):
        raise ValueError("results case count differs from recomputed evidence")
    recomputed_summaries = _verify_saved_metrics(tar, index, protocol)
    if canonical_json(stored_report["record_results"]) != canonical_json(recomputed_summaries):
        raise ValueError("record-level summaries differ after recomputation")
    if canonical_json(stored_report["animal_level_summary"]) != canonical_json(_comparison_summary(recomputed_summaries)):
        raise ValueError("animal-level contrasts differ after recomputation")
    if canonical_json(stored_report["d4_design_audit"]) != canonical_json(design_audit(protocol)):
        raise ValueError("stored D4 command-only audit differs from technical recomputation")
    repeat_audit = json.loads(_member_bytes(tar, "audits/representative_anesthesia0_repeat_weighting.json"))
    if canonical_json(stored_report["repeat_weighting_audit"]) != canonical_json(repeat_audit):
        raise ValueError("repeat-weighting audit differs from its archived report")
    tar.close()
    input_data.close()
    return {"status": "recomputed_without_refitting", "case_count": len(recomputed_records),
            "maximum_prediction_difference": max((item["maximum_prediction_difference"] for item in recomputed_records), default=0.0),
            "evidence_sha256": sha256_file(evidence_path), "input_archive_sha256": sha256_file(INPUT_TAR),
            "freeze_manifest_sha256": sha256_file(FREEZE_PATH),
            "external_member_index_verified": True,
            "portability": "replayed from archived input bundle, current code/protocol, and evidence only"}


def _verify_saved_metrics(tar: tarfile.TarFile, index: list[dict], protocol: dict) -> list[dict]:
    min_assess = int(protocol["primary_input_only_readout"]["minimum_support"]["target_assessment_valid_frames_per_record_channel"])
    summaries = []
    for entry in index:
        payload = _member_bytes(tar, entry["arrays_path"])
        meta = json.loads(_member_bytes(tar, entry["metadata_path"]))
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        recomputed = _case_metrics(arrays, arrays["names"].astype(str).tolist(), meta["channels"],
                                   meta["scenario"] == "primary20", min_assess)
        for label, description in recomputed["ASEL_ASER_descriptive"].items():
            description["record_context"] = meta["metrics"]["ASEL_ASER_descriptive"][label]["record_context"]
        if canonical_json(recomputed) != canonical_json(meta["metrics"]):
            raise ValueError(f"saved per-channel/ASEL/ASER metrics differ after recomputation: {entry['case_key']}")
        recomputed_meta = dict(meta)
        recomputed_meta["metrics"] = recomputed
        summaries.append(_compact_record_result(recomputed_meta))
    return summaries


def create_external_artifact_manifest(path: Path, run_result: dict) -> dict:
    input_index = read_json(INPUT_INDEX)
    archive_path = ROOT / run_result["archive_path"]
    member_index = []
    with tarfile.open(archive_path, "r:") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError(f"cannot hash archive member {member.name}")
            payload = handle.read()
            member_index.append({"path": member.name, "bytes": len(payload),
                                 "sha256": sha256_bytes(payload)})
    manifest = {
        "schema": "toyoshima_gain_kernel_run_manifest_v1",
        "run": run_result,
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "freeze_manifest_sha256": sha256_file(FREEZE_PATH),
        "implementation_sha256": sha256_file(ROOT / "gain_experiment.py"),
        "pure_core_sha256": sha256_file(ROOT / "pure_core.py"),
        "input_archive_sha256": input_index["archive_sha256"],
        "input_archive_index_sha256": sha256_file(INPUT_INDEX),
        "archive_member_index": member_index,
    }
    write_json(path, manifest)
    return manifest


def create_portable_replay(evidence_path: Path) -> dict:
    verify_protocol_and_freeze()
    manifest_name = "smoke_run_manifest.json" if evidence_path.name.startswith("smoke_") else "run_manifest.json"
    source_evidence = evidence_path if evidence_path.is_file() else ROOT / evidence_path
    source_manifest = ROOT / manifest_name
    external = read_json(source_manifest)
    if sha256_file(source_evidence) != external["run"]["archive_sha256"]:
        raise ValueError("portable replay source evidence hash differs from its run manifest")
    destination = ROOT / "portable_replay"
    if destination.exists():
        raise FileExistsError("portable replay directory already exists; do not overwrite it")
    destination.mkdir()
    # Copy the ACTUAL freeze-bound artifacts under the names this code resolves
    # (v2 constants), otherwise a replay inside the portable directory would look
    # for stale v1 filenames and fail its own hash guards.
    # SUPERSEDED_FREEZE is hashed by verify_protocol_and_freeze(), so the portable
    # bundle must carry it or an isolated replay fails its own guard.
    for filename in (INPUT_TAR.name, INPUT_INDEX.name, PROTOCOL_PATH.name,
                     "gain_experiment.py", "pure_core.py", FREEZE_PATH.name,
                     "metadata_feasibility.json", PREFIT_AUDIT_PATH.name,
                     PREFIT_REPAIR_PATH.name, SUPERSEDED_FREEZE.name):
        shutil.copyfile(ROOT / filename, destination / filename)
    shutil.copyfile(source_evidence, destination / source_evidence.name)
    shutil.copyfile(source_manifest, destination / manifest_name)
    return {"status": "portable_copy_created", "directory": "portable_replay",
            "evidence_archive": source_evidence.name, "evidence_sha256": external["run"]["archive_sha256"],
            "input_archive_sha256": external["input_archive_sha256"],
            "external_member_index_count": len(external["archive_member_index"]),
            "original_tree_required_for_replay": False}


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare-inputs")
    prepare.add_argument("--source-root", type=Path, default=OLD_DEFAULT)
    sub.add_parser("preflight")
    sub.add_parser("freeze")
    sub.add_parser("audit-design")
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--output", type=Path, default=ROOT / "smoke_v2_evidence.tar")
    run = sub.add_parser("run")
    run.add_argument("--output", type=Path, default=ROOT / "evidence_v2.tar")
    recompute = sub.add_parser("recompute")
    recompute.add_argument("--evidence", type=Path, default=ROOT / "evidence_v2.tar")
    portable = sub.add_parser("portable")
    portable.add_argument("--evidence", type=Path, default=ROOT / "evidence_v2.tar")
    args = parser.parse_args()
    if args.command == "prepare-inputs":
        result = prepare_inputs(args.source_root)
    elif args.command == "preflight":
        protocol, _ = verify_protocol_and_freeze(allow_unfrozen=True)
        data = InputArchive()
        result = preflight(data)
        data.close()
        write_json(PREFIT_AUDIT_PATH, result)
    elif args.command == "freeze":
        result = create_freeze()
    elif args.command == "audit-design":
        protocol, _ = verify_protocol_and_freeze()
        result = design_audit(protocol)
        write_json(ROOT / "d4_design_audit.json", result)
    elif args.command in ("smoke", "run"):
        verify_protocol_and_freeze()
        data = InputArchive()
        scenario_names = ["primary20", "row_clock_all24_far_only"]
        run_result = _run_cases(data, scenario_names, args.output, args.command)
        data.close()
        manifest_path = ROOT / ("smoke_run_manifest.json" if args.command == "smoke" else "run_manifest.json")
        result = create_external_artifact_manifest(manifest_path, run_result)
    elif args.command == "portable":
        result = create_portable_replay(args.evidence)
    else:
        result = recompute_evidence(args.evidence)
    print(json.dumps(as_builtin(result), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    cli()
