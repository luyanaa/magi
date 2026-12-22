"""Shared constants, SHA pins, geometry-only parcellation, and causal standardization for Z-External-E1 (ZAPBench)."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.vq import kmeans2

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path.home() / "Library" / "Caches" / "magi-zapbench"

PROTOCOL_PATH = REPO_ROOT / "results" / "magi_hg" / "z_external_e1_zapbench_v1_protocol.json"
RESULTS_PATH = REPO_ROOT / "results" / "magi_hg" / "z_external_e1_zapbench_v1_results.json"
VALIDATION_PATH = REPO_ROOT / "results" / "magi_hg" / "z_external_e1_zapbench_v1_validation.json"
SCORE_PATH = REPO_ROOT / "results" / "magi_hg" / "z_external_e1_zapbench_v1_score.json"

SCHEMA_PROTOCOL = "magi_hg.z_external_e1_zapbench.protocol.v1"
SCHEMA_RESULTS = "magi_hg.z_external_e1_zapbench.results.v1"
SCHEMA_VALIDATION = "magi_hg.z_external_e1_zapbench.validation.v1"
SCHEMA_SCORE = "magi_hg.z_external_e1_zapbench.score.v1"

CONDITIONS: tuple[str, ...] = ("00", "01", "02", "04", "05", "06", "07", "08")
CONDITION_NAMES: dict[str, str] = {
    "00": "gain",
    "01": "dots",
    "02": "flash",
    "04": "turning",
    "05": "position",
    "06": "open loop",
    "07": "rotation",
    "08": "dark",
}
FORBIDDEN_CONDITION_ID = "03"
FORBIDDEN_CONDITION_NAME = "taxis"

N_ANCHORS = 38
N_PROBES = 19
N_TOTAL = N_ANCHORS + N_PROBES
VOXEL_SCALE_UM = (0.406, 0.406, 4.0)
GEOMETRY_SEEDS: dict[str, int] = {
    "primary": 20261222,
    "sensitivity": 20261223,
}
GEOMETRY_ORDER: tuple[str, ...] = ("primary", "sensitivity")
SLICE_KEYS: tuple[str, ...] = ("primary_b180_m16", "sensitivity_b120_m16")
BACKBONE_NAME = "B1_a3_prefix_diag_r"

TRACK1_ARMS: tuple[str, ...] = ("A0", "A3", "A4", "A5a", "A5b", "A6")
TRACK1_K_GRID: tuple[int, ...] = (4, 8, 16, 24, 32, 38)
TRACK1_READOUTS: tuple[str, ...] = (
    "A7a_direct_ridge_prefix",
    "A7b_lag3_ridge_prefix",
    "A7_oracle_in_sample_ref",
)

TRACK2_TSELECT_ARMS: tuple[str, ...] = ("C5-A0", "C2-mis_full", "C5-A2", "C5-A1", "C5-C1")
TRACK2_TUTILIZE_ARMS: tuple[str, ...] = ("C5-B0", "C5-B1", "C5-B2")
TRACK2_ARMS: tuple[str, ...] = TRACK2_TSELECT_ARMS + TRACK2_TUTILIZE_ARMS
TRACK2_K_GRID: tuple[int, ...] = (16, 24, 32, 38)

GOVERNANCE_FLAGS: dict[str, Any] = {
    "scored": False,
    "promotion": "none",
    "rule_level_transfer_only": True,
    "zero_hyperparameter_retuning": True,
    "independent_animals": 1,
    "hnu1_deferred": True,
    "taxis_accessed": False,
    "network_downloads": 0,
}

PINNED_PARENT_SHAS: dict[str, str] = {
    "results/magi_hg/z_p0_c1_mismatch_attr_v1_protocol.json": "ad1080a49ea61a24954f62173f84b57aa5ef387f792d55272632adfc6716272d",
    "results/magi_hg/z_p0_c1_mismatch_attr_v1_results.json": "bf9890bf10e22d6a03edf9ec649de70344cc00cec95f2e726ad8e9ba4e8063c4",
    "results/magi_hg/z_p0_c2_mismatch_selection_v1_protocol.json": "4b8b50958849dbd8c6d8c617e9c0fa981e0ceebc60abd2a6140f21a685a000d5",
    "results/magi_hg/z_p0_c2_mismatch_selection_v1_results.json": "42efeadb8886a6ee2472b14eef58684a6940ebe986bf9ef6a3837185256cd02e",
    "results/magi_hg/z_p0_c5_stable_routing_v1_protocol.json": "e3042ea26fc6c578c6527cb4ea48bbab7b8a253814c48436e2f813e7734de592",
    "results/magi_hg/z_p0_c5_stable_routing_v1_results.json": "9e535a48427e69cfd4d4a8f0ddb246ca079d8fdb03641f26c02fcd3bd8a4092f",
    "results/magi_hg/z_external_e2_timeshift_v1_protocol.json": "c60fa9fc92d15ba0c57712217c8fe1d2f25ebc1757a31c40a52eb86060d66c90",
    "results/magi_hg/z_external_e2_timeshift_v1_results.json": "84574e1d493abc821ccf52f5aa175b05fb89decffe113fe4486c0e0c8ae122ef",
}

PINNED_PREREG_DOC_SHAS: dict[str, str] = {
    "docs/MAGI_HG_Z_EXTERNAL_E1_ZAPBENCH_DESIGN.zh-CN.md": "91e100ea3217b3f49b52277c461a70e33f0763c25e9bc073c84827420b9e2245",
    "docs/MAGI_HG_Z_EXTERNAL_E1_ZAPBENCH_EXPERIMENT_PLAN.zh-CN.md": "efdb50c974ed561ac43f55937fbd7162c5093cf8386a751416c5c2962b94ce43",
}

PINNED_CACHE_SHAS: dict[str, str] = {
    "z1-20240930-dev/manifest.json": "1929727adb72971848e86d7cd584a3aa96bf224af7dd66e36d8a506e81c1042b",
    "z1-20240930-independent-probes.npz": "9486aaf8682ad131743c1259b37fcffbe0da6131034a946a4819438f208430fb",
    "segmentation-20240930.json": "ef8940e36096d076bec97611366bcf55e73f6db7965f1ad97453be56d252d88a",
}
PINNED_CONTRACT_SHA256 = "1dfb065d3ec61ce18b6fe41141b1cf3cc5794b57b25a4761f84ebeac01168fb0"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def write_json_strict(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def check_json_no_nonfinite_tokens(path: Path) -> dict[str, Any]:
    def _bad_const(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant in {path}: {tok}")

    raw = path.read_text(encoding="utf-8")
    json.loads(raw, parse_constant=_bad_const)
    return {"path": str(path), "no_nonfinite_tokens": True}


def compute_protocol_body_sha256(protocol: dict[str, Any]) -> str:
    body = {k: v for k, v in protocol.items() if k != "protocol_body_sha256"}
    return canonical_json_sha256(body)


def verify_parent_and_cache_pins(repo_root: Path = REPO_ROOT, cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    """Verify all 8 Z-MAP parent JSON SHAs, 2 pre-reg doc SHAs, 3 cache files, contract SHA, and 8 dev .npy SHAs."""
    parent_checks: dict[str, dict[str, Any]] = {}
    for rel, expected in PINNED_PARENT_SHAS.items():
        p = repo_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing Z-MAP parent file: {p}")
        got = sha256_file(p)
        if got != expected:
            raise ValueError(f"Parent SHA mismatch for {rel}: got {got}, expected {expected}")
        parent_checks[rel] = {"expected": expected, "actual": got, "match": True}

    doc_checks: dict[str, dict[str, Any]] = {}
    for rel, expected in PINNED_PREREG_DOC_SHAS.items():
        p = repo_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing pre-registration doc: {p}")
        got = sha256_file(p)
        if got != expected:
            raise ValueError(f"Pre-reg doc SHA mismatch for {rel}: got {got}, expected {expected}")
        doc_checks[rel] = {"expected": expected, "actual": got, "match": True}

    cache_checks: dict[str, dict[str, Any]] = {}
    for rel, expected in PINNED_CACHE_SHAS.items():
        p = cache_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing ZAPBench cache file: {p}")
        got = sha256_file(p)
        if got != expected:
            raise ValueError(f"Cache SHA mismatch for {rel}: got {got}, expected {expected}")
        cache_checks[rel] = {"expected": expected, "actual": got, "match": True}

    dev_dir = cache_dir / "z1-20240930-dev"
    dev_files = sorted(p.name for p in dev_dir.iterdir())
    if any(FORBIDDEN_CONDITION_ID in nm or FORBIDDEN_CONDITION_NAME in nm.lower() for nm in dev_files):
        raise ValueError(f"Forbidden holdout condition found in dev cache dir: {dev_files}")

    man = json.loads((dev_dir / "manifest.json").read_text(encoding="utf-8"))
    contract_sha = str(man.get("contract_sha256", ""))
    if contract_sha != PINNED_CONTRACT_SHA256:
        raise ValueError(f"contract_sha256 mismatch: got {contract_sha}, expected {PINNED_CONTRACT_SHA256}")

    dev_conds = man["contract"]["development_conditions"]
    if len(dev_conds) != len(CONDITIONS):
        raise ValueError(f"Unexpected development condition count: {len(dev_conds)}")
    for entry in dev_conds:
        if str(entry["name"]).lower() == FORBIDDEN_CONDITION_NAME or int(entry["index"]) == int(FORBIDDEN_CONDITION_ID):
            raise ValueError(f"Forbidden holdout condition in manifest: {entry}")
    reserved_names = [str(r["name"]).lower() for r in man["contract"].get("reserved_conditions", [])]
    if FORBIDDEN_CONDITION_NAME not in reserved_names:
        raise ValueError(f"Expected reserved taxis declaration in manifest, got: {reserved_names}")

    dev_npy_shas: dict[str, str] = {}
    trace_audit = man["trace_audit"]
    for cid in CONDITIONS:
        cname = CONDITION_NAMES[cid]
        npy_path = dev_dir / f"{cid}.npy"
        if not npy_path.is_file():
            raise FileNotFoundError(f"Missing dev condition array: {npy_path}")
        expected_arr_sha = str(trace_audit[cname]["array_sha256"])
        arr = np.load(npy_path, allow_pickle=False)
        arr_sha = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
        if arr_sha != expected_arr_sha:
            raise ValueError(f"Dev array SHA mismatch for {cid} ({cname}): got {arr_sha}, expected {expected_arr_sha}")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite values in dev array {cid} ({cname})")
        dev_npy_shas[cid] = arr_sha

    with np.load(cache_dir / "z1-20240930-independent-probes.npz", allow_pickle=False) as z:
        keys = sorted(z.files)
        if FORBIDDEN_CONDITION_ID in keys:
            raise ValueError(f"Forbidden condition '{FORBIDDEN_CONDITION_ID}' present in probes npz: {keys}")
        pman = json.loads(str(z["manifest"]))
        p_arr_shas = pman["array_sha256"]
        for cid in CONDITIONS:
            if cid not in keys:
                raise KeyError(f"Probe condition '{cid}' missing from npz keys: {keys}")
            arr = z[cid]
            got_p_sha = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
            exp_p_sha = str(p_arr_shas[cid])
            if got_p_sha != exp_p_sha:
                raise ValueError(f"Probe array SHA mismatch for {cid}: got {got_p_sha}, expected {exp_p_sha}")
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite values in probe array {cid}")

    return {
        "parent_shas": parent_checks,
        "prereg_doc_shas": doc_checks,
        "cache_shas": cache_checks,
        "contract_sha256": contract_sha,
        "dev_npy_array_sha256": dev_npy_shas,
        "probe_npz_array_sha256": {cid: str(p_arr_shas[cid]) for cid in CONDITIONS},
        "taxis_accessed": False,
        "network_downloads": 0,
        "all_verified": True,
    }


def load_zapbench_geometry_and_ids(cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    """Load 4096 anchor IDs, 512 probe IDs, verify zero overlap, and map 3D voxel centroids to microns."""
    man = json.loads((cache_dir / "z1-20240930-dev" / "manifest.json").read_text(encoding="utf-8"))
    anchor_ids = [int(x) for x in man["contract"]["channel_ids"]]
    if len(anchor_ids) != 4096 or len(set(anchor_ids)) != 4096:
        raise ValueError(f"Expected 4096 unique anchor IDs, got {len(anchor_ids)} / {len(set(anchor_ids))}")

    with np.load(cache_dir / "z1-20240930-independent-probes.npz", allow_pickle=False) as z:
        pman = json.loads(str(z["manifest"]))
    probe_ids = [int(x) for x in pman["contract"]["trace_ids"]]
    if len(probe_ids) != 512 or len(set(probe_ids)) != 512:
        raise ValueError(f"Expected 512 unique probe IDs, got {len(probe_ids)} / {len(set(probe_ids))}")

    overlap = set(anchor_ids) & set(probe_ids)
    if overlap:
        raise ValueError(f"Non-zero anchor/probe ID overlap: count={len(overlap)}")

    seg = json.loads((cache_dir / "segmentation-20240930.json").read_text(encoding="utf-8"))
    cx = seg["centroid_x"]
    cy = seg["centroid_y"]
    cz = seg["centroid_z"]
    sx, sy, sz = VOXEL_SCALE_UM

    def _to_xyz(ids: list[int]) -> np.ndarray:
        out = np.empty((len(ids), 3), dtype=np.float64)
        for i, tid in enumerate(ids):
            k = str(tid)
            if k not in cx or k not in cy or k not in cz:
                raise KeyError(f"Missing segmentation centroid for trace_id={k}")
            out[i, 0] = sx * float(cx[k])
            out[i, 1] = sy * float(cy[k])
            out[i, 2] = sz * float(cz[k])
        if not bool(np.all(np.isfinite(out))):
            raise ValueError("Non-finite 3D coordinates encountered")
        return out

    return {
        "anchor_ids": anchor_ids,
        "probe_ids": probe_ids,
        "anchor_xyz": _to_xyz(anchor_ids),
        "probe_xyz": _to_xyz(probe_ids),
        "overlap_count": 0,
        "segmentation_total_cells": int(len(cx)),
        "voxel_scale_um": list(VOXEL_SCALE_UM),
    }


def build_geometry_parcellation(
    anchor_xyz: np.ndarray,
    probe_xyz: np.ndarray,
    geom_seed: int,
    n_anchors: int = N_ANCHORS,
    n_probes: int = N_PROBES,
) -> dict[str, Any]:
    """Deterministic geometry-only 3D kmeans2 parcellation (never sees fluorescence activity)."""
    ax = np.asarray(anchor_xyz, dtype=np.float64)
    px = np.asarray(probe_xyz, dtype=np.float64)
    if ax.ndim != 2 or ax.shape[1] != 3 or px.ndim != 2 or px.shape[1] != 3:
        raise ValueError("Expected (N, 3) physical coordinate arrays")

    seed_i = int(geom_seed)
    anc_centroids, anc_labels = kmeans2(
        ax, int(n_anchors), iter=50, minit="++", missing="raise", seed=np.random.default_rng(seed_i)
    )
    prb_centroids, prb_labels = kmeans2(
        px, int(n_probes), iter=50, minit="++", missing="raise", seed=np.random.default_rng(seed_i + 100000)
    )
    anc_labels = np.asarray(anc_labels, dtype=np.int64)
    prb_labels = np.asarray(prb_labels, dtype=np.int64)
    anc_counts = np.bincount(anc_labels, minlength=int(n_anchors))
    prb_counts = np.bincount(prb_labels, minlength=int(n_probes))
    if int(anc_counts.min()) <= 0 or int(prb_counts.min()) <= 0:
        raise ValueError(
            f"Empty parcel produced for geom_seed={seed_i}: anc_min={int(anc_counts.min())}, prb_min={int(prb_counts.min())}"
        )

    assign_hash = hashlib.sha256(
        np.ascontiguousarray(anc_labels).tobytes() + np.ascontiguousarray(prb_labels).tobytes()
    ).hexdigest()

    return {
        "geom_seed": seed_i,
        "anchor_labels": anc_labels,
        "probe_labels": prb_labels,
        "anchor_centroids": np.asarray(anc_centroids, dtype=np.float64),
        "probe_centroids": np.asarray(prb_centroids, dtype=np.float64),
        "anchor_counts": {
            "min": int(anc_counts.min()),
            "median": float(np.median(anc_counts)),
            "max": int(anc_counts.max()),
            "per_parcel": [int(x) for x in anc_counts],
        },
        "probe_counts": {
            "min": int(prb_counts.min()),
            "median": float(np.median(prb_counts)),
            "max": int(prb_counts.max()),
            "per_parcel": [int(x) for x in prb_counts],
        },
        "assignment_sha256": assign_hash,
        "activity_free": True,
    }


def _aggregate_parcel_means(mat: np.ndarray, labels: np.ndarray, n_parcels: int) -> np.ndarray:
    t_len = int(mat.shape[0])
    out = np.empty((t_len, int(n_parcels)), dtype=np.float64)
    for k in range(int(n_parcels)):
        cols = labels == k
        if not bool(np.any(cols)):
            raise ValueError(f"Empty parcel {k} during aggregation")
        out[:, k] = np.mean(mat[:, cols], axis=1, dtype=np.float64)
    return out


def load_parceled_conditions(
    cache_dir: Path,
    parcellation: dict[str, Any],
    min_frames: int = 540,
) -> dict[str, np.ndarray]:
    """Load the 8 dev conditions (never 03 taxis) and aggregate into raw (T, 57) parcel-mean matrices."""
    dev_dir = cache_dir / "z1-20240930-dev"
    man = json.loads((dev_dir / "manifest.json").read_text(encoding="utf-8"))
    trace_audit = man["trace_audit"]
    anc_labels = np.asarray(parcellation["anchor_labels"], dtype=np.int64)
    prb_labels = np.asarray(parcellation["probe_labels"], dtype=np.int64)

    raw_by_cond: dict[str, np.ndarray] = {}
    with np.load(cache_dir / "z1-20240930-independent-probes.npz", allow_pickle=False) as z:
        pman = json.loads(str(z["manifest"]))
        p_arr_shas = pman["array_sha256"]
        for cid in CONDITIONS:
            if cid == FORBIDDEN_CONDITION_ID:
                raise RuntimeError("Attempted to access forbidden holdout condition 03 taxis")
            cname = CONDITION_NAMES[cid]
            anc_arr = np.load(dev_dir / f"{cid}.npy", allow_pickle=False)
            got_a_sha = hashlib.sha256(np.ascontiguousarray(anc_arr).tobytes()).hexdigest()
            if got_a_sha != str(trace_audit[cname]["array_sha256"]):
                raise ValueError(f"Dev array SHA mismatch during load for {cid} ({cname})")
            prb_arr = z[cid]
            got_p_sha = hashlib.sha256(np.ascontiguousarray(prb_arr).tobytes()).hexdigest()
            if got_p_sha != str(p_arr_shas[cid]):
                raise ValueError(f"Probe array SHA mismatch during load for {cid}")
            if anc_arr.shape[0] != prb_arr.shape[0] or anc_arr.shape[0] < int(min_frames):
                raise ValueError(f"Invalid shape for {cid}: anc={anc_arr.shape}, prb={prb_arr.shape}")
            if anc_arr.shape[1] != anc_labels.shape[0] or prb_arr.shape[1] != prb_labels.shape[0]:
                raise ValueError(f"Channel count mismatch for {cid}")
            anc_p = _aggregate_parcel_means(anc_arr.astype(np.float64), anc_labels, N_ANCHORS)
            prb_p = _aggregate_parcel_means(prb_arr.astype(np.float64), prb_labels, N_PROBES)
            raw_57 = np.ascontiguousarray(np.hstack([anc_p, prb_p]), dtype=np.float64)
            if not bool(np.all(np.isfinite(raw_57))):
                raise ValueError(f"Non-finite parceled matrix for {cid}")
            raw_by_cond[cid] = raw_57
    return raw_by_cond


def standardize_condition_causal(raw_57: np.ndarray, scale_stop: int = 60, tol: float = 1e-9) -> np.ndarray:
    """Strictly causal per-condition, per-parcel standardization using only [0, scale_stop)."""
    arr = np.asarray(raw_57, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != N_TOTAL or arr.shape[0] <= int(scale_stop):
        raise ValueError(f"Invalid shape for causal standardization: {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Non-finite input to standardize_condition_causal")
    pre = arr[: int(scale_stop)]
    mu = pre.mean(axis=0)
    sd = pre.std(axis=0)
    if not bool(np.all(sd >= float(tol))):
        raise ValueError(f"Constant parcel detected in [0, {scale_stop}): min_sd={float(np.min(sd))}")
    out = (arr - mu[None, :]) / sd[None, :]
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("Non-finite output from standardize_condition_causal")
    return out


def build_protocol_dict(repo_root: Path = REPO_ROOT, cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    """Assemble the complete frozen Z-External-E1 protocol copying Z-MAP hyperparameters verbatim."""
    pin_audit = verify_parent_and_cache_pins(repo_root=repo_root, cache_dir=cache_dir)

    p_c1 = json.loads((repo_root / "results/magi_hg/z_p0_c1_mismatch_attr_v1_protocol.json").read_text(encoding="utf-8"))
    p_c2 = json.loads((repo_root / "results/magi_hg/z_p0_c2_mismatch_selection_v1_protocol.json").read_text(encoding="utf-8"))
    p_c3 = json.loads((repo_root / "results/magi_hg/z_pool_gen3_c3_v1_protocol.json").read_text(encoding="utf-8"))
    p_c5 = json.loads((repo_root / "results/magi_hg/z_p0_c5_stable_routing_v1_protocol.json").read_text(encoding="utf-8"))

    # Copy exact frozen model parameters from Z-MAP archives (zero retuning)
    model_cfg = {
        "base_frozen_arm": "Z-MAP C3 D1 73-dim unidir (a_c2, q_c2_opt, r_d1) plus C1 A3 diagonal prefix-calibrated R",
        "standardization": "Per condition and parcel fixed [0,60) frame mean/SD (tol 1e-9); causal, zero cross-condition leakage.",
        "spectral_radius_cap": float(p_c3["model"]["spectral_radius_cap"]),
        "f_cap": float(p_c3["model"]["f_cap"]),
        "transient_sv_cap_h30": float(p_c3["model"]["transient_sv_cap_h30"]),
        "pop_ridge": float(p_c3["model"]["pop_ridge"]),
        "mem_pop_ridge": float(p_c3["model"]["mem_pop_ridge"]),
        "q_shrinkage": float(p_c3["model"]["q_shrinkage"]),
        "q_ridge": float(p_c3["model"]["q_ridge"]),
        "obs_noise_d57": float(p_c3["model"]["obs_noise_d57"]),
        "s1_cv": dict(p_c3["model"]["s1_cv"]),
        "mem_cv": dict(p_c3["model"]["mem_cv"]),
        "moment_opt": dict(p_c3["model"]["moment_opt"]),
        "stage3_opt": dict(p_c3["model"]["stage3_opt"]),
        "stage3c_opt": dict(p_c3["model"]["stage3c_opt"]),
        "k_grid": list(TRACK1_K_GRID),
        "robust_params": dict(p_c1["model"]["robust_params"]),
        "calibration_grids": dict(p_c1["model"]["calibration_grids"]),
        "generation": dict(p_c1["model"]["generation"]),
        "probabilistic": {
            "path_horizon_s": int(p_c2["model"]["probabilistic"]["path_horizon_s"]),
            "energy_draws": int(p_c2["model"]["probabilistic"]["energy_draws"]),
            "crn_seed": int(p_c2["model"]["probabilistic"]["crn_seed"]),
            "path_mc_seed_t5": int(p_c1["model"]["probabilistic"]["path_mc_seed_t5"]),
            "path_mc_draws_k38": int(p_c1["model"]["probabilistic"]["path_mc_draws_k38"]),
            "path_mc_draws_sub": int(p_c1["model"]["probabilistic"]["path_mc_draws_sub"]),
        },
        "selection": dict(p_c2["model"]["selection"]),
    }

    c5_cfg = dict(p_c5["c5"])

    protocol: dict[str, Any] = {
        "schema": SCHEMA_PROTOCOL,
        "lane": "z_external_e1_zapbench_rule_transfer",
        "scope": (
            "Rule-level cross-dataset transfer validation of frozen Z-MAP Z-P0-C1/C2/C5/E2 rules "
            "(Track 1: A0, A3, A4, A5a, A5b, A6 + A7a/A7b/A7_oracle; Track 2: C5-A0, C2-mis_full, C5-A2, "
            "C5-A1, C5-C1, C5-B0/B1/B2 on primary and zero-refit tail windows) onto offline cached "
            "ZAPBench zapbench-20240930 (n_animals=1, 8 dev conditions, zero taxis access, zero downloads, "
            "zero hyperparameter retuning). Geometry-only 3D kmeans2 38+19 parcellation across two seeds."
        ),
        "created_utc": utc_now_iso(),
        **GOVERNANCE_FLAGS,
        "retrospective": True,
        "blind_6": False,
        "nl3": False,
        "prospective_specificity": None,
        "data": {
            "dataset": "zapbench-20240930",
            "source_url_archived_only": "https://storage.googleapis.com/zapbench-release/volumes/20240930",
            "cache_dir": "~/Library/Caches/magi-zapbench",
            "zero_downloads": True,
            "reserved_holdout_unopened": "03 taxis [3078, 3735)",
            "conditions": list(CONDITIONS),
            "condition_names": dict(CONDITION_NAMES),
            "n_anchor_cells": 4096,
            "n_probe_cells": 512,
            "anchor_probe_overlap": 0,
            "n_anchor_parcels": N_ANCHORS,
            "n_probe_parcels": N_PROBES,
            "voxel_scale_um": list(VOXEL_SCALE_UM),
        },
        "geometry_seeds": dict(GEOMETRY_SEEDS),
        "geometry_order": list(GEOMETRY_ORDER),
        "backbone": BACKBONE_NAME,
        "clock": {
            "dt_nom_s": 0.9141,
            "grid_hz": 1,
            "scaling_prefix_s": [0, 60],
            "scaling_prefix_frames": [0, 60],
            "donor_spontaneous_s": [0, 540],
            "donor_frames": [0, 540],
            "target_spontaneous_s": [180, 360],
            "primary_spon_frames": [180, 360],
            "blackout_gap_s": [210, 240],
            "primary_gap_frames": [210, 240],
            "blackout_eval_s": [240, 270],
            "primary_eval_frames": [240, 270],
            "tail_block_frames": [300, 540],
            "tail_warmup_frames": 60,
            "tail_spon_rel": [60, 240],
            "tail_gap_rel": [90, 120],
            "tail_eval_rel": [120, 150],
            "tail_he4_warmup_rel": [20, 60],
            "tail_he4_epoch_rel": [80, 120],
            "horizons_s": [5, 10, 15],
            "horizons_frames": [5, 10, 15],
            "origin_stride_s": 5,
            "origin_stride_frames": 5,
        },
        "slices": {
            "primary_b180_m16": {"budget_s": 180, "budget_frames": 180, "memory_dim": 16},
            "sensitivity_b120_m16": {"budget_s": 120, "budget_frames": 120, "memory_dim": 16},
        },
        "track1_arms": list(TRACK1_ARMS),
        "track1_k_grid": list(TRACK1_K_GRID),
        "track1_readouts": list(TRACK1_READOUTS),
        "arms": list(TRACK1_ARMS),
        "readout_references": list(TRACK1_READOUTS),
        "track2_arms": list(TRACK2_ARMS),
        "track2_tselect_arms": list(TRACK2_TSELECT_ARMS),
        "track2_tutilize_arms": list(TRACK2_TUTILIZE_ARMS),
        "track2_k_grid": list(TRACK2_K_GRID),
        "model": model_cfg,
        "c5": c5_cfg,
        "parents": {
            "zmap_parent_shas": {k: v["actual"] for k, v in pin_audit["parent_shas"].items()},
            "prereg_doc_shas": {k: v["actual"] for k, v in pin_audit["prereg_doc_shas"].items()},
            "zapbench_cache_shas": {k: v["actual"] for k, v in pin_audit["cache_shas"].items()},
            "zapbench_contract_sha256": pin_audit["contract_sha256"],
            "zapbench_dev_npy_array_sha256": pin_audit["dev_npy_array_sha256"],
            "zapbench_probe_npz_array_sha256": pin_audit["probe_npz_array_sha256"],
        },
        "artifacts": {
            "protocol": "results/magi_hg/z_external_e1_zapbench_v1_protocol.json",
            "results": "results/magi_hg/z_external_e1_zapbench_v1_results.json",
            "validation": "results/magi_hg/z_external_e1_zapbench_v1_validation.json",
            "score": "results/magi_hg/z_external_e1_zapbench_v1_score.json",
        },
    }
    protocol["protocol_body_sha256"] = compute_protocol_body_sha256(protocol)
    return protocol


def load_and_verify_protocol(path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    check_json_no_nonfinite_tokens(path)
    protocol = json.loads(path.read_text(encoding="utf-8"))
    expected = str(protocol.get("protocol_body_sha256", ""))
    actual = compute_protocol_body_sha256(protocol)
    if not expected or expected != actual:
        raise ValueError(f"protocol_body_sha256 mismatch: got {actual}, expected {expected}")
    return protocol
