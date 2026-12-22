"""Shared constants, SHA pins, spatial parcellation suite, and general SSM fitting for Z-External-E3 (ZAPBench)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.cluster.vq import kmeans2
import torch

from . import s2_companion_audit_model as scam
from . import z_external_e1_zapbench_common as e1c
from . import z_observation_scaling_model as zosm
from . import z_p0_c1_mismatch_attr_model as c1attr
from . import z_p0_c2_mismatch_selection_model as c2m
from . import z_p0_c5_stable_routing_model as c5m
from . import z_pool_gen3_c1_model as c1m
from . import z_pool_gen3_c2_model as zgc2m
from . import z_pool_gen3_c3_model as zgc3m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_model as zrm
from . import z_pool_ssm_model as zsm

REPO_ROOT = e1c.REPO_ROOT
CACHE_DIR = e1c.CACHE_DIR
SCRATCH_DIR = Path(
    "/Users/yanlu/.gemini/antigravity-cli/brain/469ac0bc-36ce-48ce-9f1b-481db7567806/scratch/ze3_parts"
)

DESIGN_DOC = "docs/MAGI_HG_Z_EXTERNAL_E3_ZAPBENCH_DESIGN.zh-CN.md"
PLAN_DOC = "docs/MAGI_HG_Z_EXTERNAL_E3_ZAPBENCH_EXPERIMENT_PLAN.zh-CN.md"
RESULTS_DOC = "docs/MAGI_HG_Z_EXTERNAL_E3_ZAPBENCH_RESULTS.zh-CN.md"

OUTPUT_PATHS = {
    "protocol": "results/magi_hg/z_external_e3_zapbench_v1_protocol.json",
    "results": "results/magi_hg/z_external_e3_zapbench_v1_results.json",
    "validation": "results/magi_hg/z_external_e3_zapbench_v1_validation.json",
    "score": "results/magi_hg/z_external_e3_zapbench_v1_score.json",
}
PROTOCOL_PATH = REPO_ROOT / OUTPUT_PATHS["protocol"]
RESULTS_PATH = REPO_ROOT / OUTPUT_PATHS["results"]
VALIDATION_PATH = REPO_ROOT / OUTPUT_PATHS["validation"]
SCORE_PATH = REPO_ROOT / OUTPUT_PATHS["score"]

SCHEMA_PROTOCOL = "magi_hg.z_external_e3_zapbench.protocol.v1"
SCHEMA_RESULTS = "magi_hg.z_external_e3_zapbench.results.v1"
SCHEMA_VALIDATION = "magi_hg.z_external_e3_zapbench.validation.v1"
SCHEMA_SCORE = "magi_hg.z_external_e3_zapbench.score.v1"

BASELINE_COMMIT = "a4bf299"
CONDITIONS = e1c.CONDITIONS
CONDITION_NAMES = e1c.CONDITION_NAMES
FORBIDDEN_CONDITION_ID = e1c.FORBIDDEN_CONDITION_ID
FORBIDDEN_CONDITION_NAME = e1c.FORBIDDEN_CONDITION_NAME
GEOMETRY_SEEDS = dict(e1c.GEOMETRY_SEEDS)
GEOMETRY_ORDER = e1c.GEOMETRY_ORDER
SLICE_KEYS = e1c.SLICE_KEYS
BACKBONE_NAME = e1c.BACKBONE_NAME

GOVERNANCE_FLAGS: dict[str, Any] = {
    "scored": False,
    "promotion": "none",
    "rule_level_transfer_only": True,
    "independent_animals": 1,
    "hnu1_deferred": True,
    "taxis_accessed": False,
    "taxis_deferred_until_final_rule_freeze": True,
    "network_downloads": 0,
    "e1_preserved": True,
    "e2_borealis_preserved": True,
    "mceg2_preserved": True,
}

PINNED_E1_SHAS: dict[str, str] = {
    "results/magi_hg/z_external_e1_zapbench_v1_protocol.json": "60e67e01b07c12bd38b9c0c95dfcae4187b32e61aba978e1fa58a5975c2b5c37",
    "results/magi_hg/z_external_e1_zapbench_v1_results.json": "5fb828ea78aa64696f074ec4fea06f304495c00189bfbf2852859f2bcd78a635",
    "results/magi_hg/z_external_e1_zapbench_v1_validation.json": "dbd14705c1af7d7caafeb2b4e6d7bb62dfacabe4a2f574066d7ddaca99343a9b",
    "results/magi_hg/z_external_e1_zapbench_v1_score.json": "b373a5c123d071abd43e9402faa0d5a866f7a58edd4b7a70af1f352691f985e4",
}

PINNED_MCEG2_SHAS: dict[str, str] = {
    "results/magi_hg/etgi_v2_mceg2_protocol.json": "8c8fa5f6ccc486f1ce45cf00f4c953d32a49944b3d51bc6e949b24f7059b3d97",
    "results/magi_hg/etgi_v2_mceg2_results.json": "9cd734c9c400d0bbd9768d2b03f756ad217bc9b88607c1b3d92a8b4c2a6278c9",
    "results/magi_hg/etgi_v2_mceg2_validation.json": "a3feed09c373ca48e2e25a604f7b04268048aa852211fdb3dc6b2f0ce89891b6",
    "results/magi_hg/etgi_v2_mceg2_score.json": "a0b716cff99e1ee1d1178bc082a25a5a4243c8084f032eaac73d752c6f1ea444",
}

# Pre-registered M1-M6 hyperparameter grids
A3_EXT_SCALE_GRID: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 250.0, 1000.0)
A3_ALPHA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)
M1_K_GRID_PRI: tuple[int, ...] = (4, 8, 16, 24, 32, 38)
M1_K_GRID_TAIL: tuple[int, ...] = (24, 38)

M2_BACKBONES: tuple[str, ...] = ("S1_unscaled", "S2_moderate", "S3_e1_cap10", "S4_a3_ext")
M2_WEIGHTS: tuple[str, ...] = ("W0_equal", "W1_inv1", "W2_inv2")

M3_ARMS: tuple[str, ...] = (
    "R0_A0",
    "R1_Diag_Iso",
    "R2_Diag_Het",
    "R3_Shrink_Corr",
    "R4_LowRank_Scaled",
    "R5_AR1_Colored",
    "R6_AR1_ShrinkCorr",
)
M3_K_GRID: tuple[int, ...] = (24, 38)
R3_GAMMA_GRID: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)
R4_RANKS: tuple[int, ...] = (2, 4, 8)
R4_ALPHAS: tuple[float, ...] = (0.25, 0.5, 1.0)
R5_BETA_PHI_GRID: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
R6_GAMMA_GRID: tuple[float, ...] = (0.25, 0.5, 0.75)
PHI_CLIP_MAX = 0.95
AR1_R_TILDE_JITTER = 1.0e-10

M4_NEW_GEOMS: tuple[str, ...] = ("G_km_19_10", "G_km_76_19", "G_axis_grid_38_19", "G_rand_38_19")
M4_ALL_GEOMS: tuple[str, ...] = ("G_km_38_19_s1",) + M4_NEW_GEOMS
M4_RAND_SEED = 20261231
M4_ARMS: tuple[str, ...] = (
    "A0",
    "A3_cap10",
    "A3_ext",
    "R3_Shrink_Corr",
    "R5_AR1_Colored",
    "DR1_Ridge_Prefix_Lag1",
    "DR3_Ridge_LOCO_Prefix_Lag1",
)
M4_K_GRIDS: dict[str, tuple[int, ...]] = {
    "G_km_38_19_s1": (4, 8, 16, 24, 32, 38),
    "G_km_19_10": (4, 8, 12, 16, 19),
    "G_km_76_19": (8, 16, 24, 38, 56, 76),
    "G_axis_grid_38_19": (4, 8, 16, 24, 32, 38),
    "G_rand_38_19": (4, 8, 16, 24, 32, 38),
}

M5_K_GRID: tuple[int, ...] = (8, 16, 24, 32, 38)
M5_FORECAST_HORIZONS: tuple[int, ...] = (1, 5, 10, 15)
M5_RIDGE_GRID: tuple[float, ...] = (0.1, 1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0)
M5_WPOP_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
M5_COV_SHRINK_GRID: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0)
M5_COV_FLOOR = 1.0e-4
M5_JOINT_PH = 5
M5_RIDGE_ARMS: tuple[str, ...] = (
    "DR1_Ridge_Prefix_Lag1",
    "DR2_Ridge_Prefix_Lag3",
    "DR3_Ridge_LOCO_Prefix_Lag1",
    "DR4_Ridge_LOCO_Prefix_Lag3",
)
M5_SSM_ARMS: tuple[str, ...] = (
    "SSM_A0",
    "SSM_A3_cap10",
    "SSM_A3_ext",
    "SSM_R5_AR1",
    "SSM_R6_AR1_ShrinkCorr",
)

M6_BACKBONES: tuple[str, ...] = ("S3_e1_cap10", "S4_a3_ext")
M6_K_GRID: tuple[int, ...] = (16, 24, 32)
M6_RULES: tuple[str, ...] = (
    "R_A0_std",
    "R_A2_js",
    "R_A1_e1_short40",
    "R_A1_long",
    "R_A1_strict_margin",
    "R_A1_split_agree",
    "R_A1_held_val",
)
M6_VAL_K = 24
M6_DELTA_DEFAULT = 0.005
M6_DELTA_STRICT = 0.05
M6_DELTA_SPLIT = 0.01

GATE_ORDER = [
    "G1_offline_pins_and_no_taxis_ok",
    "G2_geometries_disjoint_and_protocol_ok",
    "G3_math_oracles_and_e1_repro_ok",
    "G4_causal_prefix_invariance_ok",
    "G5_context_invariance_ok",
    "G6_spd_noise_and_finite_ok",
    "G7_complete_grid_ok",
]

N_WORKERS = 4

utc_now_iso = e1c.utc_now_iso
sha256_file = e1c.sha256_file
canonical_json_sha256 = e1c.canonical_json_sha256
write_json_strict = e1c.write_json_strict
check_json_no_nonfinite_tokens = e1c.check_json_no_nonfinite_tokens
compute_protocol_body_sha256 = e1c.compute_protocol_body_sha256
load_zapbench_geometry_and_ids = e1c.load_zapbench_geometry_and_ids


def configure_single_thread() -> None:
    torch.set_num_threads(1)


def write_json_strict_atomic(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return sha256_file(path)


def verify_all_pins(repo_root: Path = REPO_ROOT, cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    """Verify 8 Z-MAP parent JSONs, 4 E1 JSONs, 4 MCEG2 JSONs, cache files, contract SHA, and 16 arrays."""
    base = e1c.verify_parent_and_cache_pins(repo_root=repo_root, cache_dir=cache_dir)

    e1_checks: dict[str, dict[str, Any]] = {}
    for rel, exp in PINNED_E1_SHAS.items():
        p = repo_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing E1 archived file: {p}")
        got = sha256_file(p)
        if got != exp:
            raise ValueError(f"E1 SHA mismatch for {rel}: got {got}, expected {exp}")
        e1_checks[rel] = {"expected": exp, "actual": got, "match": True}

    m2_checks: dict[str, dict[str, Any]] = {}
    for rel, exp in PINNED_MCEG2_SHAS.items():
        p = repo_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing MCEG2 archived file: {p}")
        got = sha256_file(p)
        if got != exp:
            raise ValueError(f"MCEG2 SHA mismatch for {rel}: got {got}, expected {exp}")
        m2_checks[rel] = {"expected": exp, "actual": got, "match": True}

    return {
        **base,
        "e1_shas": e1_checks,
        "mceg2_shas": m2_checks,
        "all_verified": True,
    }


def _parcellation_payload(
    name: str,
    geom_seed: int,
    anc_labels: np.ndarray,
    prb_labels: np.ndarray,
    n_anchors: int,
    n_probes: int,
    method: str,
    shared_probe_from: str | None = None,
) -> dict[str, Any]:
    anc_l = np.asarray(anc_labels, dtype=np.int64)
    prb_l = np.asarray(prb_labels, dtype=np.int64)
    anc_c = np.bincount(anc_l, minlength=int(n_anchors))
    prb_c = np.bincount(prb_l, minlength=int(n_probes))
    if int(anc_c.min()) <= 0 or int(prb_c.min()) <= 0:
        raise ValueError(f"Empty parcel in {name}: anc_min={int(anc_c.min())}, prb_min={int(prb_c.min())}")
    assign_sha = hashlib.sha256(
        np.ascontiguousarray(anc_l).tobytes() + np.ascontiguousarray(prb_l).tobytes()
    ).hexdigest()
    return {
        "name": str(name),
        "method": str(method),
        "geom_seed": int(geom_seed),
        "n_anchors": int(n_anchors),
        "n_probes": int(n_probes),
        "shared_probe_from": shared_probe_from,
        "anchor_labels": anc_l,
        "probe_labels": prb_l,
        "anchor_counts": {
            "min": int(anc_c.min()),
            "median": float(np.median(anc_c)),
            "max": int(anc_c.max()),
            "per_parcel": [int(x) for x in anc_c],
        },
        "probe_counts": {
            "min": int(prb_c.min()),
            "median": float(np.median(prb_c)),
            "max": int(prb_c.max()),
            "per_parcel": [int(x) for x in prb_c],
        },
        "assignment_sha256": assign_sha,
        "activity_free": True,
    }


def build_kd_bisection_parcellation(anchor_xyz: np.ndarray, n_parcels: int = 38) -> np.ndarray:
    """Deterministic 3D k-d recursive median bisection producing exact equal-count contiguous boxes."""
    ax = np.asarray(anchor_xyz, dtype=np.float64)
    n_cells = int(ax.shape[0])
    labels = np.full(n_cells, -1, dtype=np.int64)
    next_id = 0

    def _split(idxs: np.ndarray, target_k: int) -> None:
        nonlocal next_id
        if target_k == 1:
            labels[idxs] = next_id
            next_id += 1
            return
        pts = ax[idxs]
        variances = np.var(pts, axis=0)
        axis = int(np.argmax(variances))
        order = np.lexsort((idxs, pts[:, axis]))
        sorted_idxs = idxs[order]
        left_k = target_k // 2
        right_k = target_k - left_k
        n_left = int(round(float(sorted_idxs.size) * float(left_k) / float(target_k)))
        n_left = max(left_k, min(int(sorted_idxs.size) - right_k, n_left))
        _split(sorted_idxs[:n_left], left_k)
        _split(sorted_idxs[n_left:], right_k)

    _split(np.arange(n_cells, dtype=np.int64), int(n_parcels))
    if next_id != int(n_parcels) or bool(np.any(labels < 0)):
        raise RuntimeError(f"k-d bisection failed: next_id={next_id}, unassigned={int(np.sum(labels < 0))}")
    return labels


def build_random_mix_parcellation(n_cells: int = 4096, n_parcels: int = 38, seed: int = M4_RAND_SEED) -> np.ndarray:
    """Deterministic non-spatial random-cell-mixing negative control ignoring 3D coordinates."""
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(int(n_cells))
    groups = np.array_split(perm, int(n_parcels))
    labels = np.full(int(n_cells), -1, dtype=np.int64)
    for pid, grp in enumerate(groups):
        labels[grp] = int(pid)
    if bool(np.any(labels < 0)):
        raise RuntimeError("Unassigned cells in random parcellation")
    return labels


def build_spatial_suite(geom_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build all 6 deterministic activity-free parcellations (sharing primary 19 probes where specified)."""
    ax = np.asarray(geom_data["anchor_xyz"], dtype=np.float64)
    px = np.asarray(geom_data["probe_xyz"], dtype=np.float64)
    p_pri = e1c.build_geometry_parcellation(ax, px, GEOMETRY_SEEDS["primary"], 38, 19)
    p_sen = e1c.build_geometry_parcellation(ax, px, GEOMETRY_SEEDS["sensitivity"], 38, 19)
    pri_probe_labels = p_pri["probe_labels"].copy()

    # Coarser 2x: 19 anchors, 10 probes
    _, anc19 = kmeans2(ax, 19, iter=50, minit="++", missing="raise", seed=np.random.default_rng(GEOMETRY_SEEDS["primary"]))
    _, prb10 = kmeans2(
        px, 10, iter=50, minit="++", missing="raise", seed=np.random.default_rng(GEOMETRY_SEEDS["primary"] + 100000)
    )
    # Finer 2x anchors: 76 anchors, exact same 19 probes as primary
    _, anc76 = kmeans2(ax, 76, iter=50, minit="++", missing="raise", seed=np.random.default_rng(GEOMETRY_SEEDS["primary"]))
    # Axis-aligned equal-count 3D k-d bisection: 38 anchors, exact same 19 probes
    anc_kd38 = build_kd_bisection_parcellation(ax, 38)
    # Non-spatial random mixing negative control: 38 anchors, exact same 19 probes
    anc_rnd38 = build_random_mix_parcellation(ax.shape[0], 38, seed=M4_RAND_SEED)

    return {
        "primary": _parcellation_payload("primary", GEOMETRY_SEEDS["primary"], p_pri["anchor_labels"], p_pri["probe_labels"], 38, 19, "kmeans2_38_19"),
        "sensitivity": _parcellation_payload("sensitivity", GEOMETRY_SEEDS["sensitivity"], p_sen["anchor_labels"], p_sen["probe_labels"], 38, 19, "kmeans2_38_19"),
        "G_km_19_10": _parcellation_payload("G_km_19_10", GEOMETRY_SEEDS["primary"], anc19, prb10, 19, 10, "kmeans2_19_10"),
        "G_km_76_19": _parcellation_payload("G_km_76_19", GEOMETRY_SEEDS["primary"], anc76, pri_probe_labels, 76, 19, "kmeans2_76_19_shared_probe", shared_probe_from="primary"),
        "G_axis_grid_38_19": _parcellation_payload("G_axis_grid_38_19", GEOMETRY_SEEDS["primary"], anc_kd38, pri_probe_labels, 38, 19, "kd_bisection_38_19_shared_probe", shared_probe_from="primary"),
        "G_rand_38_19": _parcellation_payload("G_rand_38_19", M4_RAND_SEED, anc_rnd38, pri_probe_labels, 38, 19, "random_mix_38_19_shared_probe", shared_probe_from="primary"),
    }


def parcellation_meta(parc: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": str(parc["name"]),
        "method": str(parc["method"]),
        "geom_seed": int(parc["geom_seed"]),
        "n_anchors": int(parc["n_anchors"]),
        "n_probes": int(parc["n_probes"]),
        "shared_probe_from": parc["shared_probe_from"],
        "assignment_sha256": str(parc["assignment_sha256"]),
        "activity_free": bool(parc["activity_free"]),
        "anchor_counts": parc["anchor_counts"],
        "probe_counts": parc["probe_counts"],
    }


def load_parceled_conditions_general(
    cache_dir: Path,
    parcellation: dict[str, Any],
    min_frames: int = 540,
) -> dict[str, np.ndarray]:
    """Load the 8 dev conditions (never 03 taxis) into (T, n_anc + n_prb) parcel-mean matrices."""
    dev_dir = cache_dir / "z1-20240930-dev"
    man = json.loads((dev_dir / "manifest.json").read_text(encoding="utf-8"))
    trace_audit = man["trace_audit"]
    anc_labels = np.asarray(parcellation["anchor_labels"], dtype=np.int64)
    prb_labels = np.asarray(parcellation["probe_labels"], dtype=np.int64)
    n_anc = int(parcellation["n_anchors"])
    n_prb = int(parcellation["n_probes"])

    raw_by_cond: dict[str, np.ndarray] = {}
    with np.load(cache_dir / "z1-20240930-independent-probes.npz", allow_pickle=False) as z:
        pman = json.loads(str(z["manifest"]))
        p_arr_shas = pman["array_sha256"]
        for cid in CONDITIONS:
            if cid == FORBIDDEN_CONDITION_ID:
                raise RuntimeError("Attempted to access forbidden holdout condition 03 taxis")
            cname = CONDITION_NAMES[cid]
            anc_arr = np.load(dev_dir / f"{cid}.npy", allow_pickle=False)
            if hashlib.sha256(np.ascontiguousarray(anc_arr).tobytes()).hexdigest() != str(trace_audit[cname]["array_sha256"]):
                raise ValueError(f"Dev array SHA mismatch for {cid}")
            prb_arr = z[cid]
            if hashlib.sha256(np.ascontiguousarray(prb_arr).tobytes()).hexdigest() != str(p_arr_shas[cid]):
                raise ValueError(f"Probe array SHA mismatch for {cid}")
            if anc_arr.shape[0] != prb_arr.shape[0] or anc_arr.shape[0] < int(min_frames):
                raise ValueError(f"Invalid frame count for {cid}: {anc_arr.shape}, {prb_arr.shape}")
            anc_p = e1c._aggregate_parcel_means(anc_arr.astype(np.float64), anc_labels, n_anc)
            prb_p = e1c._aggregate_parcel_means(prb_arr.astype(np.float64), prb_labels, n_prb)
            raw = np.ascontiguousarray(np.hstack([anc_p, prb_p]), dtype=np.float64)
            if not bool(np.all(np.isfinite(raw))):
                raise ValueError(f"Non-finite parceled matrix for {cid}")
            raw_by_cond[cid] = raw
    return raw_by_cond


def standardize_condition_causal_general(raw_mat: np.ndarray, scale_stop: int = 60, tol: float = 1e-9) -> np.ndarray:
    arr = np.asarray(raw_mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= int(scale_stop):
        raise ValueError(f"Invalid shape for causal standardization: {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Non-finite input to standardize_condition_causal_general")
    pre = arr[: int(scale_stop)]
    mu = pre.mean(axis=0)
    sd = pre.std(axis=0)
    if not bool(np.all(sd >= float(tol))):
        raise ValueError(f"Constant parcel detected in [0, {scale_stop}): min_sd={float(np.min(sd))}")
    out = (arr - mu[None, :]) / sd[None, :]
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("Non-finite output from standardize_condition_causal_general")
    return out


def build_loco_donor_bundle_general(donor_stds: list[np.ndarray], protocol: dict[str, Any]) -> dict[str, Any]:
    """Build LOCO population prior for arbitrary parcel dimension n_tot."""
    model = protocol["model"]
    donor_stop = int(protocol["clock"]["donor_frames"][1])
    cap = float(model["spectral_radius_cap"])
    pop_ridge = float(model["pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    s1_horizons = [int(v) for v in model["s1_cv"]["train_horizons_s"]]
    maxiter_pop = int(model["s1_cv"]["maxiter_pop"])
    mom_lags = [int(v) for v in model["moment_opt"]["lags"]]

    donor_blks = [d[:donor_stop] - d[:donor_stop].mean(axis=0) for d in donor_stds]
    donor_pairs = [(blk[:-1], blk[1:]) for blk in donor_blks]
    gamma_pop_mom = zgcm.empirical_autocov(donor_blks, mom_lags)
    a_s0_pop = zsm.stabilize(zsm.fit_var1_col(donor_pairs, pop_ridge), cap)
    s_xx_pop, s_yx_pop, y_e_pop = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
    a_s1_pop, _ = scam.fit_s1_with_diagnostics(
        s_xx_pop, s_yx_pop, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=maxiter_pop, cap=cap, y_energy=y_e_pop
    )
    res_stack = np.vstack([dp[1] - dp[0] @ a_s1_pop.T for dp in donor_pairs])
    q_s1_pop = zsm.reg_cov(res_stack, q_shrink, q_ridge)
    res_donors = [d[1:] - d[:-1] @ a_s1_pop.T for d in donor_blks]
    pop_res_stats = c1m._precompute_pop_res_stats(res_donors, q_shrink, q_ridge)
    return {
        "donor_stds": donor_stds,
        "donor_blks": donor_blks,
        "donor_pairs": donor_pairs,
        "gamma_pop_mom": gamma_pop_mom,
        "a_s0_pop": a_s0_pop,
        "a_s1_pop": a_s1_pop,
        "q_s1_pop": q_s1_pop,
        "res_donors": res_donors,
        "pop_res_stats": pop_res_stats,
    }


def fit_causal_condition_slice_general(
    st_target: np.ndarray,
    pop_bundle: dict[str, Any],
    cond_idx: int,
    skey: str,
    protocol: dict[str, Any],
    n_anc: int,
    n_held: int,
    run_c5_policy: bool = True,
) -> dict[str, Any]:
    """Fit frozen 73-dim (or general n_anc+n_held+m_dim) D1 SSM + A3_cap10 causally on st_target[:b]."""
    configure_single_thread()
    t0 = time.time()
    n_tot = int(n_anc) + int(n_held)
    sl = protocol["slices"][skey]
    b = int(sl["budget_frames"])
    m_dim = int(sl["memory_dim"])
    st_pre = np.ascontiguousarray(st_target[:b], dtype=np.float64)
    mu_b = st_pre.mean(axis=0)
    mu_h = mu_b[n_anc:]
    zc_pre = st_pre - mu_b
    obs_pre = st_pre[:, :n_anc] - mu_b[:n_anc]

    model = protocol["model"]
    clock = protocol["clock"]
    sel = model["selection"]
    h_list = [int(h) for h in clock["horizons_frames"]]
    cap = float(model["spectral_radius_cap"])
    f_cap = float(model["f_cap"])
    sv_cap = float(model["transient_sv_cap_h30"])
    mem_pop_ridge = float(model["mem_pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    s1_folds = int(model["s1_cv"]["n_folds"])
    s1_cands = [v if isinstance(v, str) else float(v) for v in model["s1_cv"]["candidates"]]
    s1_horizons = [int(v) for v in model["s1_cv"]["train_horizons_s"]]
    maxiter_adapt = int(model["s1_cv"]["maxiter_adapt"])
    oof_inner_folds = int(model["mem_cv"]["oof_s1_inner_folds"])
    oof_s1_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["oof_s1_candidates"]]
    mem_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["candidates"]]
    m_opt = model["moment_opt"]
    mom_lags = [int(v) for v in m_opt["lags"]]
    w_mom = zgcm._build_lag_weights(mom_lags, w0=float(m_opt["w0"]))

    a_s1_pop = pop_bundle["a_s1_pop"]
    q_s1_pop = pop_bundle["q_s1_pop"]
    donor_blks = pop_bundle["donor_blks"]
    res_donors = pop_bundle["res_donors"]
    pop_res_stats = pop_bundle["pop_res_stats"]
    gamma_pop_mom = pop_bundle["gamma_pop_mom"]

    a_s1, _, _, oof_folds = c1m.build_strict_oof_s1_folds(
        st_pre, a_s1_pop, q_s1_pop, n_anc, s1_horizons, h_list, s1_cands, cap, s1_folds, maxiter_adapt,
        q_shrink, q_ridge, obs_noise, oof_inner_folds=oof_inner_folds, oof_s1_cands=oof_s1_cands,
    )
    gamma_loc_mom = zgcm.empirical_autocov([zc_pre], mom_lags)
    gamma_mix_mom = {k: 0.5 * gamma_loc_mom[k] + 0.5 * gamma_pop_mom[k] for k in mom_lags}

    c_all_anc = np.zeros((n_anc, n_tot + m_dim), dtype=np.float64)
    c_all_anc[:, :n_anc] = np.eye(n_anc, dtype=np.float64)
    c_held_aug = np.zeros((n_held, n_tot + m_dim), dtype=np.float64)
    c_held_aug[:, n_anc:n_tot] = np.eye(n_held, dtype=np.float64)

    _, _, _, a_c2, q_ref_c2, _ = c1m.select_c1_arm_oof_cv(
        "unidir", st_pre, oof_folds, donor_blks, res_donors, a_s1, m_dim, n_anc, h_list,
        mem_cands, mem_pop_ridge, q_shrink, q_ridge, obs_noise, cap, f_cap, sv_cap, pop_res_stats,
    )
    q_c1_opt, _ = c1m.solve_aug_lyapunov_q_gll(
        a_c2, gamma_mix_mom, w_mom, q_ref_c2, dim_z=n_tot, mode="free_block",
        lam=float(m_opt["q_reg_lambda"]), min_eig=float(m_opt["q_min_eig"]),
        maxiter=int(m_opt["spg_maxiter"]), tol=float(m_opt["spg_tol"]), nonmonotone_m=int(m_opt["nonmonotone_m"]),
    )
    q_c2_opt, _ = c1m.solve_aug_lyapunov_q_gll(
        a_c2, gamma_mix_mom, w_mom, q_ref_c2, dim_z=n_tot, mode="full_joint",
        lam=float(m_opt["q_reg_lambda"]), min_eig=float(m_opt["q_min_eig"]),
        maxiter=int(m_opt["spg_maxiter"]), tol=float(m_opt["spg_tol"]), nonmonotone_m=int(m_opt["nonmonotone_m"]),
        q_warm_start=q_c1_opt,
    )
    inner_folds = zgc2m.build_stage3_inner_folds(
        st_pre, a_s1_pop, q_s1_pop, donor_blks, res_donors, pop_res_stats, gamma_pop_mom,
        mom_lags, w_mom, m_dim, n_anc, h_list, protocol,
    )
    _, _, _, d1_opt_d, d1_cv_d = zgc3m.select_c3_arm_gated_cv(
        "D1", st_pre, zc_pre, a_c2, q_c2_opt, gamma_mix_mom, w_mom, inner_folds,
        c_all_anc, c_held_aug, h_list, protocol,
    )
    r_d1 = float(d1_opt_d["r_mean"])
    d1_meta = {
        "r_d1": r_d1,
        "accepted": bool(d1_cv_d["accepted"]),
        "fallback_to_base": bool(d1_cv_d["fallback_to_base"]),
        "n_feasible_cands": int(d1_cv_d["n_feasible_cands"]),
        "selected_cfg": d1_cv_d["selected_cfg"],
    }

    dare_max = int(sel["dare_max_iter"])
    dare_tol = float(sel["dare_tol"])
    w_task = zosm.build_task_risk_weight_matrix(a_c2, c_held_aug, sel["task_risk_weights"])
    task_order = [
        int(v)
        for v in zosm.greedy_riccati_nested_order(
            "task_riccati_probe", a_c2, q_c2_opt, c_all_anc, r_d1,
            w_task=w_task, dare_max_iter=dare_max, dare_tol=dare_tol,
        )
    ]

    cal_a3_cap10 = c1attr._fit_arm_params_on_prefix("A3", st_pre, a_c2, q_c2_opt, c_all_anc, c_held_aug, r_d1, protocol)
    r_a3_cap10 = np.asarray(cal_a3_cap10["r_mat"], dtype=np.float64)
    if not bool(np.array_equal(r_a3_cap10, np.diag(np.diag(r_a3_cap10)))):
        raise ValueError(f"r_a3_cap10 is not strictly diagonal for cond_idx={cond_idx}, skey={skey}")

    om_diag_pos, om_psd = c2m.estimate_causal_prefix_omega(obs_pre, a_c2, q_c2_opt, c_all_anc, r_a3_cap10, warmup=10)
    c0_cov = c2m._compute_post_gap_c0(a_c2, q_c2_opt, c_all_anc, r_a3_cap10, gap_len=30)

    pinfo = None
    if run_c5_policy:
        fitted_shim = {
            "n_anc": int(n_anc),
            "fitted_slices": {
                skey: {
                    "a_c2": a_c2,
                    "q_c2_opt": q_c2_opt,
                    "c_all_anc": c_all_anc,
                    "r_a3": r_a3_cap10,
                    "task_order": task_order,
                    "obs_anc_spon": obs_pre,
                }
            },
        }
        derived_shim = {
            skey: {
                "w_task": w_task,
                BACKBONE_NAME: {"c0_cov": c0_cov, "om_diag_pos": om_diag_pos, "om_psd": om_psd},
            }
        }
        pinfo = c5m.derive_policy_inputs(fitted_shim, derived_shim, protocol, int(cond_idx), skey, obs_anc_spon_override=obs_pre)

    return {
        "n_anc": int(n_anc),
        "n_held": int(n_held),
        "n_tot": int(n_tot),
        "b": b,
        "m_dim": m_dim,
        "st_pre": st_pre,
        "obs_pre": obs_pre,
        "mu_b": mu_b,
        "mu_h": mu_h,
        "a_c2": a_c2,
        "q_c2_opt": q_c2_opt,
        "c_all_anc": c_all_anc,
        "c_held_aug": c_held_aug,
        "r_d1": r_d1,
        "d1_meta": d1_meta,
        "r_a3_cap10": r_a3_cap10,
        "cal_a3_cap10_meta": cal_a3_cap10["meta"],
        "w_task": w_task,
        "task_order": task_order,
        "om_diag_pos_cap10": om_diag_pos,
        "om_psd_cap10": om_psd,
        "c0_cov_cap10": c0_cov,
        "pinfo_cap10": pinfo,
        "fit_elapsed_s": float(time.time() - t0),
    }


def e3_constants_dict() -> dict[str, Any]:
    return {
        "A3_EXT_SCALE_GRID": list(A3_EXT_SCALE_GRID),
        "A3_ALPHA_GRID": list(A3_ALPHA_GRID),
        "M1_K_GRID_PRI": list(M1_K_GRID_PRI),
        "M1_K_GRID_TAIL": list(M1_K_GRID_TAIL),
        "M2_BACKBONES": list(M2_BACKBONES),
        "M2_WEIGHTS": list(M2_WEIGHTS),
        "M3_ARMS": list(M3_ARMS),
        "M3_K_GRID": list(M3_K_GRID),
        "R3_GAMMA_GRID": list(R3_GAMMA_GRID),
        "R4_RANKS": list(R4_RANKS),
        "R4_ALPHAS": list(R4_ALPHAS),
        "R5_BETA_PHI_GRID": list(R5_BETA_PHI_GRID),
        "R6_GAMMA_GRID": list(R6_GAMMA_GRID),
        "PHI_CLIP_MAX": PHI_CLIP_MAX,
        "AR1_R_TILDE_JITTER": AR1_R_TILDE_JITTER,
        "M4_NEW_GEOMS": list(M4_NEW_GEOMS),
        "M4_ALL_GEOMS": list(M4_ALL_GEOMS),
        "M4_RAND_SEED": M4_RAND_SEED,
        "M4_ARMS": list(M4_ARMS),
        "M4_K_GRIDS": {k: list(v) for k, v in M4_K_GRIDS.items()},
        "M5_K_GRID": list(M5_K_GRID),
        "M5_FORECAST_HORIZONS": list(M5_FORECAST_HORIZONS),
        "M5_RIDGE_GRID": list(M5_RIDGE_GRID),
        "M5_WPOP_GRID": list(M5_WPOP_GRID),
        "M5_COV_SHRINK_GRID": list(M5_COV_SHRINK_GRID),
        "M5_COV_FLOOR": M5_COV_FLOOR,
        "M5_JOINT_PH": M5_JOINT_PH,
        "M5_RIDGE_ARMS": list(M5_RIDGE_ARMS),
        "M5_SSM_ARMS": list(M5_SSM_ARMS),
        "M6_BACKBONES": list(M6_BACKBONES),
        "M6_K_GRID": list(M6_K_GRID),
        "M6_RULES": list(M6_RULES),
        "M6_VAL_K": M6_VAL_K,
        "M6_DELTA_DEFAULT": M6_DELTA_DEFAULT,
        "M6_DELTA_STRICT": M6_DELTA_STRICT,
        "M6_DELTA_SPLIT": M6_DELTA_SPLIT,
    }


def build_protocol_dict(
    code_files: tuple[str, ...],
    repo_root: Path = REPO_ROOT,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    pin_audit = verify_all_pins(repo_root=repo_root, cache_dir=cache_dir)
    e1_proto = json.loads((repo_root / "results/magi_hg/z_external_e1_zapbench_v1_protocol.json").read_text(encoding="utf-8"))
    code_shas = {rel: sha256_file(repo_root / rel) for rel in code_files}
    proto: dict[str, Any] = {
        "schema": SCHEMA_PROTOCOL,
        "lane": "z_external_e3_zapbench_geometry_and_noise_attribution",
        "baseline_commit": BASELINE_COMMIT,
        "created_utc": utc_now_iso(),
        **GOVERNANCE_FLAGS,
        "design_doc": DESIGN_DOC,
        "design_sha256": sha256_file(repo_root / DESIGN_DOC),
        "plan_doc": PLAN_DOC,
        "plan_sha256": sha256_file(repo_root / PLAN_DOC),
        "outputs": dict(OUTPUT_PATHS),
        "gate_order": list(GATE_ORDER),
        "data": dict(e1_proto["data"]),
        "geometry_seeds": dict(GEOMETRY_SEEDS),
        "geometry_order": list(GEOMETRY_ORDER),
        "backbone": BACKBONE_NAME,
        "clock": dict(e1_proto["clock"]),
        "slices": dict(e1_proto["slices"]),
        "model": dict(e1_proto["model"]),
        "c5": dict(e1_proto["c5"]),
        "e3_constants": e3_constants_dict(),
        "parents": {
            "zmap_parent_shas": {k: v["actual"] for k, v in pin_audit["parent_shas"].items()},
            "e1_shas": {k: v["actual"] for k, v in pin_audit["e1_shas"].items()},
            "mceg2_shas": {k: v["actual"] for k, v in pin_audit["mceg2_shas"].items()},
            "zapbench_cache_shas": {k: v["actual"] for k, v in pin_audit["cache_shas"].items()},
            "zapbench_contract_sha256": pin_audit["contract_sha256"],
            "zapbench_dev_npy_array_sha256": pin_audit["dev_npy_array_sha256"],
            "zapbench_probe_npz_array_sha256": pin_audit["probe_npz_array_sha256"],
        },
        "e3_code_sha256": code_shas,
        "all_finite": True,
    }
    proto["protocol_body_sha256"] = compute_protocol_body_sha256(proto)
    return proto


def check_protocol(path: Path = PROTOCOL_PATH, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    errors: list[str] = []
    if not path.is_file():
        return {"ok": False, "errors": ["missing_e3_protocol"]}
    check_json_no_nonfinite_tokens(path)
    proto = json.loads(path.read_text(encoding="utf-8"))
    body_sha = compute_protocol_body_sha256(proto)
    code_ok = True
    for rel, exp_sha in sorted(proto.get("e3_code_sha256", {}).items()):
        p = repo_root / rel
        if not p.is_file() or sha256_file(p) != exp_sha:
            code_ok = False
            errors.append(f"code_sha_mismatch:{rel}")
    checks = {
        "schema_ok": proto.get("schema") == SCHEMA_PROTOCOL,
        "body_sha_ok": proto.get("protocol_body_sha256") == body_sha,
        "design_sha_ok": proto.get("design_sha256") == sha256_file(repo_root / DESIGN_DOC),
        "plan_sha_ok": proto.get("plan_sha256") == sha256_file(repo_root / PLAN_DOC),
        "code_sha_ok": code_ok,
        "constants_ok": proto.get("e3_constants") == e3_constants_dict(),
        "gate_order_ok": proto.get("gate_order") == GATE_ORDER,
        "outputs_ok": proto.get("outputs") == OUTPUT_PATHS,
        "flags_ok": all(proto.get(k) == v for k, v in GOVERNANCE_FLAGS.items()),
    }
    for k, ok in checks.items():
        if not ok:
            errors.append(f"check_failed:{k}")
    return {
        "ok": bool(all(checks.values()) and not errors),
        "checks": checks,
        "errors": errors,
        "protocol": proto,
        "protocol_sha256": sha256_file(path),
        "protocol_body_sha256": body_sha,
    }
