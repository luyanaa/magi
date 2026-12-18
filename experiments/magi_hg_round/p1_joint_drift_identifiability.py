"""MAGI-HG P1 joint shared-state + independent drift identifiability runner.

Frozen protocol: results/magi_hg/p1_joint_drift_identifiability_protocol.json.
Commands: check | sim-cell <truth> <animal> | aggregate | validate.

Only new files are written; frozen archives, templates, protocol, design doc,
and frozen code are read-only. scored=false, promotion=none.
No real 6-animal joint model is fit in this protocol; only simulated cells
from frozen templates are run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import launch_contract as contract
from . import m6_plds
from . import p1_joint_drift_model as jm

PROTOCOL_PATH = "results/magi_hg/p1_joint_drift_identifiability_protocol.json"
PROTOCOL_SHA256 = "bfede7ad2d16cfa7e354a3a54384ec49914472b1ec16c31c83027b93bf4ddaba"
PROTOCOL_SCHEMA = "magi_hg.p1_joint_drift_identifiability.protocol.v1"
DESIGN_DOC = "docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md"

TEMPLATES_PATH = "results/magi_hg/p1_joint_drift_identifiability_templates.json"
TEMPLATES_SHA256 = "f6aa2e135927ff9f708b88d6e4548a3222bc075d1de35ef6d57eadf24d1b3571"
MODEL_PATH = "experiments/magi_hg_round/p1_joint_drift_model.py"
MODEL_SHA256 = "55d0e7130f0f13ebd66f870dc0782e775397cc03294f886b21b1f4ccf3274f98"
P1_EXTERNAL_PROTOCOL = "results/magi_hg/p1_external_mouse_replication_protocol.json"
P1_EXTERNAL_PROTOCOL_SHA = (
    "d00094db6258491e9ff31af6d2b7678409faa9a968780ba1a120fa22b48e8941"
)
P1_EXTERNAL_CELL_DIR = "results/magi_hg/p1_external_mouse_replication_cells"
EXISTING_P1_JOINT_SHA = (
    "7af2c0875b537db9165a6dea3b09227a10df86c8ddab5ad39549ae9e9bed9c9b"
)

CELL_DIR = "results/magi_hg/p1_joint_drift_identifiability_cells"
SCORE_PATH = "results/magi_hg/p1_joint_drift_identifiability_score.json"
VALIDATION_PATH = "results/magi_hg/p1_joint_drift_identifiability_validation.json"

CELL_SCHEMA = "magi_hg.p1_joint_drift_identifiability.cell.v1"
SCORE_SCHEMA = "magi_hg.p1_joint_drift_identifiability.score.v1"
VALIDATION_SCHEMA = "magi_hg.p1_joint_drift_identifiability.validation.v1"
TEMPLATES_SCHEMA = "magi_hg.p1_joint_drift_identifiability.templates.v1"

ANIMALS = ("ZM_2240", "ZFM-02373", "UCLA034", "ZM_2241", "CSH_ZAD_029", "KS094")
PRIORITY_ANIMALS = ("CSH_ZAD_029", "KS094")
TRUTHS = ("T_SHARED", "T_IND_OU", "T_SHARED_OU", "T_SHARED_RW")
PROBES = (12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8)
POOL = (
    1, 2, 3, 5, 7, 9, 13, 14, 15, 16, 17, 18, 20, 21, 23, 24, 25, 27,
    28, 29, 31, 32, 33, 34, 36, 37, 38, 39,
)
BIN_MS = 250
DT = 0.25
FIT_BINS = 440
EVAL_BINS = 280
TOTAL_BINS = 720
K_LATENT = 4
LAGS = 4
ETA_CLIP = 40.0
PHI_GRID = (0.70, 0.80, 0.88, 0.93, 0.96)
TAU_GRID = (0.6, 0.7, 0.8, 0.9, 1.0)
RW_GRID = (0.02, 0.03, 0.045, 0.06, 0.08)
SEED_PREFIX = "magi_hg.p1_joint_drift_identifiability.v1|"
ESTIMATOR_CFG = {
    "max_iterations": 40,
    "rel_tol": 1e-7,
    "ridge": 1e-6,
    "spectral_cap": 0.995,
    "phi_max": 0.995,
    "sigma2_floor": 1e-4,
    "v0_floor": 1e-4,
    "m_inner": 15,
    "m_tol": 1e-7,
    "e_step_max_newton": 50,
    "e_step_tol": 1e-8,
    "null_iters": 60,
    "spec_ridge": 1e-3,
    "coord_iters": 25,
    "plugin_iters": 50,
    "max_newton": 40,
    "newton_tol": 1e-8,
}
SHARED_ONLY_EM_CFG = {
    "max_iterations": 150,
    "rel_tol": 1e-5,
    "spectral_cap": 0.995,
}
TRUTH_GATE_NAMES = {
    "T_SHARED": "G-SHARED",
    "T_IND_OU": "G-IND-OU",
    "T_SHARED_OU": "G-SHARED-OU",
    "T_SHARED_RW": "G-SHARED-RW",
}
STRUCTURAL_KEYS = (
    "finite_all",
    "spectral_radius_A_ok",
    "phi_range_ok",
    "sigma2_floor_ok",
    "v0_floor_ok",
    "pool_shapes_ok",
    "counts_sha256_match_template",
    "simulated_counts_sha256_ok",
    "coord_stop_allowed",
    "coord_steps_ok",
    "shared_only_newton_finite",
    "joint_newton_finite",
    "opt_fields_finite",
    "converged_reported",
    "ll_values_finite",
    "metrics_scalars_finite",
)
FIN_KEYS = (
    "finite_all",
    "spectral_radius_A_ok",
    "phi_range_ok",
    "sigma2_floor_ok",
    "v0_floor_ok",
    "pool_shapes_ok",
)
OPT_KEYS = (
    "coord_stop_allowed",
    "coord_steps_ok",
    "shared_only_newton_finite",
    "joint_newton_finite",
    "opt_fields_finite",
    "converged_reported",
)


def _require(test: Any, reason: str) -> None:
    if not test:
        raise ValueError(reason)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _seed_stream(*parts) -> int:
    payload = SEED_PREFIX + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2**31)


def _arr(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _finite_scalar(x: Any) -> bool:
    if x is None or isinstance(x, bool):
        return False
    if isinstance(x, (int, float, np.integer, np.floating)):
        return bool(math.isfinite(float(x)))
    return False


def _finite_array(x: Any) -> bool:
    a = _arr(x)
    return bool(a.size > 0 and np.isfinite(a).all())


def _corr(a: np.ndarray, b: np.ndarray):
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa <= 1e-15 or sb <= 1e-15:
        return None
    val = float(np.corrcoef(a, b)[0, 1])
    return val if math.isfinite(val) else None


def _median_or_none(vals: list):
    if any(v is None for v in vals):
        return None
    arr = np.asarray(vals, dtype=np.float64)
    if not np.isfinite(arr).all():
        return None
    return float(np.median(arr))


def _fit_attr(obj: Any, name: str) -> Any:
    if hasattr(obj, name):
        return getattr(obj, name)
    return obj[name]


def _copy_base_params(p: dict) -> dict:
    return {
        "A": _arr(p["A"]).copy(),
        "Q": _arr(p["Q"]).copy(),
        "mu0": _arr(p["mu0"]).copy(),
        "V0": _arr(p["V0"]).copy(),
        "C": _arr(p["C"]).copy(),
        "b": _arr(p["b"]).copy(),
    }


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _cell_path(truth: str, animal: str) -> Path:
    return contract.ROOT / CELL_DIR / f"{truth}__{animal}.json"


def _rel(path: Path) -> str:
    return str(path.relative_to(contract.ROOT))


def load_protocol() -> tuple[dict, dict]:
    path = contract.ROOT / PROTOCOL_PATH
    _require(path.is_file(), f"protocol missing: {PROTOCOL_PATH}")
    raw = path.read_bytes()
    recalc = _sha_bytes(raw)
    proto = json.loads(raw.decode("utf-8"))
    design_path = contract.ROOT / DESIGN_DOC
    _require(design_path.is_file(), f"design doc missing: {DESIGN_DOC}")
    design_sha = _sha_file(design_path)
    geom = proto.get("geometry", {})
    sim = proto.get("simulation", {})
    model = proto.get("model", {})
    th = proto.get("gate_thresholds", {})
    indep = proto.get("independence", {})
    tpl_meta = proto.get("templates", {})
    refs = proto.get("reference_artifacts", {})
    src = proto.get("source_artifacts", {})
    existing = indep.get("existing_p1_joint_stochastic_realization", {})
    checks = {
        "protocol_sha_constant": bool(recalc == PROTOCOL_SHA256),
        "schema_ok": proto.get("schema") == PROTOCOL_SCHEMA,
        "design_doc_path_ok": proto.get("design_doc") == DESIGN_DOC,
        "design_doc_sha_ok": proto.get("design_doc_sha256") == design_sha,
        "scored_false": proto.get("scored") is False,
        "promotion_none": proto.get("promotion") == "none",
        "animals_order_ok": tuple(proto.get("animals_order", [])) == ANIMALS,
        "priority_animals_ok": tuple(proto.get("priority_animals", [])) == PRIORITY_ANIMALS,
        "geometry_ok": bool(
            int(geom.get("bin_ms", -1)) == BIN_MS
            and float(geom.get("dt", -1.0)) == DT
            and int(geom.get("fit_bins", -1)) == FIT_BINS
            and int(geom.get("eval_bins", -1)) == EVAL_BINS
            and int(geom.get("total_bins", -1)) == TOTAL_BINS
            and int(geom.get("k_latent", -1)) == K_LATENT
            and int(geom.get("lags", -1)) == LAGS
            and int(geom.get("n_units", -1)) == 40
            and tuple(geom.get("probes", [])) == PROBES
            and tuple(geom.get("pool", [])) == POOL
            and int(geom.get("probe_count", -1)) == len(PROBES)
            and int(geom.get("pool_count", -1)) == len(POOL)
            and set(PROBES).isdisjoint(POOL)
            and set(PROBES) | set(POOL) == set(range(40))
        ),
        "simulation_ok": bool(
            tuple(sim.get("truths", [])) == TRUTHS
            and tuple(sim.get("phi_grid", [])) == PHI_GRID
            and tuple(sim.get("tau_grid", [])) == TAU_GRID
            and tuple(sim.get("rw_grid", [])) == RW_GRID
            and sim.get("seed_prefix") == SEED_PREFIX
            and float(sim.get("eta_clip", -1.0)) == ETA_CLIP
            and list(sim.get("counts_shape", [])) == [TOTAL_BINS, 40]
            and list(sim.get("fit_counts_shape", [])) == [FIT_BINS, len(POOL)]
            and int(sim.get("n_cells", -1)) == len(ANIMALS) * len(TRUTHS)
            and tuple(sim.get("animal_order", [])) == ANIMALS
            and tuple(sim.get("priority_animals", [])) == PRIORITY_ANIMALS
        ),
        "model_ok": bool(
            int(model.get("k_latent", -1)) == K_LATENT
            and float(model.get("eta_clip", -1.0)) == ETA_CLIP
            and model.get("estimator_cfg") == ESTIMATOR_CFG
            and model.get("shared_only_em_cfg") == SHARED_ONLY_EM_CFG
            and model.get("seed_prefix") == SEED_PREFIX
            and list(model.get("shared_only_seed_parts", []))
            == ["m6_shared", "truth", "animal"]
        ),
        "gate_thresholds_ok": bool(
            all(t in th for t in ("structural", "T_SHARED", "T_IND_OU", "T_SHARED_OU", "T_SHARED_RW", "overall"))
            and set(th.get("overall", {}).keys()) >= {"require_all_four_truth_gates"}
            and th["overall"].get("require_all_four_truth_gates") is True
            and th["overall"].get("real_panel_joint_fit_in_this_protocol") is False
        ),
        "independence_ok": bool(
            indep.get("cohort_is_independent_from_7panel") is False
            and indep.get("external_validation") is False
            and indep.get("p2_7panel_and_cosmoothing_are_independent") is False
            and indep.get("source_side_partitions") == 0
            and indep.get("m8_k1_rw_plds") == "not_usable"
            and existing.get("distinct_model_and_protocol") is True
            and existing.get("scores_reused_as_evidence") is False
            and existing.get("sha256") == EXISTING_P1_JOINT_SHA
            and existing.get("truths") == ["S_PLDS", "S_IND", "S_GLM"]
        ),
        "template_meta_ok": bool(
            tpl_meta.get("path") == TEMPLATES_PATH
            and tpl_meta.get("sha256") == TEMPLATES_SHA256
            and tpl_meta.get("schema") == TEMPLATES_SCHEMA
            and tpl_meta.get("source_protocol") == P1_EXTERNAL_PROTOCOL
            and tpl_meta.get("source_protocol_sha256") == P1_EXTERNAL_PROTOCOL_SHA
        ),
        "source_artifacts_ok": bool(
            src.get("p1_joint_templates") == TEMPLATES_PATH
            and src.get("model_module") == MODEL_PATH
            and src.get("p1_external_protocol") == P1_EXTERNAL_PROTOCOL
            and src.get("design_doc") == DESIGN_DOC
        ),
        "refs_include_frozen_paths": bool(
            refs.get(TEMPLATES_PATH) == TEMPLATES_SHA256
            and refs.get(MODEL_PATH) == MODEL_SHA256
            and refs.get(P1_EXTERNAL_PROTOCOL) == P1_EXTERNAL_PROTOCOL_SHA
            and len(refs) > 20
        ),
        "gates_present": bool(
            all(g in proto.get("gates", {}) for g in (
                "G-PROTO", "G-DATA", "G-FIN", "G-OPT", "G-NO-REAL",
                "G-SHARED", "G-IND-OU", "G-SHARED-OU", "G-SHARED-RW", "G-ALL",
            ))
        ),
    }
    info = {
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256_constant": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": recalc,
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": design_sha,
        "checks": checks,
        "pass": bool(all(checks.values())),
    }
    _require(info["pass"], f"G-PROTO failed: {checks}")
    return proto, info


def verify_reference_artifacts(proto: dict) -> dict:
    refs = proto.get("reference_artifacts", {})
    _require(isinstance(refs, dict) and len(refs) > 0, "reference_artifacts must be non-empty")
    checked = {}
    mismatches = []
    for rel in sorted(refs):
        expected = str(refs[rel])
        path = contract.ROOT / rel
        if not path.exists():
            mismatches.append({"path": rel, "expected": expected, "actual": None, "exists": False})
            continue
        actual = _sha_file(path)
        checked[rel] = actual
        if actual != expected:
            mismatches.append({"path": rel, "expected": expected, "actual": actual, "exists": True})
    out = {
        "n_checked": len(refs),
        "checked_sha256": checked,
        "mismatches": mismatches,
        "pass": bool(len(mismatches) == 0 and len(checked) == len(refs)),
    }
    _require(out["pass"], f"reference artifact SHA mismatch: {mismatches[:3]}")
    return out


def verify_templates(proto: dict) -> tuple[dict, dict]:
    path = contract.ROOT / TEMPLATES_PATH
    _require(path.is_file(), f"templates missing: {TEMPLATES_PATH}")
    raw_bytes = path.read_bytes()
    actual_sha = _sha_bytes(raw_bytes)
    tpl_raw = json.loads(raw_bytes.decode("utf-8"))
    refs = proto.get("reference_artifacts", {})
    checks = {
        "sha256_ok": bool(
            actual_sha == TEMPLATES_SHA256
            and actual_sha == proto.get("templates", {}).get("sha256")
            and actual_sha == refs.get(TEMPLATES_PATH)
        ),
        "schema_ok": tpl_raw.get("schema") == TEMPLATES_SCHEMA,
        "scored_false": tpl_raw.get("scored") is False,
        "promotion_none": tpl_raw.get("promotion") == "none",
        "design_doc_ok": tpl_raw.get("design_doc") == DESIGN_DOC,
        "source_protocol_ok": bool(
            tpl_raw.get("source_protocol") == P1_EXTERNAL_PROTOCOL
            and tpl_raw.get("source_protocol_sha256") == P1_EXTERNAL_PROTOCOL_SHA
        ),
        "animals_order_ok": tuple(tpl_raw.get("animals_order", [])) == ANIMALS,
        "animals_present_ok": set(tpl_raw.get("templates", {}).keys()) == set(ANIMALS),
        "partition_ok": bool(
            set(PROBES).isdisjoint(POOL) and set(PROBES) | set(POOL) == set(range(40))
        ),
    }
    templates = {}
    animal_checks = {}
    for animal in ANIMALS:
        entry = tpl_raw["templates"][animal]
        base = _arr(entry["base"])
        shared = _arr(entry["shared"])
        ver = entry["verification"]
        source_rel = ver["source_cell"]
        source_path = contract.ROOT / source_rel
        source_cell = json.loads(source_path.read_text(encoding="utf-8"))
        source_sha = _sha_file(source_path)
        mf = source_cell["model_full"]
        src_block = source_cell["source"]
        bounds_ok = bool(
            abs(float(base.min()) - float(ver["base_min"])) <= 1e-12
            and abs(float(base.max()) - float(ver["base_max"])) <= 1e-12
            and abs(float(shared.min()) - float(ver["shared_min"])) <= 1e-12
            and abs(float(shared.max()) - float(ver["shared_max"])) <= 1e-12
            and abs(float(np.max(np.abs(shared))) - float(ver["shared_absmax"])) <= 1e-12
        )
        archived_ok = bool(
            abs(float(mf["fit_loglik_laplace"]) - float(ver["fit_loglik_laplace_archived"])) <= 1e-12
            and int(mf["em_iterations"]) == int(ver["em_iterations_archived"])
            and abs(float(mf["spectral_radius_A"]) - float(ver["spectral_radius_A_archived"])) <= 1e-12
            and int(mf["seed"]) == int(ver["fit_seed_archived"])
        )
        ac = {
            "source_cell_path_ok": bool(
                source_rel == f"{P1_EXTERNAL_CELL_DIR}/{animal}_external_mouse_replication_cell.json"
            ),
            "source_cell_sha_ok": bool(
                source_sha == ver["source_cell_sha256"]
                and refs.get(source_rel) == ver["source_cell_sha256"]
            ),
            "source_cell_flags_ok": bool(
                source_cell.get("scored") is False
                and source_cell.get("promotion") == "none"
                and source_cell.get("protocol_sha256") == P1_EXTERNAL_PROTOCOL_SHA
            ),
            "counts_sha256_bind_ok": bool(
                ver["counts_sha256"] == src_block["counts_sha256"]
            ),
            "counts_shape_ok": list(src_block.get("counts_shape", [])) == [TOTAL_BINS, 40],
            "model_full_archived_ok": archived_ok,
            "base_shape_finite_ok": bool(base.shape == (40,) and np.isfinite(base).all()),
            "shared_shape_finite_ok": bool(
                shared.shape == (TOTAL_BINS, 40) and np.isfinite(shared).all()
            ),
            "bounds_ok": bounds_ok,
        }
        animal_checks[animal] = {
            "checks": ac,
            "pass": bool(all(ac.values())),
            "counts_sha256": ver["counts_sha256"],
            "source_cell": source_rel,
            "source_cell_sha256": source_sha,
        }
        templates[animal] = {
            "base": base,
            "shared": shared,
            "verification": ver,
        }
    all_pass = bool(
        all(checks.values())
        and all(v["pass"] for v in animal_checks.values())
        and len(animal_checks) == len(ANIMALS)
    )
    summary = {
        "path": TEMPLATES_PATH,
        "sha256": actual_sha,
        "checks": checks,
        "animal_checks": animal_checks,
        "n_animals": len(animal_checks),
        "pass": all_pass,
    }
    _require(all_pass, f"G-DATA template verification failed: {summary}")
    return templates, summary


def compute_metrics(
    truth: str,
    pp: dict,
    phi_true: np.ndarray,
    share_real: np.ndarray,
) -> dict:
    phi = _arr(pp["phi"])
    sigma2 = _arr(pp["sigma2"])
    share_hat = _arr(pp["share_hat"])
    share_real = _arr(share_real)
    phi_corr = _corr(phi, phi_true)
    share_corr = _corr(share_hat, share_real)
    share_med_hat = float(np.median(share_hat))
    share_mean_hat = float(np.mean(share_hat))
    share_real_med = float(np.median(share_real))
    metrics = {
        "phi_corr": phi_corr,
        "phi_mae": float(np.mean(np.abs(phi - phi_true))),
        "phi_med": float(np.median(phi)),
        "phi_cap_fraction": float(np.mean(phi >= 0.99)),
        "sigma2_med": float(np.median(sigma2)),
        "drift_share_med": share_med_hat,
        "drift_share_med_hat": share_med_hat,
        "drift_share_mean": share_mean_hat,
        "drift_share_real_sample_med": share_real_med,
        "drift_share_corr": share_corr,
        "drift_share_mae": float(np.mean(np.abs(share_hat - share_real))),
        "drift_share_overestimate": float(share_med_hat - share_real_med),
        "spurious_shared_fraction_med": float(np.median(1.0 - share_hat)),
        "spurious_shared_fraction_mean": float(np.mean(1.0 - share_hat)),
        "spurious_drift_fraction_med": share_med_hat,
        "spurious_drift_fraction_mean": share_mean_hat,
        "phi_true_med": float(np.median(phi_true)),
        "phi_true_min": float(np.min(phi_true)),
        "phi_true_max": float(np.max(phi_true)),
        "share_hat_min": float(np.min(share_hat)),
        "share_hat_max": float(np.max(share_hat)),
    }
    if truth == "T_SHARED":
        # Descriptive aliases for the pure-shared row; no share_corr gate.
        metrics["drift_share_mae"] = float(np.mean(share_hat))
    return metrics


def _compare(value, op: str, threshold) -> dict:
    ok = False
    if value is not None and _finite_scalar(value):
        v = float(value)
        t = float(threshold)
        if op == ">=":
            ok = bool(v >= t)
        elif op == "<=":
            ok = bool(v <= t)
        elif op == "==":
            ok = bool(v == t)
        else:
            raise ValueError(f"unknown op: {op}")
    return {
        "value": None if value is None else float(value),
        "op": op,
        "threshold": float(threshold),
        "pass": ok,
    }


def per_animal_threshold_checks(truth: str, cell: dict, thr: dict) -> dict:
    m = cell["metrics"]
    dD = cell["delta_ll_vs_drift_only"]
    dS = cell["delta_ll_vs_shared_only"]
    checks = {}
    if truth == "T_SHARED":
        p = thr["T_SHARED"]["per_animal"]
        checks["delta_ll_vs_drift_only_min"] = _compare(dD, ">=", p["delta_ll_vs_drift_only_min"])
        checks["drift_share_med_max"] = _compare(
            m["drift_share_med"], "<=", p["drift_share_med_max"]
        )
        checks["phi_med_max"] = _compare(m["phi_med"], "<=", p["phi_med_max"])
        checks["phi_cap_fraction_max"] = _compare(
            m["phi_cap_fraction"], "<=", p["phi_cap_fraction_max"]
        )
    elif truth == "T_IND_OU":
        p = thr["T_IND_OU"]["per_animal"]
        checks["delta_ll_vs_drift_only_max"] = _compare(
            dD, "<=", p["delta_ll_vs_drift_only_max"]
        )
        checks["delta_ll_vs_shared_only_min"] = _compare(
            dS, ">=", p["delta_ll_vs_shared_only_min"]
        )
        checks["drift_share_med_min"] = _compare(
            m["drift_share_med"], ">=", p["drift_share_med_min"]
        )
        checks["spurious_shared_fraction_med_max"] = _compare(
            m["spurious_shared_fraction_med"],
            "<=",
            p["spurious_shared_fraction_med_max"],
        )
        checks["phi_mae_max"] = _compare(m["phi_mae"], "<=", p["phi_mae_max"])
    elif truth == "T_SHARED_OU":
        p = thr["T_SHARED_OU"]["per_animal"]
        checks["delta_ll_vs_drift_only_min"] = _compare(
            dD, ">=", p["delta_ll_vs_drift_only_min"]
        )
        checks["delta_ll_vs_shared_only_min"] = _compare(
            dS, ">=", p["delta_ll_vs_shared_only_min"]
        )
        checks["drift_share_corr_min"] = _compare(
            m["drift_share_corr"], ">=", p["drift_share_corr_min"]
        )
        checks["drift_share_mae_max"] = _compare(
            m["drift_share_mae"], "<=", p["drift_share_mae_max"]
        )
        checks["phi_mae_max"] = _compare(m["phi_mae"], "<=", p["phi_mae_max"])
    elif truth == "T_SHARED_RW":
        p = thr["T_SHARED_RW"]["per_animal"]
        checks["delta_ll_vs_drift_only_min"] = _compare(
            dD, ">=", p["delta_ll_vs_drift_only_min"]
        )
        checks["drift_share_overestimate_max"] = _compare(
            m["drift_share_overestimate"],
            "<=",
            p["drift_share_overestimate_max"],
        )
        checks["drift_share_med_max"] = _compare(
            m["drift_share_med"], "<=", p["drift_share_med_max"]
        )
    else:
        raise ValueError(f"unknown truth: {truth}")
    return checks


def cohort_threshold_checks(truth: str, cells: list[dict], thr: dict) -> dict:
    checks = {}
    if truth == "T_SHARED":
        checks["n_animals"] = _compare(len(cells), "==", thr["T_SHARED"]["cohort"]["n_animals"])
        return checks
    if truth == "T_IND_OU":
        c = thr["T_IND_OU"]["cohort"]
        med_share = _median_or_none([x["metrics"]["drift_share_med"] for x in cells])
        phi_corrs = [x["metrics"]["phi_corr"] for x in cells]
        med_phi_corr = _median_or_none(phi_corrs)
        n_ge = int(sum(1 for v in phi_corrs if v is not None and float(v) >= float(c["phi_corr_ge_threshold"])))
        checks["drift_share_med_median_min"] = _compare(
            med_share, ">=", c["drift_share_med_median_min"]
        )
        checks["phi_corr_median_min"] = _compare(
            med_phi_corr, ">=", c["phi_corr_median_min"]
        )
        checks["n_phi_corr_ge_min"] = _compare(n_ge, ">=", c["n_phi_corr_ge_min"])
        checks["n_phi_corr_ge_min"]["phi_corr_ge_threshold"] = float(c["phi_corr_ge_threshold"])
        return checks
    if truth == "T_SHARED_OU":
        c = thr["T_SHARED_OU"]["cohort"]
        phi_corrs = [x["metrics"]["phi_corr"] for x in cells]
        share_corrs = [x["metrics"]["drift_share_corr"] for x in cells]
        med_phi_corr = _median_or_none(phi_corrs)
        med_share_corr = _median_or_none(share_corrs)
        n_ge = int(sum(1 for v in phi_corrs if v is not None and float(v) >= float(c["phi_corr_ge_threshold"])))
        checks["phi_corr_median_min"] = _compare(
            med_phi_corr, ">=", c["phi_corr_median_min"]
        )
        checks["n_phi_corr_ge_min"] = _compare(n_ge, ">=", c["n_phi_corr_ge_min"])
        checks["n_phi_corr_ge_min"]["phi_corr_ge_threshold"] = float(c["phi_corr_ge_threshold"])
        checks["drift_share_corr_median_min"] = _compare(
            med_share_corr, ">=", c["drift_share_corr_median_min"]
        )
        return checks
    if truth == "T_SHARED_RW":
        c = thr["T_SHARED_RW"]["cohort"]
        med_phi_med = _median_or_none([x["metrics"]["phi_med"] for x in cells])
        checks["phi_med_median_min"] = _compare(
            med_phi_med, ">=", c["phi_med_median_min"]
        )
        return checks
    raise ValueError(f"unknown truth: {truth}")


def _all_finite_numeric(obj: Any, allow_none_keys: tuple[str, ...] = ()) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in allow_none_keys and v is None:
                continue
            if not _all_finite_numeric(v, allow_none_keys):
                return False
        return True
    if isinstance(obj, (list, tuple)):
        return all(_all_finite_numeric(v, allow_none_keys) for v in obj)
    if isinstance(obj, (bool, str)) or obj is None:
        return True
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return bool(math.isfinite(float(obj)))
    return True


def _build_cell(
    proto: dict,
    proto_info: dict,
    templates: dict,
    template_summary: dict,
    truth: str,
    animal: str,
) -> dict:
    t0 = time.time()
    cfg = dict(proto["model"]["estimator_cfg"])
    em_cfg = dict(proto["model"]["shared_only_em_cfg"])
    tpl = templates[animal]
    base = _arr(tpl["base"])
    shared = _arr(tpl["shared"])
    ver = tpl["verification"]
    simseed = _seed_stream("sim", truth, animal)
    Y, truth_data = jm.simulate_template_truth(
        base, shared, truth, simseed, PHI_GRID, TAU_GRID, RW_GRID
    )
    Y = np.ascontiguousarray(Y, dtype=np.float64)
    _require(Y.shape == (TOTAL_BINS, 40), f"unexpected simulated Y shape: {Y.shape}")
    counts_sha = _sha_bytes(Y.tobytes())
    Yfit = np.ascontiguousarray(Y[:FIT_BINS][:, POOL], dtype=np.float64)
    _require(Yfit.shape == (FIT_BINS, len(POOL)), f"unexpected Yfit shape: {Yfit.shape}")
    u_true_pool = _arr(truth_data["u"][:FIT_BINS][:, POOL])
    if truth.startswith("T_SHARED"):
        shared_true_pool = _arr(shared[:FIT_BINS][:, POOL])
    else:
        shared_true_pool = np.zeros((FIT_BINS, len(POOL)), dtype=np.float64)
    sv_real = np.var(shared_true_pool, axis=0, ddof=0)
    dv_real = np.var(u_true_pool, axis=0, ddof=0)
    if truth == "T_SHARED":
        share_real = np.zeros(len(POOL), dtype=np.float64)
    else:
        share_real = dv_real / (sv_real + dv_real + 1e-30)
    phi_true = _arr(truth_data["phi"])[list(POOL)]
    _require(phi_true.shape == (len(POOL),), "bad truth phi shape")

    # Drift-only null: 28 independent unit nulls.
    null_fits = []
    for j in range(len(POOL)):
        null_fits.append(
            jm.fit_unit_null(
                Yfit[:, j], DT, cfg, iters=int(cfg["null_iters"])
            )
        )
    ll_drift = float(sum(float(r["loglik"]) for r in null_fits))

    # Shared-only baseline from m6 fit with zero drift parameters.
    m6_seed = _seed_stream("m6_shared", truth, animal)
    fit_s = m6_plds.fit_plds(
        Yfit,
        K_LATENT,
        DT,
        "poisson",
        em_cfg,
        np.random.default_rng(m6_seed),
    )
    p0 = _fit_attr(fit_s, "params")
    ps = _copy_base_params(p0)
    ps["phi"] = np.zeros(len(POOL), dtype=np.float64)
    ps["sigma2"] = np.full(len(POOL), 1e-4, dtype=np.float64)
    ps["v0"] = np.full(len(POOL), 1e-4, dtype=np.float64)
    est_shared = jm.laplace_estep(
        Yfit,
        ps,
        DT,
        x_init=None,
        max_newton=int(cfg["e_step_max_newton"]),
        tol=float(cfg["e_step_tol"]),
    )
    ll_shared = float(est_shared["loglik"])
    rho_s = float(np.max(np.abs(np.linalg.eigvals(ps["A"]))))

    # Joint shared + independent drift estimator.
    pp, est_final, fs, extra = jm.fit_estimator(Yfit, K_LATENT, DT, cfg)
    fs_params = fs["params"]
    ll_joint = float(fs["loglik"])
    ll_joint_final = float(est_final["loglik"])
    delta_d = float(ll_joint - ll_drift)
    delta_s = float(ll_joint - ll_shared)
    rho_pp = float(np.max(np.abs(np.linalg.eigvals(_arr(pp["A"])))))
    rho_fs = float(np.max(np.abs(np.linalg.eigvals(_arr(fs_params["A"])))))
    shared_var = jm.stationary_shared_var(pp)
    drift_var = _arr(pp["sigma2"]) / np.maximum(1.0 - _arr(pp["phi"]) ** 2, 1e-30)
    share_hat = drift_var / (shared_var + drift_var + 1e-30)
    pp = dict(pp)
    pp["share_hat"] = share_hat
    metrics = compute_metrics(truth, pp, phi_true, share_real)

    phi_hat = _arr(pp["phi"])
    sigma2_hat = _arr(pp["sigma2"])
    v0_hat = _arr(pp["v0"])
    pp_params = {
        "A": _arr(pp["A"]),
        "Q": _arr(pp["Q"]),
        "mu0": _arr(pp["mu0"]),
        "V0": _arr(pp["V0"]),
        "C": _arr(pp["C"]),
        "b": _arr(pp["b"]),
        "phi": phi_hat,
        "sigma2": sigma2_hat,
        "v0": v0_hat,
    }
    fs_params_out = {
        "A": _arr(fs_params["A"]),
        "Q": _arr(fs_params["Q"]),
        "mu0": _arr(fs_params["mu0"]),
        "V0": _arr(fs_params["V0"]),
        "C": _arr(fs_params["C"]),
        "b": _arr(fs_params["b"]),
    }
    pp_finite = all(_finite_array(pp_params[k]) for k in pp_params)
    fs_finite = all(_finite_array(fs_params_out[k]) for k in fs_params_out)
    est_final_finite = bool(
        _finite_scalar(est_final.get("loglik"))
        and _finite_scalar(est_final.get("logjoint"))
        and _finite_scalar(est_final.get("logdet"))
        and isinstance(est_final.get("newton_iters"), (int, np.integer))
        and isinstance(est_final.get("newton_converged"), (bool, np.bool_))
    )
    est_shared_finite = bool(
        _finite_scalar(est_shared.get("loglik"))
        and _finite_scalar(est_shared.get("logjoint"))
        and _finite_scalar(est_shared.get("logdet"))
        and isinstance(est_shared.get("newton_iters"), (int, np.integer))
        and isinstance(est_shared.get("newton_converged"), (bool, np.bool_))
    )
    metrics_finite = bool(_all_finite_numeric(metrics, allow_none_keys=("phi_corr", "drift_share_corr")))
    opt_fields_finite = bool(
        isinstance(fs.get("iterations"), (int, np.integer))
        and isinstance(fs.get("coord_steps"), (int, np.integer))
        and isinstance(fs.get("converged"), (bool, np.bool_))
        and isinstance(fs.get("newton_converged"), (bool, np.bool_))
        and isinstance(fs.get("newton_iters"), (int, np.integer))
        and isinstance(fs.get("phase1_stop"), str)
        and isinstance(fs.get("coord_stop"), str)
        and isinstance(fs.get("stop_reason"), str)
        and all(_finite_scalar(h) for h in fs.get("history", []))
        and _finite_scalar(ll_joint)
        and _finite_scalar(ll_joint_final)
        and _finite_scalar(ll_drift)
        and _finite_scalar(ll_shared)
        and _finite_scalar(rho_pp)
        and _finite_scalar(rho_fs)
        and _finite_scalar(rho_s)
        and _finite_scalar(_fit_attr(fit_s, "fit_loglik_laplace"))
        and _finite_scalar(_fit_attr(fit_s, "em_iterations"))
    )
    structural = proto["gate_thresholds"]["structural"]
    structural_checks = {
        "finite_all": bool(
            pp_finite
            and fs_finite
            and est_final_finite
            and est_shared_finite
            and metrics_finite
            and opt_fields_finite
        ),
        "spectral_radius_A_ok": bool(
            rho_pp <= float(structural["spectral_radius_A_max"])
            and rho_fs <= float(structural["spectral_radius_A_max"])
            and rho_s <= float(structural["spectral_radius_A_max"])
        ),
        "phi_range_ok": bool(
            np.isfinite(phi_hat).all()
            and np.all(phi_hat >= float(structural["phi_min"]))
            and np.all(phi_hat <= float(structural["phi_max"]) + 1e-12)
        ),
        "sigma2_floor_ok": bool(
            np.isfinite(sigma2_hat).all()
            and np.all(sigma2_hat >= float(structural["sigma2_min"]) - 1e-12)
        ),
        "v0_floor_ok": bool(
            np.isfinite(v0_hat).all()
            and np.all(v0_hat >= float(structural["v0_min"]) - 1e-12)
        ),
        "pool_shapes_ok": bool(
            phi_hat.shape == (len(POOL),)
            and sigma2_hat.shape == (len(POOL),)
            and v0_hat.shape == (len(POOL),)
            and np.asarray(share_hat).shape == (len(POOL),)
            and np.asarray(share_real).shape == (len(POOL),)
            and phi_true.shape == (len(POOL),)
            and _arr(pp["C"]).shape == (len(POOL), K_LATENT)
            and _arr(pp["b"]).shape == (len(POOL),)
        ),
        "counts_sha256_match_template": bool(
            ver["counts_sha256"] == template_summary["animal_checks"][animal]["counts_sha256"]
        ),
        "simulated_counts_sha256_ok": bool(
            counts_sha == _sha_bytes(Y.tobytes()) and len(counts_sha) == 64
        ),
        "coord_stop_allowed": bool(
            fs.get("coord_stop") in structural["allowed_coord_stops"]
        ),
        "coord_steps_ok": bool(
            int(fs.get("coord_steps", 10**9)) <= int(structural["coord_steps_max"])
        ),
        "shared_only_newton_finite": bool(est_shared_finite),
        "joint_newton_finite": bool(est_final_finite),
        "opt_fields_finite": bool(opt_fields_finite),
        "converged_reported": bool(
            isinstance(fs.get("converged"), (bool, np.bool_))
            and isinstance(fs.get("newton_converged"), (bool, np.bool_))
        ),
        "ll_values_finite": bool(
            all(_finite_scalar(v) for v in (ll_drift, ll_shared, ll_joint, ll_joint_final, delta_d, delta_s))
        ),
        "metrics_scalars_finite": bool(metrics_finite),
    }
    structural_pass = bool(all(structural_checks[k] for k in STRUCTURAL_KEYS))

    cell = {
        "schema": CELL_SCHEMA,
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": proto_info["design_doc_sha256"],
        "animal": animal,
        "truth": truth,
        "simseed": int(simseed),
        "templates": {
            "path": TEMPLATES_PATH,
            "artifact_sha256": template_summary["sha256"],
            "source_cell": ver["source_cell"],
            "source_cell_sha256": ver["source_cell_sha256"],
            "template_counts_sha256": ver["counts_sha256"],
            "template_counts_shape": [TOTAL_BINS, 40],
        },
        "template_counts_sha256": ver["counts_sha256"],
        "counts_sha256": counts_sha,
        "counts_shape": [TOTAL_BINS, 40],
        "fit_shape": [FIT_BINS, len(POOL)],
        "pool_units": len(POOL),
        "ll_drift_only": ll_drift,
        "ll_shared_only": ll_shared,
        "ll_joint": ll_joint,
        "ll_joint_final": ll_joint_final,
        "delta_ll_vs_drift_only": delta_d,
        "delta_ll_vs_shared_only": delta_s,
        "shared_only": {
            "fit_seed": int(m6_seed),
            "em_iterations": int(_fit_attr(fit_s, "em_iterations")),
            "converged": bool(_fit_attr(fit_s, "converged")),
            "fit_loglik_laplace": float(_fit_attr(fit_s, "fit_loglik_laplace")),
            "spectral_radius_A": rho_s,
            "params_finite": bool(all(_finite_array(ps[k]) for k in ps)),
            "newton_iters": int(est_shared["newton_iters"]),
            "newton_converged": bool(est_shared["newton_converged"]),
            "laplace_loglik": ll_shared,
            "laplace_logjoint": float(est_shared["logjoint"]),
            "laplace_logdet": float(est_shared["logdet"]),
        },
        "drift_null": {
            "n_units": len(POOL),
            "ll_sum": ll_drift,
            "loglik": [float(r["loglik"]) for r in null_fits],
            "phi": [float(r["phi"]) for r in null_fits],
            "sigma2": [float(r["sigma2"]) for r in null_fits],
            "v0": [float(r["v0"]) for r in null_fits],
            "b": [float(r["b"]) for r in null_fits],
            "iters": [int(r["iters"]) for r in null_fits],
        },
        "joint": {
            "loglik": ll_joint,
            "loglik_final": ll_joint_final,
            "iterations": int(fs["iterations"]),
            "coord_steps": int(fs["coord_steps"]),
            "coord_stop": fs["coord_stop"],
            "phase1_stop": fs["phase1_stop"],
            "stop_reason": fs["stop_reason"],
            "converged": bool(fs["converged"]),
            "newton_iters": int(fs["newton_iters"]),
            "newton_converged": bool(fs["newton_converged"]),
            "history": [float(h) for h in fs.get("history", [])],
            "spectral_radius_A": rho_pp,
            "spectral_radius_A_fs": rho_fs,
            "final_newton_iters": int(est_final["newton_iters"]),
            "final_newton_converged": bool(est_final["newton_converged"]),
            "final_logjoint": float(est_final["logjoint"]),
            "final_logdet": float(est_final["logdet"]),
            "final_newton_finite": bool(est_final_finite),
            "plugin_b_resid": [float(x) for x in _arr(extra["b_resid"])],
        },
        "joint_phi": [float(x) for x in phi_hat],
        "joint_sigma2": [float(x) for x in sigma2_hat],
        "joint_v0": [float(x) for x in v0_hat],
        "joint_share_hat": [float(x) for x in share_hat],
        "share_real": [float(x) for x in share_real],
        "phi_true": [float(x) for x in phi_true],
        "truth_phi_all": [float(x) for x in _arr(truth_data["phi"])],
        "truth_tau_all": [float(x) for x in _arr(truth_data["tau"])],
        "truth_sigma_all": [float(x) for x in _arr(truth_data["sigma"])],
        "params_pp": {k: v.tolist() for k, v in pp_params.items()},
        "params_fs": {k: v.tolist() for k, v in fs_params_out.items()},
        "metrics": metrics,
        "structural_checks": structural_checks,
        "structural_pass": structural_pass,
        "threshold_snapshot": proto["gate_thresholds"][truth],
        "runtime_sec": float(time.time() - t0),
    }
    checks = per_animal_threshold_checks(truth, cell, proto["gate_thresholds"])
    cell["truth_per_animal_checks"] = checks
    cell["truth_per_animal_pass"] = bool(all(v["pass"] for v in checks.values()))
    cell = _jsonable(cell)
    _require(
        _all_finite_numeric(
            cell,
            allow_none_keys=("phi_corr", "drift_share_corr"),
        ),
        f"nonfinite scalar in cell {truth}/{animal}",
    )
    return cell


def _verify_existing_cell(cell: dict, truth: str, animal: str, proto_info: dict) -> None:
    _require(cell.get("schema") == CELL_SCHEMA, "existing cell schema mismatch")
    _require(cell.get("scored") is False and cell.get("promotion") == "none", "existing cell flags mismatch")
    _require(cell.get("protocol_sha256") == PROTOCOL_SHA256, "existing cell protocol_sha256 mismatch")
    _require(
        cell.get("protocol_recalculated_sha256") == proto_info["protocol_recalculated_sha256"],
        "existing cell recalc sha mismatch",
    )
    _require(
        cell.get("animal") == animal and cell.get("truth") == truth,
        "existing cell animal/truth mismatch",
    )


def run_check() -> dict:
    proto, proto_info = load_protocol()
    refs = verify_reference_artifacts(proto)
    templates, tpl_summary = verify_templates(proto)
    out = {
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256_constant": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": proto_info["design_doc_sha256"],
        "protocol_checks": proto_info["checks"],
        "protocol_pass": proto_info["pass"],
        "reference_artifacts": {
            "n_checked": refs["n_checked"],
            "mismatches": refs["mismatches"],
            "pass": refs["pass"],
        },
        "templates": {
            "path": TEMPLATES_PATH,
            "sha256": tpl_summary["sha256"],
            "n_animals": tpl_summary["n_animals"],
            "checks": tpl_summary["checks"],
            "animal_pass": {a: tpl_summary["animal_checks"][a]["pass"] for a in ANIMALS},
            "pass": tpl_summary["pass"],
        },
        "n_animals": len(ANIMALS),
        "n_truths": len(TRUTHS),
        "n_cells_expected": len(ANIMALS) * len(TRUTHS),
        "pass": bool(proto_info["pass"] and refs["pass"] and tpl_summary["pass"]),
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    _require(out["pass"], f"P1 joint drift check failed: {out}")
    return out


def run_sim_cell(truth: str, animal: str) -> dict:
    _require(truth in TRUTHS, f"unknown truth: {truth}")
    _require(animal in ANIMALS, f"unknown animal: {animal}")
    proto, proto_info = load_protocol()
    verify_reference_artifacts(proto)
    templates, tpl_summary = verify_templates(proto)
    path = _cell_path(truth, animal)
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        _verify_existing_cell(existing, truth, animal, proto_info)
        out = {
            "status": "skipped_existing",
            "truth": truth,
            "animal": animal,
            "path": _rel(path),
            "sha256": _sha_file(path),
            "structural_pass": existing.get("structural_pass"),
            "truth_per_animal_pass": existing.get("truth_per_animal_pass"),
            "ll_joint": existing.get("ll_joint"),
        }
        print(json.dumps(out, indent=1, sort_keys=True))
        return existing
    _require(
        proto.get("gate_thresholds", {}).get("overall", {}).get("real_panel_joint_fit_in_this_protocol") is False,
        "protocol real-panel scope changed",
    )
    cell = _build_cell(proto, proto_info, templates, tpl_summary, truth, animal)
    _write_json(path, cell)
    out = {
        "status": "written",
        "truth": truth,
        "animal": animal,
        "path": _rel(path),
        "sha256": _sha_file(path),
        "simseed": cell["simseed"],
        "ll_drift_only": cell["ll_drift_only"],
        "ll_shared_only": cell["ll_shared_only"],
        "ll_joint": cell["ll_joint"],
        "ll_joint_final": cell["ll_joint_final"],
        "delta_ll_vs_drift_only": cell["delta_ll_vs_drift_only"],
        "delta_ll_vs_shared_only": cell["delta_ll_vs_shared_only"],
        "structural_pass": cell["structural_pass"],
        "truth_per_animal_pass": cell["truth_per_animal_pass"],
        "metrics": cell["metrics"],
        "runtime_sec": cell["runtime_sec"],
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    return cell


def _cell_summary_for_score(truth: str, animal: str, cell: dict, path: Path) -> dict:
    m = cell["metrics"]
    return {
        "path": _rel(path),
        "cell_sha256": _sha_file(path),
        "animal": animal,
        "truth": truth,
        "simseed": int(cell["simseed"]),
        "counts_sha256": cell["counts_sha256"],
        "template_counts_sha256": cell["template_counts_sha256"],
        "ll_drift_only": float(cell["ll_drift_only"]),
        "ll_shared_only": float(cell["ll_shared_only"]),
        "ll_joint": float(cell["ll_joint"]),
        "ll_joint_final": float(cell["ll_joint_final"]),
        "delta_ll_vs_drift_only": float(cell["delta_ll_vs_drift_only"]),
        "delta_ll_vs_shared_only": float(cell["delta_ll_vs_shared_only"]),
        "metrics": dict(m),
        "joint": {
            "iterations": cell["joint"]["iterations"],
            "coord_steps": cell["joint"]["coord_steps"],
            "coord_stop": cell["joint"]["coord_stop"],
            "converged": cell["joint"]["converged"],
            "newton_converged": cell["joint"]["newton_converged"],
            "newton_iters": cell["joint"]["newton_iters"],
            "spectral_radius_A": cell["joint"]["spectral_radius_A"],
        },
        "shared_only": {
            "em_iterations": cell["shared_only"]["em_iterations"],
            "converged": cell["shared_only"]["converged"],
            "spectral_radius_A": cell["shared_only"]["spectral_radius_A"],
            "newton_converged": cell["shared_only"]["newton_converged"],
            "newton_iters": cell["shared_only"]["newton_iters"],
        },
        "structural_pass": bool(cell["structural_pass"]),
        "truth_per_animal_pass": bool(cell["truth_per_animal_pass"]),
    }


def _build_score(
    proto: dict,
    proto_info: dict,
    cells: dict[str, dict[str, dict]],
    cell_meta: dict[str, dict[str, dict]],
    created_utc: str,
) -> dict:
    thr = proto["gate_thresholds"]
    cells_table = {}
    truth_gates = {}
    all_structural = True
    gate_fin_all = True
    gate_opt_all = True
    gate_data_all = True
    for truth in TRUTHS:
        per_animal = {}
        cells_list = []
        for animal in ANIMALS:
            cell = cells[truth][animal]
            cells_list.append(cell)
            pchecks = per_animal_threshold_checks(truth, cell, thr)
            tpass = bool(all(v["pass"] for v in pchecks.values()))
            spass = bool(cell["structural_pass"])
            all_structural = all_structural and spass
            sc = cell["structural_checks"]
            gate_fin_all = gate_fin_all and all(bool(sc[k]) for k in FIN_KEYS)
            gate_opt_all = gate_opt_all and all(bool(sc[k]) for k in OPT_KEYS)
            gate_data_all = gate_data_all and bool(sc["counts_sha256_match_template"])
            path = contract.ROOT / cell_meta[truth][animal]["path"]
            per_animal[animal] = {
                "path": cell_meta[truth][animal]["path"],
                "cell_sha256": cell_meta[truth][animal]["sha256"],
                "structural_pass": spass,
                "structural_checks": dict(sc),
                "structural_failures": [k for k in STRUCTURAL_KEYS if not bool(sc[k])],
                "threshold_checks": pchecks,
                "threshold_pass": tpass,
                "metrics": dict(cell["metrics"]),
                "delta_ll_vs_drift_only": float(cell["delta_ll_vs_drift_only"]),
                "delta_ll_vs_shared_only": float(cell["delta_ll_vs_shared_only"]),
            }
            cells_table.setdefault(truth, {})[animal] = _cell_summary_for_score(
                truth, animal, cell, path
            )
        cohort = cohort_threshold_checks(truth, cells_list, thr)
        cohort_pass = bool(all(v["pass"] for v in cohort.values()))
        n_struct = int(sum(1 for a in ANIMALS if per_animal[a]["structural_pass"]))
        n_thresh = int(sum(1 for a in ANIMALS if per_animal[a]["threshold_pass"]))
        truth_pass = bool(
            n_struct == len(ANIMALS)
            and n_thresh == len(ANIMALS)
            and cohort_pass
        )
        truth_gates[truth] = {
            "gate": TRUTH_GATE_NAMES[truth],
            "truth": truth,
            "thresholds": thr[truth],
            "n_animals": len(ANIMALS),
            "n_structural_pass": n_struct,
            "n_threshold_pass": n_thresh,
            "per_animal": per_animal,
            "cohort": {
                "checks": cohort,
                "pass": cohort_pass,
            },
            "pass": truth_pass,
        }
    all_four = bool(all(truth_gates[t]["pass"] for t in TRUTHS))
    overall = thr["overall"]
    authorized = bool(
        all_four
        and overall.get("require_all_four_truth_gates") is True
        and overall.get("real_panel_joint_fit_authorized_only_if_all_four_pass") is True
    )
    gates = {
        "G-PROTO": bool(proto_info["pass"]),
        "G-DATA": bool(gate_data_all),
        "G-FIN": bool(gate_fin_all),
        "G-OPT": bool(gate_opt_all),
        "G-NO-REAL": bool(overall.get("real_panel_joint_fit_in_this_protocol") is False),
        "G-SHARED": bool(truth_gates["T_SHARED"]["pass"]),
        "G-IND-OU": bool(truth_gates["T_IND_OU"]["pass"]),
        "G-SHARED-OU": bool(truth_gates["T_SHARED_OU"]["pass"]),
        "G-SHARED-RW": bool(truth_gates["T_SHARED_RW"]["pass"]),
        "G-ALL": bool(all_four),
    }
    score = {
        "schema": SCORE_SCHEMA,
        "created_utc": created_utc,
        "scored": False,
        "promotion": "none",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": proto_info["design_doc_sha256"],
        "protocol_sha256_constant": PROTOCOL_SHA256,
        "schema_protocol": proto.get("schema"),
        "animals_order": list(ANIMALS),
        "priority_animals": list(PRIORITY_ANIMALS),
        "truths": list(TRUTHS),
        "n_cells_expected": len(ANIMALS) * len(TRUTHS),
        "n_cells_found": int(sum(len(cells[t]) for t in TRUTHS)),
        "structural_all_pass": all_structural,
        "truth_gates": truth_gates,
        "gates": gates,
        "all_four_truth_gates_pass": all_four,
        "real_panel_joint_fit_authorized": authorized,
        "real_panel_joint_fit_executed": False,
        "real_panel_joint_fit_in_this_protocol": False,
        "thresholds": thr,
        "cells": cells_table,
        "independence": proto.get("independence", {}),
        "disclosures": proto.get("disclosures", {}),
        "non_goals": proto.get("non_goals", {}),
        "frozen_rule_note": (
            "Gate thresholds and definitions were frozen in the protocol before "
            "formal simulation runs; gate failures are archived as-is and thresholds "
            "are never adjusted post hoc; archived cells are not rerun to change gates."
        ),
    }
    return _jsonable(score)


def _load_all_cells(proto_info: dict) -> tuple[dict[str, dict[str, dict]], dict[str, dict[str, dict]]]:
    cells = {t: {} for t in TRUTHS}
    meta = {t: {} for t in TRUTHS}
    missing = []
    for truth in TRUTHS:
        for animal in ANIMALS:
            path = _cell_path(truth, animal)
            if not path.is_file():
                missing.append(_rel(path))
                continue
            cell = json.loads(path.read_text(encoding="utf-8"))
            _verify_existing_cell(cell, truth, animal, proto_info)
            _require(
                cell.get("template_counts_sha256") == cell.get("templates", {}).get("template_counts_sha256"),
                f"cell template hash mismatch: {truth}/{animal}",
            )
            cells[truth][animal] = cell
            meta[truth][animal] = {
                "path": _rel(path),
                "sha256": _sha_file(path),
            }
    _require(not missing, f"missing cells ({len(missing)}): {missing[:5]}")
    return cells, meta


def run_aggregate() -> dict:
    proto, proto_info = load_protocol()
    refs = verify_reference_artifacts(proto)
    templates, tpl_summary = verify_templates(proto)
    cells, meta = _load_all_cells(proto_info)
    created_utc = _utc_now()
    score = _build_score(proto, proto_info, cells, meta, created_utc)
    score["templates_check"] = {
        "path": TEMPLATES_PATH,
        "sha256": tpl_summary["sha256"],
        "n_animals": tpl_summary["n_animals"],
        "pass": tpl_summary["pass"],
    }
    score["references_check"] = {
        "n_checked": refs["n_checked"],
        "mismatches": refs["mismatches"],
        "pass": refs["pass"],
    }
    # G-DATA also requires the template + reference checks just performed.
    score["gates"]["G-DATA"] = bool(
        score["gates"]["G-DATA"] and refs["pass"] and tpl_summary["pass"]
    )
    _write_json(contract.ROOT / SCORE_PATH, score)
    out = {
        "written": SCORE_PATH,
        "sha256": _sha_file(contract.ROOT / SCORE_PATH),
        "created_utc": created_utc,
        "n_cells_found": score["n_cells_found"],
        "structural_all_pass": score["structural_all_pass"],
        "gates": score["gates"],
        "all_four_truth_gates_pass": score["all_four_truth_gates_pass"],
        "real_panel_joint_fit_authorized": score["real_panel_joint_fit_authorized"],
        "real_panel_joint_fit_executed": score["real_panel_joint_fit_executed"],
        "truth_pass": {t: score["truth_gates"][t]["pass"] for t in TRUTHS},
        "truth_n_threshold_pass": {
            t: score["truth_gates"][t]["n_threshold_pass"] for t in TRUTHS
        },
        "truth_n_structural_pass": {
            t: score["truth_gates"][t]["n_structural_pass"] for t in TRUTHS
        },
        "cohort_pass": {
            t: score["truth_gates"][t]["cohort"]["pass"] for t in TRUTHS
        },
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    return score


def _recompute_truth_from_cell(
    proto: dict,
    templates: dict,
    truth: str,
    animal: str,
    cell: dict,
) -> dict:
    tpl = templates[animal]
    base = _arr(tpl["base"])
    shared = _arr(tpl["shared"])
    simseed_expected = _seed_stream("sim", truth, animal)
    Y, truth_data = jm.simulate_template_truth(
        base, shared, truth, simseed_expected, PHI_GRID, TAU_GRID, RW_GRID
    )
    Y = np.ascontiguousarray(Y, dtype=np.float64)
    counts_sha = _sha_bytes(Y.tobytes())
    Yfit = np.ascontiguousarray(Y[:FIT_BINS][:, POOL], dtype=np.float64)
    u_true_pool = _arr(truth_data["u"][:FIT_BINS][:, POOL])
    shared_true_pool = (
        _arr(shared[:FIT_BINS][:, POOL])
        if truth.startswith("T_SHARED")
        else np.zeros((FIT_BINS, len(POOL)), dtype=np.float64)
    )
    sv = np.var(shared_true_pool, axis=0, ddof=0)
    dv = np.var(u_true_pool, axis=0, ddof=0)
    share_real = (
        np.zeros(len(POOL), dtype=np.float64)
        if truth == "T_SHARED"
        else dv / (sv + dv + 1e-30)
    )
    phi_true = _arr(truth_data["phi"])[list(POOL)]
    pp = {
        "A": _arr(cell["params_pp"]["A"]),
        "Q": _arr(cell["params_pp"]["Q"]),
        "mu0": _arr(cell["params_pp"]["mu0"]),
        "V0": _arr(cell["params_pp"]["V0"]),
        "C": _arr(cell["params_pp"]["C"]),
        "b": _arr(cell["params_pp"]["b"]),
        "phi": _arr(cell["params_pp"]["phi"]),
        "sigma2": _arr(cell["params_pp"]["sigma2"]),
        "v0": _arr(cell["params_pp"]["v0"]),
    }
    shared_var = jm.stationary_shared_var(pp)
    drift_var = pp["sigma2"] / np.maximum(1.0 - pp["phi"] ** 2, 1e-30)
    share_hat = drift_var / (shared_var + drift_var + 1e-30)
    pp["share_hat"] = share_hat
    metrics = compute_metrics(truth, pp, phi_true, share_real)
    return {
        "simseed_expected": int(simseed_expected),
        "simulated_counts_sha256": counts_sha,
        "Y": Y,
        "Yfit": Yfit,
        "share_real": share_real,
        "share_hat": share_hat,
        "phi_true": phi_true,
        "metrics": metrics,
    }


def _close_numeric(a: Any, b: Any, tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    if isinstance(a, (str,)) or isinstance(b, (str,)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_close_numeric(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_close_numeric(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(
        b, (int, float, np.integer, np.floating)
    ):
        return bool(abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b))))
    return a == b


def _recompute_structural_checks(cell: dict, proto: dict, recomputed: dict) -> dict:
    structural = proto["gate_thresholds"]["structural"]
    pp = {k: _arr(v) for k, v in cell["params_pp"].items()}
    fs = {k: _arr(v) for k, v in cell["params_fs"].items()}
    phi = pp["phi"]
    sigma2 = pp["sigma2"]
    v0 = pp["v0"]
    rho_pp = float(
        np.max(np.abs(np.linalg.eigvals(pp["A"])))
    )
    rho_fs = float(
        np.max(np.abs(np.linalg.eigvals(fs["A"])))
    )
    k_shared = _arr(cell["params_pp"]["C"]).shape[1]
    # Recompute residual consistency checks that do not require refitting.
    metric_close = _close_numeric(cell["metrics"], recomputed["metrics"], 1e-9)
    share_close = _close_numeric(
        cell["joint_share_hat"], recomputed["share_hat"].tolist(), 1e-9
    )
    share_real_close = _close_numeric(
        cell["share_real"], recomputed["share_real"].tolist(), 1e-9
    )
    phi_true_close = _close_numeric(
        cell["phi_true"], recomputed["phi_true"].tolist(), 1e-9
    )
    j = cell["joint"]
    so = cell["shared_only"]
    counts_sha = cell.get("counts_sha256")
    template_sha = cell.get("template_counts_sha256")
    # Structural checks are the recorded checks; consistency flags are separate.
    recorded = dict(cell.get("structural_checks", {}))
    recomputed_core = {
        "finite_all": bool(
            _all_finite_numeric(pp, allow_none_keys=())
            and _all_finite_numeric(fs, allow_none_keys=())
            and _all_finite_numeric(cell["metrics"], allow_none_keys=("phi_corr", "drift_share_corr"))
            and _finite_scalar(cell["ll_joint"])
            and _finite_scalar(cell["ll_joint_final"])
            and _finite_scalar(cell["ll_drift_only"])
            and _finite_scalar(cell["ll_shared_only"])
            and _finite_scalar(cell["delta_ll_vs_drift_only"])
            and _finite_scalar(cell["delta_ll_vs_shared_only"])
            and _finite_scalar(rho_pp)
            and _finite_scalar(rho_fs)
            and _finite_scalar(so["spectral_radius_A"])
            and _finite_scalar(so["fit_loglik_laplace"])
            and _finite_scalar(so["laplace_loglik"])
            and _finite_scalar(so["laplace_logjoint"])
            and _finite_scalar(so["laplace_logdet"])
            and _finite_scalar(j["final_logjoint"])
            and _finite_scalar(j["final_logdet"])
            and _finite_scalar(j["loglik_final"])
        ),
        "spectral_radius_A_ok": bool(
            rho_pp <= float(structural["spectral_radius_A_max"])
            and rho_fs <= float(structural["spectral_radius_A_max"])
            and float(so["spectral_radius_A"]) <= float(structural["spectral_radius_A_max"])
        ),
        "phi_range_ok": bool(
            np.isfinite(phi).all()
            and np.all(phi >= float(structural["phi_min"]))
            and np.all(phi <= float(structural["phi_max"]) + 1e-12)
        ),
        "sigma2_floor_ok": bool(
            np.isfinite(sigma2).all()
            and np.all(sigma2 >= float(structural["sigma2_min"]) - 1e-12)
        ),
        "v0_floor_ok": bool(
            np.isfinite(v0).all()
            and np.all(v0 >= float(structural["v0_min"]) - 1e-12)
        ),
        "pool_shapes_ok": bool(
            phi.shape == (len(POOL),)
            and sigma2.shape == (len(POOL),)
            and v0.shape == (len(POOL),)
            and _arr(cell["joint_share_hat"]).shape == (len(POOL),)
            and _arr(cell["share_real"]).shape == (len(POOL),)
            and _arr(cell["phi_true"]).shape == (len(POOL),)
            and _arr(pp["C"]).shape == (len(POOL), K_LATENT)
            and _arr(pp["b"]).shape == (len(POOL),)
        ),
        "counts_sha256_match_template": bool(
            template_sha
            == cell.get("templates", {}).get("template_counts_sha256")
        ),
        "simulated_counts_sha256_ok": bool(
            counts_sha == recomputed["simulated_counts_sha256"]
            and counts_sha == _sha_bytes(recomputed["Y"].tobytes())
        ),
        "coord_stop_allowed": bool(j["coord_stop"] in structural["allowed_coord_stops"]),
        "coord_steps_ok": bool(int(j["coord_steps"]) <= int(structural["coord_steps_max"])),
        "shared_only_newton_finite": bool(
            _finite_scalar(so["laplace_loglik"])
            and _finite_scalar(so["laplace_logjoint"])
            and _finite_scalar(so["laplace_logdet"])
            and isinstance(so["newton_iters"], int)
        ),
        "joint_newton_finite": bool(
            _finite_scalar(j["loglik_final"])
            and _finite_scalar(j["final_logjoint"])
            and _finite_scalar(j["final_logdet"])
            and isinstance(j["final_newton_iters"], int)
        ),
        "opt_fields_finite": bool(
            isinstance(j["iterations"], int)
            and isinstance(j["coord_steps"], int)
            and isinstance(j["newton_iters"], int)
            and isinstance(so["em_iterations"], int)
            and isinstance(so["newton_iters"], int)
            and all(_finite_scalar(h) for h in j.get("history", []))
            and _finite_scalar(j["spectral_radius_A"])
            and _finite_scalar(j["spectral_radius_A_fs"])
            and _finite_scalar(so["spectral_radius_A"])
            and all(_finite_scalar(x) for x in j.get("plugin_b_resid", []))
        ),
        "converged_reported": bool(
            isinstance(j["converged"], bool)
            and isinstance(j["newton_converged"], bool)
            and isinstance(so["converged"], bool)
            and isinstance(so["newton_converged"], bool)
        ),
        "ll_values_finite": bool(
            all(
                _finite_scalar(v)
                for v in (
                    cell["ll_joint"],
                    cell["ll_joint_final"],
                    cell["ll_drift_only"],
                    cell["ll_shared_only"],
                    cell["delta_ll_vs_drift_only"],
                    cell["delta_ll_vs_shared_only"],
                )
            )
        ),
        "metrics_scalars_finite": bool(
            _all_finite_numeric(cell["metrics"], allow_none_keys=("phi_corr", "drift_share_corr"))
        ),
    }
    return {
        "recorded": recorded,
        "recomputed": recomputed_core,
        "metric_recompute_close": bool(
            metric_close and share_close and share_real_close and phi_true_close
        ),
        "recorded_equal_recomputed": bool(recorded == recomputed_core),
        "structural_pass_consistent": bool(
            bool(cell.get("structural_pass")) == bool(all(recomputed_core[k] for k in STRUCTURAL_KEYS))
            and bool(cell.get("structural_pass")) == bool(all(recorded.get(k, False) for k in STRUCTURAL_KEYS))
        ),
        "deltas_close": bool(
            abs(
                float(cell["delta_ll_vs_drift_only"])
                - float(cell["ll_joint"] - cell["ll_drift_only"])
            )
            <= 1e-9 * max(1.0, abs(float(cell["ll_joint"])))
            and abs(
                float(cell["delta_ll_vs_shared_only"])
                - float(cell["ll_joint"] - cell["ll_shared_only"])
            )
            <= 1e-9 * max(1.0, abs(float(cell["ll_joint"])))
        ),
    }


def run_validate() -> dict:
    proto, proto_info = load_protocol()
    refs = verify_reference_artifacts(proto)
    templates, tpl_summary = verify_templates(proto)
    score_path = contract.ROOT / SCORE_PATH
    _require(score_path.is_file(), f"missing score: {SCORE_PATH}")
    score = json.loads(score_path.read_text(encoding="utf-8"))
    cells, meta = _load_all_cells(proto_info)
    checks = {
        "protocol_pass": bool(proto_info["pass"]),
        "refs_pass": bool(refs["pass"]),
        "templates_pass": bool(tpl_summary["pass"]),
        "score_schema": score.get("schema") == SCORE_SCHEMA,
        "score_scored_false": score.get("scored") is False,
        "score_promotion_none": score.get("promotion") == "none",
        "score_protocol_path": score.get("protocol_path") == PROTOCOL_PATH,
        "score_protocol_sha_constant": score.get("protocol_sha256") == PROTOCOL_SHA256,
        "score_protocol_sha_recalc": score.get("protocol_recalculated_sha256") == PROTOCOL_SHA256,
        "score_design_doc": score.get("design_doc") == DESIGN_DOC,
        "score_design_doc_sha": score.get("design_doc_sha256") == proto_info["design_doc_sha256"],
        "score_n_cells": score.get("n_cells_found") == len(ANIMALS) * len(TRUTHS),
        "all_cells_flags": bool(
            all(
                cells[t][a].get("scored") is False
                and cells[t][a].get("promotion") == "none"
                and cells[t][a].get("protocol_sha256") == PROTOCOL_SHA256
                and cells[t][a].get("protocol_recalculated_sha256") == PROTOCOL_SHA256
                for t in TRUTHS
                for a in ANIMALS
            )
        ),
    }
    cell_consistency = {}
    all_cell_consistency = True
    all_metric_recompute = True
    all_counts_recompute = True
    n_structural_pass = 0
    for truth in TRUTHS:
        cell_consistency[truth] = {}
        for animal in ANIMALS:
            cell = cells[truth][animal]
            rec = _recompute_truth_from_cell(proto, templates, truth, animal, cell)
            sc = _recompute_structural_checks(cell, proto, rec)
            pchecks_recomputed = per_animal_threshold_checks(truth, cell, proto["gate_thresholds"])
            pchecks_consistent = _close_numeric(
                pchecks_recomputed, cell.get("truth_per_animal_checks", {}), 1e-9
            ) and bool(
                bool(cell.get("truth_per_animal_pass"))
                == bool(all(v["pass"] for v in pchecks_recomputed.values()))
            )
            c = {
                "simseed_ok": int(cell["simseed"]) == rec["simseed_expected"],
                "counts_sha256_recomputed_ok": bool(
                    cell["counts_sha256"] == rec["simulated_counts_sha256"]
                ),
                "template_sha_ok": bool(
                    cell["template_counts_sha256"] == tpl_summary["animal_checks"][animal]["counts_sha256"]
                    and cell["templates"]["artifact_sha256"] == tpl_summary["sha256"]
                    and cell["templates"]["source_cell_sha256"] == tpl_summary["animal_checks"][animal]["source_cell_sha256"]
                ),
                "metric_recompute_close": bool(sc["metric_recompute_close"]),
                "recorded_structural_equal_recomputed": bool(sc["recorded_equal_recomputed"]),
                "structural_pass_consistent": bool(sc["structural_pass_consistent"]),
                "deltas_close": bool(sc["deltas_close"]),
                "per_animal_checks_consistent": bool(pchecks_consistent),
                "cell_sha_matches_score": bool(
                    score["cells"][truth][animal]["cell_sha256"]
                    == meta[truth][animal]["sha256"]
                ),
            }
            all_ok = bool(all(c.values()))
            all_cell_consistency = all_cell_consistency and all_ok
            all_metric_recompute = all_metric_recompute and c["metric_recompute_close"]
            all_counts_recompute = all_counts_recompute and c["counts_sha256_recomputed_ok"]
            if cell.get("structural_pass"):
                n_structural_pass += 1
            cell_consistency[truth][animal] = {
                "checks": c,
                "pass": all_ok,
                "metric_recompute_close": c["metric_recompute_close"],
                "counts_sha256_recomputed_ok": c["counts_sha256_recomputed_ok"],
            }
    checks.update({
        "all_24_cells_consistent": bool(
            all_cell_consistency and len(cell_consistency) == len(TRUTHS)
            and all(len(v) == len(ANIMALS) for v in cell_consistency.values())
        ),
        "all_metric_recompute_close": bool(all_metric_recompute),
        "all_counts_sha256_recomputed_ok": bool(all_counts_recompute),
        "score_flags_and_scope": bool(
            score.get("schema_protocol") == PROTOCOL_SCHEMA
            and score.get("all_four_truth_gates_pass") == bool(all(score["truth_gates"][t]["pass"] for t in TRUTHS))
            and score.get("real_panel_joint_fit_executed") is False
            and score.get("real_panel_joint_fit_in_this_protocol") is False
            and score.get("real_panel_joint_fit_authorized")
            == bool(
                all(score["truth_gates"][t]["pass"] for t in TRUTHS)
                and proto["gate_thresholds"]["overall"]["real_panel_joint_fit_authorized_only_if_all_four_pass"]
            )
            and score.get("gates", {}).get("G-NO-REAL") is True
        ),
        "score_gates_equal_recomputed": bool(
            score.get("gates", {}).get("G-FIN")
            == bool(all(all(bool(cells[t][a]["structural_checks"][k]) for k in FIN_KEYS) for t in TRUTHS for a in ANIMALS))
            and score.get("gates", {}).get("G-OPT")
            == bool(all(all(bool(cells[t][a]["structural_checks"][k]) for k in OPT_KEYS) for t in TRUTHS for a in ANIMALS))
            and score.get("gates", {}).get("G-ALL")
            == bool(all(score["truth_gates"][t]["pass"] for t in TRUTHS))
        ),
    })
    # Rebuild score from cells for exact hash/field consistency, excluding the
    # aggregate-added check blocks by rebuilding then comparing common fields.
    rebuilt = _build_score(proto, proto_info, cells, meta, score.get("created_utc", ""))
    score_with_extras = dict(rebuilt)
    score_with_extras["templates_check"] = score.get("templates_check")
    score_with_extras["references_check"] = score.get("references_check")
    score_with_extras["gates"] = dict(rebuilt["gates"])
    score_with_extras["gates"]["G-DATA"] = score["gates"].get("G-DATA")
    score_recalc_equal = _close_numeric(score, _jsonable(score_with_extras), 1e-12)
    checks["score_recalc_equal"] = bool(score_recalc_equal)
    checks["score_templates_check_matches"] = bool(
        _close_numeric(
            score.get("templates_check"),
            {
                "path": TEMPLATES_PATH,
                "sha256": tpl_summary["sha256"],
                "n_animals": tpl_summary["n_animals"],
                "pass": tpl_summary["pass"],
            },
            1e-12,
        )
    )
    checks["score_references_check_matches"] = bool(
        _close_numeric(
            score.get("references_check"),
            {
                "n_checked": refs["n_checked"],
                "mismatches": refs["mismatches"],
                "pass": refs["pass"],
            },
            1e-12,
        )
    )
    checks["score_gdata_consistent"] = bool(
        score["gates"].get("G-DATA")
        == bool(
            score.get("gates", {}).get("G-DATA") is not None
            and all(
                cells[t][a]["structural_checks"]["counts_sha256_match_template"]
                for t in TRUTHS
                for a in ANIMALS
            )
            and tpl_summary["pass"]
            and refs["pass"]
        )
    )
    all_pass = bool(all(checks.values()))
    validation = {
        "schema": VALIDATION_SCHEMA,
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": proto_info["design_doc_sha256"],
        "score_path": SCORE_PATH,
        "score_sha256": _sha_file(score_path),
        "cell_sha256": {
            truth: {animal: meta[truth][animal]["sha256"] for animal in ANIMALS}
            for truth in TRUTHS
        },
        "checks": checks,
        "all_pass": all_pass,
        "n_cells_checked": len(ANIMALS) * len(TRUTHS),
        "n_cells_structural_pass": int(n_structural_pass),
        "cell_consistency": cell_consistency,
        "scientific_status": {
            "structural_all_pass": bool(n_structural_pass == len(ANIMALS) * len(TRUTHS)),
            "truth_gate_pass": {t: bool(score["truth_gates"][t]["pass"]) for t in TRUTHS},
            "all_four_truth_gates_pass": bool(score["all_four_truth_gates_pass"]),
            "real_panel_joint_fit_authorized": bool(score["real_panel_joint_fit_authorized"]),
            "real_panel_joint_fit_executed": False,
            "real_panel_joint_fit_in_this_protocol": False,
        },
        "frozen_rule_note": (
            "Validation verifies protocol/template/cell/score consistency and exact "
            "recomputation of simulation hashes, shares, metrics, and gates from "
            "archived cells without refitting. Scientific gate pass/fail is reported "
            "in truth_gate_pass and is never adjusted post hoc."
        ),
    }
    validation = _jsonable(validation)
    _write_json(contract.ROOT / VALIDATION_PATH, validation)
    print(json.dumps({
        "written": VALIDATION_PATH,
        "sha256": _sha_file(contract.ROOT / VALIDATION_PATH),
        "all_pass": all_pass,
        "checks": checks,
        "n_cells_checked": validation["n_cells_checked"],
        "n_cells_structural_pass": validation["n_cells_structural_pass"],
        "scientific_status": validation["scientific_status"],
    }, indent=1, sort_keys=True))
    _require(all_pass, f"P1 joint drift validation failed: {checks}")
    return validation


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="MAGI-HG P1 joint drift identifiability")
    ap.add_argument("cmd", choices=["check", "sim-cell", "aggregate", "validate"])
    ap.add_argument("args", nargs="*")
    ns = ap.parse_args(argv)
    if ns.cmd == "check":
        run_check()
    elif ns.cmd == "sim-cell":
        _require(len(ns.args) == 2, "sim-cell requires <truth> <animal>")
        run_sim_cell(ns.args[0], ns.args[1])
    elif ns.cmd == "aggregate":
        run_aggregate()
    elif ns.cmd == "validate":
        run_validate()


if __name__ == "__main__":
    main()
