"""MAGI-HG ETGI v2 External Mouse Confirmation (etgi_v2_ext1) common constants & helpers.

Pins 11-layer historical read-only SHA-256 chain (v1, P0, D1, D1R1-3, real1-4 at 673e341)
plus P1 External / M3 reference pins and artifacts/magi_hg/etgi_v2_ext1/manifest.json + 18 .npy
count arrays (6 unseen IBL Brain-Wide Map mice x {phase0, phase1, phase2}).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_real3_common as R3
from experiments.magi_hg_round import etgi_v2_real4_common as R4

ROOT = R4.ROOT

DESIGN_DOC = "docs/MAGI_HG_ETGI_V2_EXT1_DESIGN.zh-CN.md"
PLAN_DOC = "docs/MAGI_HG_ETGI_V2_EXT1_EXPERIMENT_PLAN.zh-CN.md"
RESULTS_DOC = "docs/MAGI_HG_ETGI_V2_EXT1_RESULTS.zh-CN.md"

EXT1_MANIFEST_REL = "artifacts/magi_hg/etgi_v2_ext1/manifest.json"
EXT1_MANIFEST_PATH = ROOT / EXT1_MANIFEST_REL
EXT1_MANIFEST_SHA256 = "ab3b0082904863693d85606e3c605dddacbf65b19f4c7b8ee7f063dfb811508d"

OUTPUT_PATHS = {
    "protocol_path": "results/magi_hg/etgi_v2_ext1_protocol.json",
    "result_path": "results/magi_hg/etgi_v2_ext1_results.json",
    "validation_path": "results/magi_hg/etgi_v2_ext1_validation.json",
    "score_path": "results/magi_hg/etgi_v2_ext1_score.json",
}

PROTOCOL_PATH = ROOT / OUTPUT_PATHS["protocol_path"]
RESULT_PATH = ROOT / OUTPUT_PATHS["result_path"]
VALIDATION_PATH = ROOT / OUTPUT_PATHS["validation_path"]
SCORE_PATH = ROOT / OUTPUT_PATHS["score_path"]
SMOKE_PATH = Path("/tmp/etgi_v2_ext1_smoke.json")

SCHEMA_PROTOCOL = "magi_hg.etgi_v2.ext1.protocol.v1"
SCHEMA_RESULT = "magi_hg.etgi_v2.ext1.results.v1"
SCHEMA_VALIDATION = "magi_hg.etgi_v2.ext1.validation.v1"
SCHEMA_SCORE = "magi_hg.etgi_v2.ext1.score.v1"

STATUS_TEXT = (
    "ETGI v2 External Mouse Confirmation (etgi_v2_ext1: 6 unseen IBL Brain-Wide Map mice, "
    "zero hyperparameter re-tuning, frozen Phase 4 Exp-NB Laplace-2 + Defensive Mixture SMC, "
    "E1-E4 confirmation endpoints + +240s stress test)；scored=false；promotion=none"
)
SCOPE_CAVEAT = (
    "6 只 IBL Brain-Wide Map 小鼠与既有 7 鼠开发队列及 M3 排除动物无交集，但来自同一公开 "
    "IBL Brain-Wide Map release；仅声称同一公开 release 内的跨独立动物零调参复现，不声称"
    "新实验室或新采集外部队列，也不声称源侧物理隔离分区。HNU1-R 按指令暂缓。"
)
BASELINE_COMMIT = "673e341"

REAL4_FROZEN_FILE_SHA = {
    "results/magi_hg/etgi_v2_real4_protocol.json": "e359193a3d3963fdc2e62ac86e690294d27311ea74d89848c9ceddcf36b860d4",
    "results/magi_hg/etgi_v2_real4_results.json": "7f0da0cfe8a7252cc819df3427efc6b9c0679c8b259a9e695c7c7b49f5c62c20",
    "results/magi_hg/etgi_v2_real4_validation.json": "f4012ef85b3f082feb8e0a66f2f90d3ed988521c09031c85c6d15888cf886f96",
    "results/magi_hg/etgi_v2_real4_score.json": "ec679283700dbf0a4192bb2bbbc2893c6d63eb630e1240b0de861e85c887ba4b",
}
P1_EXT_PINNED_SHA = {
    "results/magi_hg/p1_external_mouse_replication_protocol.json": "d00094db6258491e9ff31af6d2b7678409faa9a968780ba1a120fa22b48e8941",
    "results/magi_hg/m3_ibl_short_replication_v1_protocol.json": "2a4595a9853b891746a3ba087b032c3a15e6f63c5bd64469266b0f1e220f10a6",
    "results/magi_hg/m3_ibl_short_replication_v1_split.json": "0a1c7749da2dc8e58d711176b42d890b01352469f4f40fbcdd37da05ecab885f",
    "results/magi_hg/m3_ibl_short_replication_v1_results.json": "1a3cc57601e8a9cab0c9696979ea250e38282fcbea2e8327d35b81d28e4b0595",
}

EXT_ANIMALS = ("ZM_2240", "ZFM-02373", "UCLA034", "ZM_2241", "CSH_ZAD_029", "KS094")
DEV_PANEL_7 = R4.ANIMALS
DIMS = (1, 2, 4, 8)
M_DIMS = (8, 16)
DT_250MS = R4.DT_250MS
R_HI_THRESH = R4.R_HI_THRESH
FIT_T110_START_BIN = 280
FIT_T110_BINS = 440
EVAL_BINS = 720
GAP_PRIMARY_S = 60.0
GAP_STRESS_S = 240.0

OPT_MAXITER = R4.OPT_MAXITER
OPT_MAXCOR = R4.OPT_MAXCOR
OPT_FTOL = R4.OPT_FTOL
OPT_GTOL = R4.OPT_GTOL
N_WORKERS = 4
N_STARTS = 2

ORACLE_TORCH_REL_TOL = R4.ORACLE_TORCH_REL_TOL
ORACLE_SMC_REF_TOL = R4.ORACLE_SMC_REF_TOL
SMC_PARTICLES = R4.SMC_PARTICLES
SMC_SEEDS = R4.SMC_SEEDS
SMC_REF_PARTICLES = R4.SMC_REF_PARTICLES
SMC_STABILITY_TOL = R4.SMC_STABILITY_TOL
SMC_LOG_RATE_CAP = R4.SMC_LOG_RATE_CAP
N_ROLLOUTS = R4.N_ROLLOUTS
LAGS = R4.LAGS
TAILS_250MS = R4.TAILS_250MS

REG_NONE = dict(R3.REG_NONE)
REG_G5_BASE = dict(R4.REG_G5_BASE)

EXT_CONDITIONS: dict[str, dict[str, Any]] = {
    "Ext_A_Unreg": {"group": "Ext_A", "M": 8, "T_s": 110, "reg": dict(REG_NONE)},
    "Ext_A_Reg": {"group": "Ext_A", "M": 8, "T_s": 110, "reg": dict(REG_G5_BASE)},
    "Ext_B_M16_Reg": {"group": "Ext_B", "M": 16, "T_s": 110, "reg": dict(REG_G5_BASE)},
}

EXPECTED_TOTAL_FITS = len(EXT_ANIMALS) * len(EXT_CONDITIONS) * len(DIMS) * N_STARTS  # 144
EXPECTED_WINNERS = EXPECTED_TOTAL_FITS // N_STARTS  # 72
EXPECTED_GAP240_EVALS = len(EXT_ANIMALS) * len(DIMS)  # 24
EXPECTED_TOTAL_EVALS = EXPECTED_WINNERS + EXPECTED_GAP240_EVALS  # 96

GATE_ORDER = [
    "G1_preserve_11layer_and_ext_pins_ok",
    "G2_protocol_and_strict_finite_ok",
    "G3_ext1_oracle_reverify_ok",
    "G4_count_ll_sanity_and_certs_ok",
    "G5_complete_144_fits_and_96_evals",
    "G6_fitted_endpoint_torch_ad_ok",
    "G7_def_smc_stability_and_cap_ok",
]

EXT1_CONSTANTS: dict[str, Any] = {
    "EXT_ANIMALS": list(EXT_ANIMALS),
    "DIMS": list(DIMS),
    "M_DIMS": list(M_DIMS),
    "DT_250MS": DT_250MS,
    "FIT_T110_START_BIN": FIT_T110_START_BIN,
    "FIT_T110_BINS": FIT_T110_BINS,
    "EVAL_BINS": EVAL_BINS,
    "GAP_PRIMARY_S": GAP_PRIMARY_S,
    "GAP_STRESS_S": GAP_STRESS_S,
    "R_HI_THRESH": R_HI_THRESH,
    "OPT_MAXITER": OPT_MAXITER,
    "OPT_MAXCOR": OPT_MAXCOR,
    "OPT_FTOL": OPT_FTOL,
    "OPT_GTOL": OPT_GTOL,
    "N_STARTS": N_STARTS,
    "ORACLE_TORCH_REL_TOL": ORACLE_TORCH_REL_TOL,
    "ORACLE_SMC_REF_TOL": ORACLE_SMC_REF_TOL,
    "SMC_PARTICLES": SMC_PARTICLES,
    "SMC_SEEDS": list(SMC_SEEDS),
    "SMC_REF_PARTICLES": SMC_REF_PARTICLES,
    "SMC_STABILITY_TOL": SMC_STABILITY_TOL,
    "SMC_LOG_RATE_CAP": SMC_LOG_RATE_CAP,
    "N_ROLLOUTS": N_ROLLOUTS,
    "LAGS": list(LAGS),
    "TAILS_250MS": list(TAILS_250MS),
    "REG_NONE": dict(REG_NONE),
    "REG_G5_BASE": dict(REG_G5_BASE),
    "EXT_CONDITIONS": EXT_CONDITIONS,
    "EXPECTED_TOTAL_FITS": EXPECTED_TOTAL_FITS,
    "EXPECTED_WINNERS": EXPECTED_WINNERS,
    "EXPECTED_GAP240_EVALS": EXPECTED_GAP240_EVALS,
    "EXPECTED_TOTAL_EVALS": EXPECTED_TOTAL_EVALS,
}

sha_file = R4.sha_file
load_json = R4.load_json
all_finite_obj = R4.all_finite_obj
protocol_body_sha256 = R4.protocol_body_sha256
scan_json_nonfinite_tokens = R4.scan_json_nonfinite_tokens
write_json_strict_atomic = R4.write_json_strict_atomic
empirical_summary = R4.empirical_summary
static_h0_nb_eval = R4.static_h0_nb_eval


def ext1_seed(*parts: Any) -> int:
    payload = "ETGI_V2_EXT1|" + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def governance_flags() -> dict[str, Any]:
    return {
        "scored": False,
        "promotion": "none",
        "nonlogconcave_nb_deployment_authorized": False,
        "zero_hyperparameter_retuning": True,
        "hnu1_deferred": True,
        "external_6_mice_disjoint_dev7": True,
        "real4_preserved": True,
    }


def _verify_ext1_manifest() -> tuple[bool, dict[str, str], list[str]]:
    errs: list[str] = []
    pins: dict[str, str] = {}
    if not EXT1_MANIFEST_PATH.is_file():
        return False, pins, ["missing_ext1_manifest"]
    msha = sha_file(EXT1_MANIFEST_PATH)
    if msha != EXT1_MANIFEST_SHA256:
        errs.append("ext1_manifest_sha_mismatch")
    man = load_json(EXT1_MANIFEST_PATH)
    if man.get("animals_order") != list(EXT_ANIMALS):
        errs.append("ext1_animals_order_mismatch")
    if set(EXT_ANIMALS) & set(DEV_PANEL_7):
        errs.append("ext1_overlaps_dev7")
    for an in EXT_ANIMALS:
        info = man["animals"][an]
        if not (info.get("disjoint_7_panel") and info.get("phase0_p1_bitwise_match") and info.get("bpod_pass")):
            errs.append(f"ext1_flag_fail:{an}")
        for pk in ("phase0", "phase1", "phase2"):
            art = info["artifacts"][pk]
            fp = ROOT / art["path"]
            if not fp.is_file():
                errs.append(f"ext1_missing_npy:{an}:{pk}")
                continue
            fsha = sha_file(fp)
            pins[art["path"]] = fsha
            if fsha != art["sha256"]:
                errs.append(f"ext1_npy_sha_mismatch:{an}:{pk}")
    return len(errs) == 0, pins, errs


def check_prerequisites() -> dict[str, Any]:
    base = R4.check_prerequisites()
    rl4_ok, rl4_a, rl4_e = R3.R2.R1._verify_sha_map(REAL4_FROZEN_FILE_SHA, "real4")
    p1e_ok, p1e_a, p1e_e = R3.R2.R1._verify_sha_map(P1_EXT_PINNED_SHA, "p1_ext")
    ext_ok, ext_pins, ext_e = _verify_ext1_manifest()
    errors = list(base["errors"]) + rl4_e + p1e_e + ext_e
    checks = dict(base["checks"])
    checks["real4_preserve_ok"] = bool(rl4_ok)
    checks["p1_ext_pins_ok"] = bool(p1e_ok)
    checks["ext1_manifest_and_18_npy_ok"] = bool(ext_ok)
    checks["disjoint_7_panel_ok"] = bool(not (set(EXT_ANIMALS) & set(DEV_PANEL_7)))
    return {
        "ok": bool(base["ok"] and rl4_ok and p1e_ok and ext_ok and checks["disjoint_7_panel_ok"] and not errors),
        "checks": checks,
        "v1_pinned_sha256": base["v1_pinned_sha256"],
        "p0_frozen_file_sha256": base["p0_frozen_file_sha256"],
        "d1_frozen_file_sha256": base["d1_frozen_file_sha256"],
        "d1r1_frozen_file_sha256": base["d1r1_frozen_file_sha256"],
        "d1r2_frozen_file_sha256": base["d1r2_frozen_file_sha256"],
        "d1r3_frozen_file_sha256": base["d1r3_frozen_file_sha256"],
        "real1_frozen_file_sha256": base["real1_frozen_file_sha256"],
        "real2_frozen_file_sha256": base["real2_frozen_file_sha256"],
        "real3_frozen_file_sha256": base["real3_frozen_file_sha256"],
        "real4_frozen_file_sha256": rl4_a,
        "p1_ext_pinned_sha256": p1e_a,
        "ext1_18_sha256": ext_pins,
        "errors": errors,
    }


def load_ext_mouse_panel_M(animal: str, M_dim: int, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    if M_dim not in M_DIMS:
        raise ValueError(f"Unsupported M_dim={M_dim}")
    man = load_json(EXT1_MANIFEST_PATH) if manifest is None else manifest
    info = man["animals"][animal]
    if float(info["gap01_s"]) != GAP_PRIMARY_S or float(info["gap02_s"]) != GAP_STRESS_S:
        raise RuntimeError(f"Gap mismatch for {animal}: {info['gap01_s']}, {info['gap02_s']}")
    cols = list(info["cols_8"] if M_dim == 8 else info["cols_16"])
    cids = list(info["cluster_ids_8"] if M_dim == 8 else info["cluster_ids_16"])
    regs = list(info["regions_8"] if M_dim == 8 else info["regions_16"])
    if M_dim == 16 and cols[:8] != list(info["cols_8"]):
        raise RuntimeError(f"M=16 is not prefix-nested with M=8 for {animal}")

    arrs = {}
    phase_shas = {}
    for pk in ("phase0", "phase1", "phase2"):
        art = info["artifacts"][pk]
        fp = ROOT / art["path"]
        fsha = sha_file(fp)
        if fsha != art["sha256"]:
            raise RuntimeError(f"{pk} SHA mismatch for {animal}")
        arr = np.load(fp, allow_pickle=False)
        if int(arr.sum()) != int(art["sum"]) or tuple(arr.shape) != (720, 40):
            raise RuntimeError(f"{pk} shape/sum mismatch for {animal}")
        arrs[pk] = arr[:, cols].astype(np.float64)
        phase_shas[pk] = fsha

    y_fit = np.ascontiguousarray(arrs["phase0"][FIT_T110_START_BIN:720], dtype=np.float64)
    y_ev60 = np.ascontiguousarray(arrs["phase1"], dtype=np.float64)
    y_ev240 = np.ascontiguousarray(arrs["phase2"], dtype=np.float64)
    return {
        "animal": animal,
        "M": int(M_dim),
        "lab": str(info["lab"]),
        "cluster_ids": cids,
        "regions": regs,
        "phase_shas": phase_shas,
        "gap01_s": float(info["gap01_s"]),
        "gap02_s": float(info["gap02_s"]),
        "nested_exact": True,
        "Y_fit_T110": y_fit,
        "Y_eval_gap60": y_ev60,
        "Y_eval_gap240": y_ev240,
        "fit_stats": empirical_summary(y_fit.astype(np.int64), TAILS_250MS, LAGS),
        "eval_gap60_stats": empirical_summary(y_ev60.astype(np.int64), TAILS_250MS, LAGS),
        "eval_gap240_stats": empirical_summary(y_ev240.astype(np.int64), TAILS_250MS, LAGS),
    }


def check_protocol() -> dict[str, Any]:
    errors: list[str] = []
    if not PROTOCOL_PATH.is_file():
        return {"ok": False, "errors": ["missing_ext1_protocol"]}
    raw_bad = scan_json_nonfinite_tokens(PROTOCOL_PATH)
    if raw_bad:
        errors.append(f"protocol_raw_nonfinite:{len(raw_bad)}")
    proto = load_json(PROTOCOL_PATH)
    body_sha = protocol_body_sha256(proto)
    file_sha = sha_file(PROTOCOL_PATH)
    design_sha = sha_file(ROOT / DESIGN_DOC) if (ROOT / DESIGN_DOC).is_file() else None
    plan_sha = sha_file(ROOT / PLAN_DOC) if (ROOT / PLAN_DOC).is_file() else None
    code_ok = True
    for rel, exp_sha in sorted(proto.get("ext1_code_sha256", {}).items()):
        p = ROOT / rel
        if not p.is_file() or sha_file(p) != exp_sha:
            code_ok = False
            errors.append(f"code_sha_mismatch:{rel}")
    checks = {
        "schema_ok": proto.get("schema") == SCHEMA_PROTOCOL,
        "canonical_body_sha_ok": proto.get("protocol_sha256") == body_sha,
        "design_sha_ok": proto.get("design_sha256") == design_sha,
        "plan_sha_ok": proto.get("plan_sha256") == plan_sha,
        "code_sha_ok": code_ok,
        "constants_ok": proto.get("constants") == EXT1_CONSTANTS,
        "gate_order_ok": proto.get("gate_order") == GATE_ORDER,
        "outputs_ok": proto.get("outputs") == OUTPUT_PATHS,
        "real4_pin_map_ok": proto.get("real4_frozen_file_sha256") == REAL4_FROZEN_FILE_SHA,
        "p1_ext_pin_map_ok": proto.get("p1_ext_pinned_sha256") == P1_EXT_PINNED_SHA,
        "ext1_manifest_pin_ok": proto.get("ext1_manifest_sha256") == EXT1_MANIFEST_SHA256,
        "flags_ok": all(proto.get(k) == v for k, v in governance_flags().items()),
        "all_finite_ok": bool(proto.get("all_finite") is True and all_finite_obj(proto) and not raw_bad),
    }
    for k, ok in checks.items():
        if not ok:
            errors.append(f"protocol_check_failed:{k}")
    return {
        "ok": bool(all(checks.values()) and not errors),
        "checks": checks,
        "errors": errors,
        "protocol": proto,
        "protocol_sha256": body_sha,
        "protocol_file_sha256": file_sha,
        "design_sha256": design_sha,
        "plan_sha256": plan_sha,
    }


def artifact_header(schema: str, proto_ctx: dict[str, Any] | None = None) -> dict[str, Any]:
    pctx = check_protocol() if proto_ctx is None else proto_ctx
    if not pctx["ok"]:
        raise RuntimeError(f"ETGI v2 ext1 protocol verification failed: {pctx['errors']}")
    hdr = {
        "schema": schema,
        "schema_protocol": SCHEMA_PROTOCOL,
        "protocol_path": OUTPUT_PATHS["protocol_path"],
        "protocol_sha256": pctx["protocol_sha256"],
        "protocol_file_sha256": pctx["protocol_file_sha256"],
        "design_sha256": pctx["design_sha256"],
        "plan_sha256": pctx["plan_sha256"],
        "baseline_commit": BASELINE_COMMIT,
        "status_text": STATUS_TEXT,
        "scope_caveat": SCOPE_CAVEAT,
        "ext1_manifest_sha256": EXT1_MANIFEST_SHA256,
    }
    hdr.update(governance_flags())
    return hdr
