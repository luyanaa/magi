"""MAGI-HG ETGI v2 common constants and provenance helpers.

ETGI v2 is a new P0-only numerical repair layer.  It never modifies v1 files,
thresholds, results, or fail records.  All v2 writes use strict-finite atomic
JSON serialization.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments.magi_hg_round import etgi_v1_common as C

ROOT = C.ROOT
DT = float(C.DT)
LOGDT = float(C.LOGDT)
K_DIM = int(C.K_DIM)
N_OBS = int(C.N_OBS)
T_FIT = int(C.T_FIT)
TOTAL_BINS = int(C.TOTAL_BINS)
PROBES = tuple(C.PROBES)
ANIMALS = tuple(C.ANIMALS)

DESIGN_DOC = "docs/MAGI_HG_ETGI_V2_DESIGN.zh-CN.md"
PLAN_DOC = "docs/MAGI_HG_ETGI_V2_EXPERIMENT_PLAN.zh-CN.md"
EXPECTED_DESIGN_SHA = "06d08410131485bdf0a45de5089426bf412ad10abd1f61dcf72be3845ae33c0e"
EXPECTED_PLAN_SHA = "47018edd0b1301d51360288231a862df0bb9b15df6c2e40309109e2ee6243def"

PROTOCOL_PATH = ROOT / "results/magi_hg/etgi_v2_protocol.json"
GRAD_PATH = ROOT / "results/magi_hg/etgi_v2_p0_grad.json"
LINK_PATH = ROOT / "results/magi_hg/etgi_v2_p0_link.json"
G_PATH = ROOT / "results/magi_hg/etgi_v2_g_eval.json"
SCORE_PATH = ROOT / "results/magi_hg/etgi_v2_p0_score.json"
VALIDATION_PATH = ROOT / "results/magi_hg/etgi_v2_validation.json"

SCHEMA_PREFIX = "magi_hg.etgi_v2"
SCHEMA_PROTOCOL = "magi_hg.etgi_v2.protocol.v1"
SCHEMA_GRAD = "magi_hg.etgi_v2.p0_grad.v1"
SCHEMA_LINK = "magi_hg.etgi_v2.p0_link.v1"
SCHEMA_G = "magi_hg.etgi_v2.g_eval.v1"
SCHEMA_SCORE = "magi_hg.etgi_v2.p0_score.v1"
SCHEMA_VALIDATION = "magi_hg.etgi_v2.validation.v1"

STATUS_TEXT = "ETGI v2 P0 数学与数值修复；非正式 score；不 promotion；不运行 P1/P2"
SAME_MICE_CAVEAT = C.SAME_MICE_CAVEAT
G_DEV_CAVEAT = C.G_DEV_CAVEAT

# Frozen v2 P0 constants (must match docs/MAGI_HG_ETGI_V2_DESIGN.zh-CN.md).
EXP_LINEAR_SMOOTH_WIDTH = 0.05
MODE_TIGHT_GRAD_TOL = 1.0e-13
MODE_TIGHT_STEP_TOL = 1.0e-15
MODE_TIGHT_MAX_ITER = 150
MODE_ACCEPT_MAX_GRAD = 1.0e-10
FD_EPS_SCHEDULE = (1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5)
FD_OBJ_DIFF_FLOOR = 1.0e-8
FD_ATOL = 1.0e-2
FD_RTOL = 1.0e-3
FD_SENS_COORDS = (16, 52, 64, 72, 63)
FD_SENS_EPS = (1.0e-6, 1.0e-7, 1.0e-8, 1.0e-9)
TORCH_ATOL = 1.0e-2
TORCH_RTOL = 1.0e-5
TORCH_MODE_GRAD_MAX = 1.0e-8
TORCH_H_ABS_TOL = 1.0e-5
TORCH_LOGDET_REL_TOL = 1.0e-8
TORCH_SYNTH_SEED = 20261221
TORCH_SYNTH_T = 20
TORCH_SYNTH_M = 3
TORCH_SYNTH_D = 2
LINK_CONSISTENCY_ABS_TOL = 1.0e-8
LINK_CONSISTENCY_REL_TOL = 1.0e-8
LINK_ORIGINS = (0, 59)
LINK_HORIZONS = (0, 3)
LINK_C1_FIT_ORDER = int(C.C_FIT_GH_ORDER)
LINK_C1_EVAL_ORDER = int(C.C_EVAL_GH_ORDER)
COV_GH_ORDER = 32
COV_GH_REF_ORDER = 96
COV_MC_N = 200000
COV_MC_SEED = 20261221
COV_H = 8
COV_SYM_TOL = 1.0e-10
COV_PSD_TOL = 1.0e-10
COV_NOISE_MASK_TOL = 1.0e-12
COV_DIAG_VAR_RTOL = 1.0e-10
COV_GH_REL_FROB_TOL = 1.0e-4
COV_GH_MEAN_TOL = 1.0e-5
COV_MC_FULL_REL_FROB_TOL = 0.08
COV_MC_CUM_REL_FROB_TOL = 0.05
COV_MC_MEAN_NORM_TOL = 0.10

REQUIRED_TOP = (
    "real_panel_joint_fit_authorized",
    "real_panel_joint_fit_executed",
    "scored",
    "promotion",
    "all_finite",
    "protocol_sha256",
    "design_sha256",
    "frozen_checks",
)


def etgi_seed(*parts) -> int:
    payload = "ETGI_V2|" + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def sha_file(path) -> str:
    p = Path(path)
    if not p.is_file():
        raise RuntimeError(f"missing file: {p}")
    return C.sha_file(p)


def load_json(path):
    return C.load_json(path)


def all_finite_obj(obj) -> bool:
    return C.all_finite_obj(obj)


def json_native(x):
    return C.json_native(x)


def write_json(path, obj) -> None:
    if not all_finite_obj(obj):
        raise RuntimeError(f"refusing to write non-finite JSON: {path}")
    C.write_json(path, obj)


def protocol_body_sha256(proto: dict) -> str:
    body = {k: v for k, v in proto.items() if k != "protocol_sha256"}
    return C.protocol_body_sha256(body)


def protocol_context() -> dict:
    """Verify v2 protocol canonical body SHA, file SHA, and v2 design SHA."""
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError(f"ETGI v2 protocol not frozen: {PROTOCOL_PATH}")
    proto = load_json(PROTOCOL_PATH)
    body_sha = protocol_body_sha256(proto)
    file_sha = sha_file(PROTOCOL_PATH)
    design_sha = sha_file(ROOT / DESIGN_DOC)
    checks = {
        "protocol_present": True,
        "protocol_canonical_body_sha_ok": bool(proto.get("protocol_sha256") == body_sha),
        "design_sha_ok": bool(proto.get("design_sha256") == design_sha),
        "design_sha_expected_ok": bool(design_sha == EXPECTED_DESIGN_SHA),
        "file_sha256": file_sha,
        "protocol_body_sha256": body_sha,
        "design_sha256": design_sha,
        "all_ok": bool(
            proto.get("protocol_sha256") == body_sha
            and proto.get("design_sha256") == design_sha
            and design_sha == EXPECTED_DESIGN_SHA
        ),
    }
    return proto, {"protocol": proto, "checks": checks, "protocol_file_sha256": file_sha}


def artifact_header(schema: str) -> dict:
    proto, ctx = protocol_context()
    if not ctx["checks"]["all_ok"]:
        raise RuntimeError(f"v2 protocol verification failed: {ctx['checks']}")
    return {
        "schema": schema,
        "protocol_sha256": proto["protocol_sha256"],
        "protocol_file_sha256": ctx["protocol_file_sha256"],
        "design_sha256": proto["design_sha256"],
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "scored": False,
        "promotion": "none",
        "same_mice_caveat": SAME_MICE_CAVEAT,
        "g_dev_caveat": G_DEV_CAVEAT,
        "v1_preserved_failed": True,
    }


def finite_float(x, cap: float = 1.0e300):
    if x is None:
        return None
    v = float(x)
    if not math.isfinite(v):
        return None
    if abs(v) > cap:
        return math.copysign(cap, v)
    return v


def max_abs(a) -> float:
    arr = np.asarray(a, dtype=np.float64)
    return float(np.max(np.abs(arr))) if arr.size else 0.0
