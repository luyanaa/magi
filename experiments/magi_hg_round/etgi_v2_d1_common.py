#!/usr/bin/env python3
"""ETGI v2 D1 shared constants, paths, and frozen prerequisite checks."""
from __future__ import annotations

import math
from pathlib import Path

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import etgi_v2_common as V
from experiments.magi_hg_round import etgi_v2_laplace as L2

ROOT = V.ROOT

DESIGN_DOC = "docs/MAGI_HG_ETGI_V2_D1_DESIGN.zh-CN.md"
PLAN_DOC = "docs/MAGI_HG_ETGI_V2_D1_EXPERIMENT_PLAN.zh-CN.md"
PROTOCOL_PATH = ROOT / "results/magi_hg/etgi_v2_d1_protocol.json"
RESULT_PATH = ROOT / "results/magi_hg/etgi_v2_d1_synthetic.json"
VALIDATION_PATH = ROOT / "results/magi_hg/etgi_v2_d1_validation.json"
SCORE_PATH = ROOT / "results/magi_hg/etgi_v2_d1_score.json"

SCHEMA_PROTOCOL = "magi_hg.etgi_v2.d1_protocol.v1"
SCHEMA_RESULT = "magi_hg.etgi_v2.d1_synthetic.v1"
SCHEMA_VALIDATION = "magi_hg.etgi_v2.d1_validation.v1"
SCHEMA_SCORE = "magi_hg.etgi_v2.d1_score.v1"

STATUS_TEXT = ("ETGI v2 D1 合成恢复（P0 后允许的下游阶段）；"
               "不运行 P1/P2；不做真实面板联合拟合；不 promotion")

SAME_MICE_CAVEAT = V.SAME_MICE_CAVEAT
G_DEV_CAVEAT = V.G_DEV_CAVEAT

# P0 freeze: every file must stay byte-identical before and after D1.
P0_DESIGN_DOC = "docs/MAGI_HG_ETGI_V2_DESIGN.zh-CN.md"
P0_PLAN_DOC = "docs/MAGI_HG_ETGI_V2_EXPERIMENT_PLAN.zh-CN.md"
P0_PROTOCOL_CANONICAL_SHA = (
    "16cd7290f261e2628393895d131721e0afb5838a649a075fa0f0f6650202734a"
)
P0_FROZEN_FILE_SHA = {
    "docs/MAGI_HG_ETGI_V2_DESIGN.zh-CN.md":
        "06d08410131485bdf0a45de5089426bf412ad10abd1f61dcf72be3845ae33c0e",
    "docs/MAGI_HG_ETGI_V2_EXPERIMENT_PLAN.zh-CN.md":
        "47018edd0b1301d51360288231a862df0bb9b15df6c2e40309109e2ee6243def",
    "scripts/magi_hg_etgi_v2_freeze_protocol.py":
        "1d68d84d19b08dce3a3ad1c0599e1ffaf4a608d6e97738d20aa9e148782256a4",
    "experiments/magi_hg_round/etgi_v2_common.py":
        "d9bf6b82f6aab656110d70b57a365a3e9a1e672f45f1658556d7cbd4f24eb631",
    "experiments/magi_hg_round/etgi_v2_laplace.py":
        "bc7a97bbe91bbeba8e19d791240137c0a4ff2d2d840ab0218a297fa0a616557a",
    "experiments/magi_hg_round/etgi_v2_p0_link.py":
        "ddf9ebc7fd402f60c7554b4b5e31c946e7079d421e3d2918fa61d681aead671c",
    "experiments/magi_hg_round/etgi_v2_p0_grad.py":
        "9b37866bf6436c25d49408bf4b50496dc410bd765ec1aeef48c61fff76912ef3",
    "experiments/magi_hg_round/etgi_v2_g_eval.py":
        "f4c6598442af0a436f0ba504c1dfe59f9caeffb52ebcd57d75e5a18122d6d0ee",
    "experiments/magi_hg_round/etgi_v2_score.py":
        "13ea2608b55474ed9ceee4a0126312091d34b500786192a72361cecf79aad953",
    "results/magi_hg/etgi_v2_protocol.json":
        "78fce6e966b4902ff72c96793532657ffb7a598df7e3ddfd3b0f78fe2b3dc131",
    "results/magi_hg/etgi_v2_p0_link.json":
        "a4c4c4ccba272c51890ac2cf4d85057cacf2f07af4dec69ca6320f2c54e0a0b2",
    "results/magi_hg/etgi_v2_p0_grad.json":
        "fee692ce849b7d1b7787edf287bae20dbae90bc09485001ebdc81c7acc5f0247",
    "results/magi_hg/etgi_v2_g_eval.json":
        "a9838b0453c821e6dd6ebc7015fb6f98cf74ecdd8d09872c2fb7eff3e14ce451",
    "results/magi_hg/etgi_v2_p0_score.json":
        "ad9fdfd317f78ccffac162d22dc088c05664e4be4f8c42f15cec02f363f613c1",
    "results/magi_hg/etgi_v2_validation.json":
        "e4ada136dd927a52870ae82646822fb5f548cdba21c29e62b932aa16bd839c6b",
}

V1_PINNED_SHA = {
    "docs/MAGI_HG_ETGI_V1_DESIGN.zh-CN.md":
        "bc3bdfbc560a215a16a579574f1c6505c9b80b126b38eba6bf5130824eae5196",
    "docs/MAGI_HG_ETGI_V1_EXPERIMENT_PLAN.zh-CN.md":
        "b01d24e71a9dced42501e98065a98a0a6ab9d8c3dde5f356a62f732045515838",
    "docs/MAGI_HG_ETGI_V1_RESULTS.zh-CN.md":
        "9c9908e56e59e104fa5d634b032d72e09593e46bebbcfc04f54270f00ef01e12",
    "scripts/magi_hg_etgi_v1_freeze_protocol.py":
        "b4ee8c9e74e487f30c0e307abcd8e35de37c1ec205bc5942f2a7cd64a54de37f",
    "results/magi_hg/etgi_v1_protocol.json":
        "b50917fe7d188bd0154f9d7e3c35e6da16e23200e3405eee4502a2c74a429d48",
    "results/magi_hg/etgi_v1_score.json":
        "4dd0363cb0a7dda9cc9d5eac4449ca622feac44bbcdf4f91bfbc79d2198da1c0",
    "results/magi_hg/etgi_v1_validation.json":
        "24e08fc9b52928564d6ed60b09ff8049a0ca3a8466645e61f55770a167b0ce8b",
    "results/magi_hg/etgi_v1_d_synthetic.json":
        "4dbe8d589d3dfff5c1b4b75fec0423e992606f28c96a9dd3645ec8708e1db815",
    "experiments/magi_hg_round/etgi_v1_common.py":
        "d7e395ec9388df1d3aceb15c46f99685fd8e2022e3303216c9b9f108807dca3d",
    "experiments/magi_hg_round/etgi_v1_laplace.py":
        "24640a3d7b61cc7f41b788f48045d83e0d752dd4117f92faa2a123efd6d8c8bb",
    "experiments/magi_hg_round/etgi_v1_d_synthetic.py":
        "05ee60684cf0ce4380a1040bf47bbdb5f372d373bc7884ac02338c55f6f31212",
}

TRUTH_LINK_FAMILY = {
    "exp_poisson": ("exp", "poisson"),
    "exp_nb": ("exp", "nb"),
    "softplus_poisson": ("softplus", "poisson"),
    "softplus_nb": ("softplus", "nb"),
    "gain_softplus_nb": ("gain_softplus", "nb"),
    "exp_linear_nb": ("exp_linear", "nb"),
}
TRUTH_TRIPLES = tuple(C.D_TRUTHS)
TRUTH_NAMES = tuple(t[0] for t in TRUTH_TRIPLES)
for _tn, _link, _family in TRUTH_TRIPLES:
    if TRUTH_LINK_FAMILY.get(_tn) != (_link, _family):
        raise RuntimeError(
            f"v1 D truth mapping mismatch for {_tn}: "
            f"expected={TRUTH_LINK_FAMILY.get(_tn)} got={(_link, _family)}")

D1_DIMS = (1, 2, 4)
D1_SEEDS = (100, 101, 102, 103, 104)
D1_T = int(C.D_T)
D1_M = int(C.D_M)
D1_TEST_T = int(C.D_TEST_T)
D1_GH_MATCH_ORDER = int(C.D_GH_MATCH_ORDER)
D1_INIT_PERTURB_FRAC = 0.05
D1_IDENT_PERTURB_FRAC = 0.05
D1_IDENT_DIRS = 3

SEED_INIT_PREFIX = "d1.init"
SEED_SYNTH_PREFIX = "d1.synth"
SEED_TEST_PREFIX = "d1.test"
SEED_PERTURB_PREFIX = "d1.perturb"
SEED_FD_PREFIX = "d1.fd"
SEED_IDENT_PREFIX = "d1.ident"
SEED_PREFIXES = {
    "init": SEED_INIT_PREFIX,
    "synth": SEED_SYNTH_PREFIX,
    "test": SEED_TEST_PREFIX,
    "perturb": SEED_PERTURB_PREFIX,
    "fd": SEED_FD_PREFIX,
    "ident": SEED_IDENT_PREFIX,
}
EFFECTIVE_SEED_PREFIXES = {
    k: "ETGI_V2|" + v for k, v in SEED_PREFIXES.items()
}

# Numeric thresholds are exactly the frozen v1 D constants; never relax.
LBFGS_MAXITER = int(C.D_LBFGS_MAXITER)
LBFGS_FTOL = float(C.D_LBFGS_FTOL)
LBFGS_GTOL = float(C.D_LBFGS_GTOL)
MODE_TOL = float(C.D_MODE_TOL)
MODE_GRAD_TOL = float(C.D_MODE_GRAD_TOL)
KKT_TOL = float(C.D_KKT_TOL)
FD_EPS = tuple(float(x) for x in C.D_FD_EPS)
FD_DIRS = int(C.D_FD_DIRS)
FD_TOL = float(C.D_FD_TOL)
REC_MEAN_REL_TOL = float(C.D_REC_MEAN_REL_TOL)
REC_VAR_REL_TOL = float(C.D_REC_VAR_REL_TOL)
REC_COV_FROB_TOL = float(C.D_REC_COV_FROB_TOL)
REC_NLL_GAP_TOL = float(C.D_REC_NLL_GAP_TOL)
REC_MIN_SEED_FRAC = float(C.D_REC_MIN_SEED_FRAC)
FIT_LBFGS_MEMORY = int(C.FIT_LBFGS_MEMORY)
FIT_STEP_CAP_RAW = float(C.FIT_STEP_CAP_RAW)
EXP_LINEAR_SMOOTH_WIDTH = float(L2.V2_LINK_SMOOTH_WIDTH)

GATE_ORDER = [
    "p0_prerequisite_ok",
    "protocol_ok",
    "complete_all_records",
    "all_fit_numeric_ok",
    "fd_all_ok",
    "mode_all_ok",
    "kkt_all_ok",
    "finite_all_ok",
    "all_groups_complete",
    "recovery_fraction_all_ok",
    "all_ok",
]

OUTPUT_PATHS = {
    "protocol_path": "results/magi_hg/etgi_v2_d1_protocol.json",
    "result_path": "results/magi_hg/etgi_v2_d1_synthetic.json",
    "validation_path": "results/magi_hg/etgi_v2_d1_validation.json",
    "score_path": "results/magi_hg/etgi_v2_d1_score.json",
}


def d1_seed_init(truth_name, d, seed):
    return V.etgi_seed(SEED_INIT_PREFIX, truth_name, int(d), int(seed))


def d1_seed_synth(truth_name, d, seed):
    return V.etgi_seed(SEED_SYNTH_PREFIX, truth_name, int(d), int(seed))


def d1_seed_test(truth_name, d, seed):
    return V.etgi_seed(SEED_TEST_PREFIX, truth_name, int(d), int(seed))


def d1_seed_perturb(truth_name, d, seed):
    return V.etgi_seed(SEED_PERTURB_PREFIX, truth_name, int(d), int(seed))


def d1_seed_fd(truth_name, d, seed, dir_idx):
    return V.etgi_seed(SEED_FD_PREFIX, truth_name, int(d), int(seed), int(dir_idx))


def d1_seed_ident(truth_name, d, seed, dir_idx):
    return V.etgi_seed(SEED_IDENT_PREFIX, truth_name, int(d), int(seed),
                       int(dir_idx))


def build_constants() -> dict:
    return {
        "truths": [
            {"name": name, "link": TRUTH_LINK_FAMILY[name][0],
             "family": TRUTH_LINK_FAMILY[name][1]}
            for name in TRUTH_NAMES
        ],
        "dims": [int(x) for x in D1_DIMS],
        "seeds": [int(x) for x in D1_SEEDS],
        "T": int(D1_T),
        "M": int(D1_M),
        "TEST_T": int(D1_TEST_T),
        "GH_MATCH_ORDER": int(D1_GH_MATCH_ORDER),
        "INIT_PERTURB_FRAC": float(D1_INIT_PERTURB_FRAC),
        "IDENT_PERTURB_FRAC": float(D1_IDENT_PERTURB_FRAC),
        "IDENT_DIRS": int(D1_IDENT_DIRS),
        "EXP_LINEAR_SMOOTH_WIDTH": float(EXP_LINEAR_SMOOTH_WIDTH),
        "MODE_TIGHT_GRAD_TOL": float(V.MODE_TIGHT_GRAD_TOL),
        "MODE_TIGHT_STEP_TOL": float(V.MODE_TIGHT_STEP_TOL),
        "MODE_TIGHT_MAX_ITER": int(V.MODE_TIGHT_MAX_ITER),
        "MODE_ACCEPT_MAX_GRAD": float(V.MODE_ACCEPT_MAX_GRAD),
        "LBFGS_MAXITER": int(LBFGS_MAXITER),
        "LBFGS_FTOL": float(LBFGS_FTOL),
        "LBFGS_GTOL": float(LBFGS_GTOL),
        "MODE_TOL": float(MODE_TOL),
        "MODE_GRAD_TOL": float(MODE_GRAD_TOL),
        "KKT_TOL": float(KKT_TOL),
        "FD_EPS": [float(x) for x in FD_EPS],
        "FD_DIRS": int(FD_DIRS),
        "FD_TOL": float(FD_TOL),
        "REC_MEAN_REL_TOL": float(REC_MEAN_REL_TOL),
        "REC_VAR_REL_TOL": float(REC_VAR_REL_TOL),
        "REC_COV_FROB_TOL": float(REC_COV_FROB_TOL),
        "REC_NLL_GAP_TOL": float(REC_NLL_GAP_TOL),
        "REC_MIN_SEED_FRAC": float(REC_MIN_SEED_FRAC),
        "FIT_LBFGS_MEMORY": int(FIT_LBFGS_MEMORY),
        "FIT_STEP_CAP_RAW": float(FIT_STEP_CAP_RAW),
        "PARAM_Q_HIDDEN_VAR": float(C.PARAM_Q_HIDDEN_VAR),
        "seed_prefixes": dict(SEED_PREFIXES),
        "effective_seed_prefixes": dict(EFFECTIVE_SEED_PREFIXES),
        "outputs": dict(OUTPUT_PATHS),
    }


D1_CONSTANTS = build_constants()


def finite_float(x, cap: float = 1.0e300):
    return V.finite_float(x, cap=cap)


def write_json(path, obj) -> None:
    V.write_json(path, obj)


def sha_file(path) -> str:
    return V.sha_file(path)


def _verify_file_map(mapping: dict, errors: list, prefix: str) -> dict:
    actual = {}
    for rel, expected in mapping.items():
        path = ROOT / rel
        if not path.is_file():
            got = None
            errors.append(f"{prefix}:missing:{rel}")
        else:
            got = sha_file(path)
        actual[rel] = got
        if got != expected:
            errors.append(f"{prefix}:sha_mismatch:{rel}:expected={expected}:actual={got}")
    return actual


def check_p0_prerequisite() -> dict:
    """Verify P0 artifacts/status and pinned v1 files without mutating anything."""
    errors: list[str] = []
    p0_sha = _verify_file_map(P0_FROZEN_FILE_SHA, errors, "p0")
    v1_sha = _verify_file_map(V1_PINNED_SHA, errors, "v1")

    score = None
    validation = None
    p0_proto = None
    score_path = ROOT / "results/magi_hg/etgi_v2_p0_score.json"
    validation_path = ROOT / "results/magi_hg/etgi_v2_validation.json"
    protocol_path = ROOT / "results/magi_hg/etgi_v2_protocol.json"
    try:
        if score_path.is_file():
            score = V.load_json(score_path)
    except Exception as exc:
        errors.append(f"p0_score_load:{type(exc).__name__}:{exc}")
    try:
        if validation_path.is_file():
            validation = V.load_json(validation_path)
    except Exception as exc:
        errors.append(f"p0_validation_load:{type(exc).__name__}:{exc}")
    try:
        if protocol_path.is_file():
            p0_proto = V.load_json(protocol_path)
    except Exception as exc:
        errors.append(f"p0_protocol_load:{type(exc).__name__}:{exc}")

    expected_gates = {
        "V1-PRESERVE": True, "P0-LINK": True, "P0-GRAD-SYNTH": True,
        "P0-GRAD-ZFM": True, "P0-COV": True, "P0-SCORE": True,
    }
    score_checks = {
        "present": isinstance(score, dict),
        "schema": isinstance(score, dict)
                  and score.get("schema") == "magi_hg.etgi_v2.p0_score.v1",
        "gate_pass": isinstance(score, dict) and score.get("gate_pass") is True,
        "all_p0_gates_pass": isinstance(score, dict)
                             and score.get("all_p0_gates_pass") is True,
        "all_gates_true": isinstance(score, dict)
                          and score.get("all_gates_true") is True,
        "failed_gates_empty": isinstance(score, dict)
                              and score.get("failed_gates") == [],
        "errors_empty": isinstance(score, dict) and score.get("errors") == [],
        "all_finite": isinstance(score, dict) and score.get("all_finite") is True,
        "gates_match": isinstance(score, dict) and score.get("gates") == expected_gates,
        "flags_no_promotion": bool(
            isinstance(score, dict)
            and score.get("scored") is False
            and score.get("promotion") == "none"
            and score.get("real_panel_joint_fit_authorized") is False
            and score.get("real_panel_joint_fit_executed") is False
            and score.get("p1_authorized") is False
            and score.get("p2_authorized") is False
            and score.get("p1_p2_executed") is False
        ),
    }
    validation_checks = {
        "present": isinstance(validation, dict),
        "schema": isinstance(validation, dict)
                  and validation.get("schema") == "magi_hg.etgi_v2.validation.v1",
        "all_checks_pass": isinstance(validation, dict)
                           and validation.get("all_checks_pass") is True,
        "errors_empty": isinstance(validation, dict)
                        and validation.get("errors") == [],
        "all_finite": isinstance(validation, dict)
                      and validation.get("all_finite") is True,
        "inputs_unchanged_before_write": isinstance(validation, dict)
                                         and validation.get("inputs_unchanged_before_write") is True,
        "score_gate_pass": isinstance(validation, dict)
                           and validation.get("score_gate_pass") is True,
        "score_all_gates_true": isinstance(validation, dict)
                                and validation.get("score_all_gates_true") is True,
        "v1_preserved_failed": isinstance(validation, dict)
                               and validation.get("v1_preserved_failed") is True,
        "protocol_sha_match": isinstance(validation, dict)
                              and validation.get("protocol_sha256") == P0_PROTOCOL_CANONICAL_SHA,
        "protocol_file_sha_match": isinstance(validation, dict)
                                   and validation.get("protocol_file_sha256")
                                   == P0_FROZEN_FILE_SHA["results/magi_hg/etgi_v2_protocol.json"],
        "design_sha_match": isinstance(validation, dict)
                            and validation.get("design_sha256")
                            == P0_FROZEN_FILE_SHA[P0_DESIGN_DOC],
    }
    protocol_body_sha = None
    if isinstance(p0_proto, dict):
        try:
            protocol_body_sha = V.protocol_body_sha256(p0_proto)
        except Exception as exc:
            errors.append(f"p0_protocol_body_sha:{type(exc).__name__}:{exc}")
    protocol_checks = {
        "present": isinstance(p0_proto, dict),
        "canonical_body_sha_ok": protocol_body_sha == P0_PROTOCOL_CANONICAL_SHA,
        "schema_ok": isinstance(p0_proto, dict)
                     and p0_proto.get("schema") == "magi_hg.etgi_v2.protocol.v1",
    }
    for label, block in (("p0_score", score_checks),
                         ("p0_validation", validation_checks),
                         ("p0_protocol", protocol_checks)):
        for k, ok in block.items():
            if not ok:
                errors.append(f"{label}:{k}")
    checks = {
        "p0_file_sha_ok": bool(p0_sha == P0_FROZEN_FILE_SHA),
        "v1_pinned_sha_ok": bool(v1_sha == V1_PINNED_SHA),
        "p0_score": score_checks,
        "p0_validation": validation_checks,
        "p0_protocol": protocol_checks,
    }
    ok = bool(not errors and all(checks["p0_score"].values())
              and all(checks["p0_validation"].values())
              and all(checks["p0_protocol"].values()))
    score_doc = score if isinstance(score, dict) else {}
    val_doc = validation if isinstance(validation, dict) else {}
    return {
        "ok": ok,
        "errors": errors,
        "checks": checks,
        "p0_file_sha256": p0_sha,
        "v1_pinned_sha256": v1_sha,
        "p0_protocol_sha256": P0_PROTOCOL_CANONICAL_SHA,
        "p0_protocol_file_sha256": P0_FROZEN_FILE_SHA["results/magi_hg/etgi_v2_protocol.json"],
        "p0_score_sha256": P0_FROZEN_FILE_SHA["results/magi_hg/etgi_v2_p0_score.json"],
        "p0_validation_sha256": P0_FROZEN_FILE_SHA["results/magi_hg/etgi_v2_validation.json"],
        "p0_design_sha256": P0_FROZEN_FILE_SHA[P0_DESIGN_DOC],
        "p0_plan_sha256": P0_FROZEN_FILE_SHA[P0_PLAN_DOC],
        "p0_score_summary": {
            "schema": score_doc.get("schema"),
            "gate_pass": score_doc.get("gate_pass"),
            "all_p0_gates_pass": score_doc.get("all_p0_gates_pass"),
            "all_gates_true": score_doc.get("all_gates_true"),
            "failed_gates": score_doc.get("failed_gates"),
            "errors": score_doc.get("errors"),
            "all_finite": score_doc.get("all_finite"),
            "scored": score_doc.get("scored"),
            "promotion": score_doc.get("promotion"),
        },
        "p0_validation_summary": {
            "schema": val_doc.get("schema"),
            "all_checks_pass": val_doc.get("all_checks_pass"),
            "errors": val_doc.get("errors"),
            "all_finite": val_doc.get("all_finite"),
            "protocol_sha256": val_doc.get("protocol_sha256"),
        },
    }


def check_protocol() -> dict:
    """Verify frozen D1 protocol against design/plan and current constants."""
    if not PROTOCOL_PATH.is_file():
        return {"ok": False, "error": f"missing:{PROTOCOL_PATH}", "proto": None,
                "checks": {}, "errors": [f"missing_protocol:{PROTOCOL_PATH}"]}
    try:
        proto = V.load_json(PROTOCOL_PATH)
    except Exception as exc:
        err = f"protocol_load:{type(exc).__name__}:{exc}"
        return {"ok": False, "error": err, "proto": None, "checks": {},
                "errors": [err]}
    file_sha = sha_file(PROTOCOL_PATH)
    design_sha = sha_file(ROOT / DESIGN_DOC) if (ROOT / DESIGN_DOC).is_file() else None
    plan_sha = sha_file(ROOT / PLAN_DOC) if (ROOT / PLAN_DOC).is_file() else None
    body_sha = None
    try:
        body_sha = V.protocol_body_sha256(proto)
    except Exception as exc:
        body_sha = f"ERROR:{type(exc).__name__}:{exc}"
    checks = {
        "schema_ok": proto.get("schema") == SCHEMA_PROTOCOL,
        "canonical_body_sha_ok": bool(
            proto.get("protocol_sha256") == body_sha),
        "design_doc_path_ok": proto.get("design_doc") == DESIGN_DOC,
        "plan_doc_path_ok": proto.get("plan_doc") == PLAN_DOC,
        "design_sha_ok": bool(design_sha is not None
                              and proto.get("design_sha256") == design_sha),
        "plan_sha_ok": bool(plan_sha is not None
                            and proto.get("plan_sha256") == plan_sha),
        "status_text_ok": proto.get("status_text") == STATUS_TEXT,
        "constants_ok": proto.get("constants") == D1_CONSTANTS,
        "outputs_ok": proto.get("outputs") == OUTPUT_PATHS,
        "gate_order_ok": proto.get("gate_order") == GATE_ORDER,
        "p0_frozen_map_ok": proto.get("p0_frozen_file_sha256") == P0_FROZEN_FILE_SHA,
        "v1_pinned_map_ok": proto.get("v1_pinned_sha256") == V1_PINNED_SHA,
        "flags_ok": bool(
            proto.get("real_panel_joint_fit_authorized") is False
            and proto.get("real_panel_joint_fit_executed") is False
            and proto.get("scored") is False
            and proto.get("promotion") == "none"
            and proto.get("p1_authorized") is False
            and proto.get("p2_authorized") is False
            and proto.get("p1_p2_executed") is False
            and proto.get("v1_preserved_failed") is True
        ),
        "prerequisite_ok": bool(
            isinstance(proto.get("prerequisite"), dict)
            and proto["prerequisite"].get("p0_gate_pass") is True
            and proto["prerequisite"].get("p0_validation_all_checks_pass") is True
        ),
    }
    errors = [k for k, v in checks.items() if not v]
    return {
        "ok": bool(all(checks.values()) and not errors),
        "error": None if not errors else "protocol_checks:" + ",".join(errors),
        "errors": errors,
        "proto": proto,
        "checks": checks,
        "protocol_file_sha256": file_sha,
        "protocol_sha256": proto.get("protocol_sha256"),
        "design_sha256": design_sha,
        "plan_sha256": plan_sha,
        "body_sha256": body_sha,
        "protocol_path": str(PROTOCOL_PATH.relative_to(ROOT)),
    }


def d1_header(schema: str, proto_ctx: dict, p0_ctx: dict) -> dict:
    proto = proto_ctx.get("proto") or {}
    return {
        "schema": schema,
        "protocol_sha256": proto_ctx.get("protocol_sha256"),
        "protocol_file_sha256": proto_ctx.get("protocol_file_sha256"),
        "design_sha256": proto_ctx.get("design_sha256"),
        "plan_sha256": proto_ctx.get("plan_sha256"),
        "protocol_path": proto_ctx.get("protocol_path"),
        "p0_protocol_sha256": p0_ctx.get("p0_protocol_sha256"),
        "p0_protocol_file_sha256": p0_ctx.get("p0_protocol_file_sha256"),
        "p0_design_sha256": p0_ctx.get("p0_design_sha256"),
        "p0_plan_sha256": p0_ctx.get("p0_plan_sha256"),
        "p0_score_sha256": p0_ctx.get("p0_score_sha256"),
        "p0_validation_sha256": p0_ctx.get("p0_validation_sha256"),
        "p0_prerequisite_ok": bool(p0_ctx.get("ok") is True),
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "scored": False,
        "promotion": "none",
        "p1_authorized": False,
        "p2_authorized": False,
        "p1_p2_executed": False,
        "same_mice_caveat": SAME_MICE_CAVEAT,
        "g_dev_caveat": G_DEV_CAVEAT,
        "v1_preserved_failed": True,
        "baseline_commit": C.ETGI_BASELINE_COMMIT,
        "status_text": STATUS_TEXT,
        "schema_protocol": {
            "path": proto.get("protocol_path"),
            "sha256": proto.get("protocol_sha256"),
        },
    }
