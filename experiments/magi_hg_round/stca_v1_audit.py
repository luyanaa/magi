"""MAGI-HG STCA v1 formal audit and independent validation.

This module composes the new STCA v1 P0/P1 sections into the frozen
`stca_v1_score.json` and validates that artifact against the frozen design,
protocol, frozen Bridge/NRC/old-P0 readonly sources, and old status records.

No frozen Bridge v1, NRC v1, or old P0 artifact is modified. Real 6-mouse
joint drift fitting remains on HOLD.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

from experiments.magi_hg_round import stca_v1_common as R
from experiments.magi_hg_round import stca_v1_p0 as P0
from experiments.magi_hg_round import stca_v1_p0m as M
from experiments.magi_hg_round import stca_v1_p0a as A
from experiments.magi_hg_round import stca_v1_p1o as P1O
from experiments.magi_hg_round import stca_v1_nb as NB

AUDIT_MODULE = "experiments.magi_hg_round.stca_v1_audit"
SCORE_SCHEMA = "magi_hg.stca_v1.score.v1"
VALIDATION_SCHEMA = "magi_hg.stca_v1.validation.v1"

STCA_PROTOCOL_PATH = "results/magi_hg/stca_v1_protocol.json"
STCA_DESIGN_PATH = "docs/MAGI_HG_STOCHASTIC_TAIL_COVARIANCE_AUDIT_DESIGN.zh-CN.md"
STCA_PROTOCOL_SHA = "ff9906290b8d143463fefc868919d0eb2689cf0456beb5e56bac83cbbabbac3c"
STCA_DESIGN_SHA = "43bbf4ac9baedc25d3716a353ef3374959ab892e189df258191581dda8cde822"

SAME_MICE_CAVEAT = (
    "All six animals are the same historical mice across endpoints/dimensions; "
    "this is not independent cohort replication."
)

QUICK_SCORE_PATH = "/tmp/stca_v1_score_quick.json"
FORMAL_SCORE_PATH = "results/magi_hg/stca_v1_score.json"
FORMAL_VALIDATION_PATH = "results/magi_hg/stca_v1_validation.json"

EXPECTED_GATES = [
    "STCA-TAIL",
    "STCA-COV",
    "STCA-PROB",
    "STCA-QUAD",
    "STCA-MC",
    "STCA-ABLATION",
    "STCA-OPT",
    "STCA-NB",
]
SECTION_TO_GATE = {
    "P0-T": "STCA-TAIL",
    "P0-C": "STCA-COV",
    "P0-P": "STCA-PROB",
    "P0-Q": "STCA-QUAD",
    "P0-M": "STCA-MC",
    "P0-A": "STCA-ABLATION",
    "P1-O": "STCA-OPT",
    "P1-NB": "STCA-NB",
}

COMPLIANCE_EXPECTED = {
    "fisher_exact_separate": True,
    "frozen_unchanged": True,
    "new_files_only": True,
    "no_old_metric_imports": True,
    "no_silent_jitter_or_clip_reinterpretation": True,
}

OLD_EXPECTED = {
    "p0b": {
        "stem": "p0b_distribution_ablation",
        "score_sha256": "8b591a9a7d3cf45289f076633af8e4d7001328fbaa34d1ff53ee69377ff58098",
        "validation_sha256": "19d81bf514574d1e340d17695d445abf02a19849101ed91f5fceee1fc404903c",
        "branch_verdicts": {
            "latent_uncertainty_marginal": "latent_uncertainty_marginal_supported",
            "shared_dependence_joint": "shared_dependence_joint_not_supported",
        },
    },
    "p0d": {
        "stem": "p0d_v2_quadrature_tail_audit",
        "score_sha256": "986dab7c4a7470aa2f13d784c898fe8024aa39ab38bd94ab902909a3aaf44b67",
        "validation_sha256": "aad9a0378c55ff7b3175de3c1c6d4e54762b554da2469f14603e5b0d684f84e0",
        "gates": {
            "D2-ARCHIVE": False, "D2-DATA": True, "D2-GH": False,
            "D2-MOMENT": True, "D2-PROTO": True, "D2-QUAD": False,
            "D2-REPRO": True, "D2-TAIL": False, "D2-UNIT": True,
        },
    },
    "p0o": {
        "stem": "p0o_gradient_mode_audit",
        "score_sha256": "10854c10fde12bff3a57219a9b353ddd6b99f60a3e78b0e8df066afb59b874f0",
        "validation_sha256": "ff82798609b0e22617fdde242b4d2c877c09375d8620b928392b9eb6e065d198",
        "gates": {
            "O-BLOCK": True, "O-BOUNDARY": True, "O-DATA": True,
            "O-FINITE": True, "O-FIXEDZ": True, "O-MODE": True,
            "O-PROFILE": False, "O-PROTO": True,
        },
    },
    "p0l": {
        "stem": "p0l_variance_decomposition",
        "score_sha256": "d216fe9206d8534c032cc328ca181605e54bca7a3c2e0767c6623c54c2187c9f",
        "validation_sha256": "98abb6c0169e05583775ccb71461fe65fb91235c077431f580b762a35b662968",
        "gates": {
            "L-DATA": True, "L-DIAG": True, "L-GH": False,
            "L-IDENTITY": True, "L-PROTO": True,
        },
    },
    "p0k": {
        "stem": "p0k_nb_joint_r",
        "score_sha256": "83f73aa2c9180d5e04b47e99cae5dd894b529837a96e288a70578939f9cfbf1b",
        "validation_sha256": "67ad4f74d8c812bdcd6239518f8c34d4fe331abcb4fca0e858cfe16b5122c0e5",
        "gates": {
            "K-DATA": True, "K-FINITE": True, "K-JOINT-GAIN": False,
            "K-PROTO": True, "K-SOLVER": True,
        },
    },
    "p0e": {
        "stem": "p0e_emission_ablation",
        "score_sha256": "a3a216b44a66ee8e55870a3dc2f132449f4a7f36aaa825ef457bcc9f0b9e0100",
        "validation_sha256": "1bd94a7d9cf7578b23cfba3a05b865870f1df283f4e30dc20bb3b52a7d9176db",
        "gates": {
            "G-CAUSAL": True, "G-DATA": True, "G-FIN": True,
            "G-FIT-FINITE": True, "G-MONO": True, "G-PROTO": True,
            "G-REPRO": True, "G-SIM-GRAD": True, "G-SIM-MONO": True,
        },
    },
}


# ---------------------------------------------------------------------------
# JSON safety / finite scanning
# ---------------------------------------------------------------------------
def _reject_json_constant(token: str):
    raise ValueError(f"non-finite JSON token rejected: {token}")


def _strict_load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f, parse_constant=_reject_json_constant)


def _json_safe(obj, path: str = "$", nonfinite: list | None = None):
    """Convert numpy/array values to JSON-safe Python without hiding nonfinites.

    Finite numeric values are preserved. Non-finite numeric values are recorded
    in `nonfinite` and mapped to explicit None sentinel, but the caller must
    treat any recorded non-finite input as a failed all_finite audit.
    """
    if nonfinite is None:
        nonfinite = []
    if isinstance(obj, dict):
        return {str(k): _json_safe(v, f"{path}.{k}", nonfinite)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v, f"{path}[{i}]", nonfinite)
                for i, v in enumerate(obj)]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v, f"{path}[{i}]", nonfinite)
                for i, v in enumerate(obj.tolist())]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            nonfinite.append({"path": path, "value": repr(v)})
            return None
        return v
    if isinstance(obj, str) or obj is None:
        return obj
    if hasattr(obj, "item"):
        return _json_safe(obj.item(), path, nonfinite)
    return str(obj)


def _scan_nonfinite(obj, path: str = "$", out: list | None = None) -> list:
    if out is None:
        out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            _scan_nonfinite(v, f"{path}.{k}", out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _scan_nonfinite(v, f"{path}[{i}]", out)
    elif isinstance(obj, np.ndarray):
        arr = np.asarray(obj)
        if np.issubdtype(arr.dtype, np.floating):
            bad = ~np.isfinite(arr)
            if np.any(bad):
                out.append({"path": path, "count": int(np.sum(bad)),
                            "dtype": str(arr.dtype)})
        elif np.issubdtype(arr.dtype, np.complexfloating):
            bad = ~np.isfinite(arr.real) | ~np.isfinite(arr.imag)
            if np.any(bad):
                out.append({"path": path, "count": int(np.sum(bad)),
                            "dtype": str(arr.dtype)})
    elif isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            out.append({"path": path, "value": repr(v)})
    elif isinstance(obj, (complex, np.complexfloating)):
        c = complex(obj)
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            out.append({"path": path, "value": repr(c)})
    return out


def _count_explicit_none(obj) -> int:
    if isinstance(obj, dict):
        return sum(_count_explicit_none(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_explicit_none(v) for v in obj)
    return 1 if obj is None else 0


def _all_bool_true(x) -> bool:
    if isinstance(x, bool):
        return x is True
    if isinstance(x, dict):
        return all(_all_bool_true(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(_all_bool_true(v) for v in x)
    return False


def _all_checks_true(checks) -> bool:
    if not isinstance(checks, dict) or not checks:
        return False
    return _all_bool_true(checks)


def _relaxed_bool_leaves_true(obj) -> bool:
    """All boolean leaves must be True; non-boolean metadata is ignored."""
    if isinstance(obj, bool):
        return obj is True
    if isinstance(obj, dict):
        return all(_relaxed_bool_leaves_true(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_relaxed_bool_leaves_true(v) for v in obj)
    return True


def _is_finite_num(x) -> bool:
    return (
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and math.isfinite(float(x))
    )


def _file_record(protocol: dict, path: str, expected_sha: str) -> dict:
    actual = R.sha_file(path)
    readonly_map = {e["path"]: e["sha256"] for e in protocol["readonly_sources"]}
    listed = readonly_map.get(path)
    return {
        "path": path,
        "expected_sha256": expected_sha,
        "actual_sha256": actual,
        "matches_expected": bool(actual == expected_sha),
        "protocol_readonly_listed": path in readonly_map,
        "protocol_readonly_sha256": listed,
        "protocol_readonly_matches": bool(listed == expected_sha),
    }


# ---------------------------------------------------------------------------
# Old status snapshot (independent, read-only)
# ---------------------------------------------------------------------------
def _old_status_snapshot(protocol: dict):
    snap = {}
    checks = {}
    for key, spec in OLD_EXPECTED.items():
        stem = spec["stem"]
        sp = f"results/magi_hg/{stem}_score.json"
        vp = f"results/magi_hg/{stem}_validation.json"
        sr = _file_record(protocol, sp, spec["score_sha256"])
        vr = _file_record(protocol, vp, spec["validation_sha256"])
        s = _strict_load_json(sp)
        v = _strict_load_json(vp)
        rec = {
            "score_path": sp,
            "validation_path": vp,
            "score_file": sr,
            "validation_file": vr,
            "score": {
                "scored": s.get("scored"),
                "promotion": s.get("promotion"),
                "verdict": s.get("verdict"),
                "verdict_present": "verdict" in s,
                "gates_present": "gates" in s,
                "gates": s.get("gates"),
                "all_gates": s.get("all_gates"),
                "all_gates_pass": s.get("all_gates_pass"),
                "all_cells_pass": s.get("all_cells_pass"),
                "all_finite": s.get("all_finite"),
                "real_panel_joint_fit_authorized": s.get("real_panel_joint_fit_authorized"),
                "real_panel_joint_fit_executed": s.get("real_panel_joint_fit_executed"),
                "old_p0i_fail_preserved": s.get("old_p0i_fail_preserved"),
                "old_p0h_verdict_preserved": s.get("old_p0h_verdict_preserved"),
                "old_p0h_thresholds_preserved": s.get("old_p0h_thresholds_preserved"),
            },
            "validation": {
                "scored": v.get("scored"),
                "promotion": v.get("promotion"),
                "all_pass": v.get("all_pass"),
                "pass": v.get("pass"),
                "all_checks_pass": v.get("all_checks_pass"),
                "all_finite": v.get("all_finite"),
                "verdict": v.get("verdict"),
                "score_verdict": v.get("score_verdict"),
                "score_gates": v.get("score_gates"),
                "recomputed_score_verdict": v.get("recomputed_score_verdict"),
                "recomputed_score_gates": v.get("recomputed_score_gates"),
                "recomputed_gates": v.get("recomputed_gates"),
                "real_panel_joint_fit_authorized": v.get("real_panel_joint_fit_authorized"),
                "real_panel_joint_fit_executed": v.get("real_panel_joint_fit_executed"),
            },
        }
        if key == "p0b":
            cohort = s.get("cohort_means") or {}
            contrasts = cohort.get("contrasts") or {}
            branch = {k: (val or {}).get("verdict") for k, val in contrasts.items()}
            rec["score"]["nested_branch_verdicts"] = branch
            rec["score"]["nested_branch_verdicts_flat"] = {
                f"cohort_means.contrasts.{k}.verdict": val
                for k, val in branch.items()
            }
            gate_summary = v.get("gate_summary") or {}
            rec["validation"]["branch_verdicts"] = gate_summary.get("branch_verdicts")
        snap[key] = rec

        checks[f"{key}_score_sha_expected"] = bool(sr["matches_expected"])
        checks[f"{key}_validation_sha_expected"] = bool(vr["matches_expected"])
        checks[f"{key}_score_readonly_listed_matching"] = bool(
            sr["protocol_readonly_listed"] and sr["protocol_readonly_matches"])
        checks[f"{key}_validation_readonly_listed_matching"] = bool(
            vr["protocol_readonly_listed"] and vr["protocol_readonly_matches"])
        checks[f"{key}_scored_false_promotion_none"] = bool(
            rec["score"]["scored"] is False and rec["score"]["promotion"] == "none")

    # P0-B
    b_s, b_v = snap["p0b"]["score"], snap["p0b"]["validation"]
    exp_branch = OLD_EXPECTED["p0b"]["branch_verdicts"]
    checks["p0b_top_level_verdict_gates_absent"] = bool(
        b_s["verdict_present"] is False and b_s["gates_present"] is False)
    checks["p0b_nested_branch_verdicts_exact"] = bool(
        b_s["nested_branch_verdicts"] == exp_branch)
    checks["p0b_validation_branch_verdicts_exact"] = bool(
        b_v["branch_verdicts"] == exp_branch)
    checks["p0b_validation_all_pass_true"] = bool(b_v["all_pass"] is True)

    # P0-D v2
    d_s, d_v = snap["p0d"]["score"], snap["p0d"]["validation"]
    exp_d = OLD_EXPECTED["p0d"]["gates"]
    checks["p0d_verdict_fail_preserved"] = bool(
        d_s["verdict"] == "FAIL" and d_s["all_gates"] is False)
    checks["p0d_gates_exact"] = bool(d_s["gates"] == exp_d)
    checks["p0d_all_finite_true"] = bool(d_s["all_finite"] is True)
    checks["p0d_validation_exact"] = bool(
        d_v["all_checks_pass"] is True and d_v["pass"] is True
        and d_v["all_finite"] is True and d_v["score_verdict"] == "FAIL"
        and d_v["score_gates"] == exp_d)

    # P0-O
    o_s, o_v = snap["p0o"]["score"], snap["p0o"]["validation"]
    exp_o = OLD_EXPECTED["p0o"]["gates"]
    checks["p0o_verdict_fail_preserved"] = bool(
        o_s["verdict"] == "FAIL" and o_s["all_gates_pass"] is False)
    checks["p0o_gates_exact"] = bool(o_s["gates"] == exp_o)
    checks["p0o_old_p0i_fail_preserved_true"] = bool(
        o_s["old_p0i_fail_preserved"] is True)
    checks["p0o_all_finite_true"] = bool(o_s["all_finite"] is True)
    checks["p0o_validation_exact"] = bool(
        o_v["all_checks_pass"] is True and o_v["all_finite"] is True)

    # P0-L
    l_s, l_v = snap["p0l"]["score"], snap["p0l"]["validation"]
    exp_l = OLD_EXPECTED["p0l"]["gates"]
    checks["p0l_verdict_fail_preserved"] = bool(
        l_s["verdict"] == "FAIL" and l_s["all_cells_pass"] is False)
    checks["p0l_gates_exact"] = bool(l_s["gates"] == exp_l)
    checks["p0l_old_p0h_preserved"] = bool(
        l_s["old_p0h_verdict_preserved"] == "FAIL"
        and l_s["old_p0h_thresholds_preserved"] is True)
    checks["p0l_all_finite_true"] = bool(l_s["all_finite"] is True)
    checks["p0l_validation_exact"] = bool(
        l_v["all_checks_pass"] is True and l_v["all_finite"] is True
        and l_v["recomputed_score_verdict"] == "FAIL"
        and l_v["recomputed_score_gates"] == exp_l)

    # P0-K
    k_s, k_v = snap["p0k"]["score"], snap["p0k"]["validation"]
    exp_k = OLD_EXPECTED["p0k"]["gates"]
    checks["p0k_verdict_fail_preserved"] = bool(k_s["verdict"] == "FAIL")
    checks["p0k_gates_exact"] = bool(k_s["gates"] == exp_k)
    checks["p0k_joint_gain_false_preserved"] = bool(
        k_s["gates"].get("K-JOINT-GAIN") is False)
    checks["p0k_all_finite_true"] = bool(k_s["all_finite"] is True)
    checks["p0k_validation_exact"] = bool(
        k_v["all_checks_pass"] is True and k_v["all_finite"] is True
        and k_v["score_verdict"] == "FAIL"
        and k_v["recomputed_gates"] == exp_k)

    # P0-E
    e_s, e_v = snap["p0e"]["score"], snap["p0e"]["validation"]
    exp_e = OLD_EXPECTED["p0e"]["gates"]
    checks["p0e_verdict_pass_preserved"] = bool(e_s["verdict"] == "PASS")
    checks["p0e_all_gates_true_preserved"] = bool(e_s["all_gates"] is True)
    checks["p0e_gates_exact"] = bool(e_s["gates"] == exp_e)
    checks["p0e_all_finite_true"] = bool(e_s["all_finite"] is True)
    checks["p0e_validation_exact"] = bool(
        e_v["pass"] is True and e_v["verdict"] == "PASS"
        and e_v["all_finite"] is True)

    hash_check_names = [
        k for k in checks
        if k.endswith("_sha_expected") or k.endswith("_readonly_listed_matching")
    ]
    snapshot = {
        "old_score_validation_snapshot": snap,
        "expected_old_hashes": {
            key: {
                "score_sha256": spec["score_sha256"],
                "validation_sha256": spec["validation_sha256"],
            } for key, spec in OLD_EXPECTED.items()
        },
        "protocol_readonly_source_count": len(protocol["readonly_sources"]),
    }
    return snapshot, checks, hash_check_names


def _old_fail_preservation(snapshot: dict, status_checks: dict) -> dict:
    snap = snapshot["old_score_validation_snapshot"]

    def failed_gates(key: str):
        gates = snap[key]["score"]["gates"] or {}
        return sorted([name for name, val in gates.items() if val is False])

    d_ok = (
        snap["p0d"]["score"]["verdict"] == "FAIL"
        and snap["p0d"]["score"]["all_gates"] is False
        and snap["p0d"]["validation"]["score_verdict"] == "FAIL"
        and snap["p0d"]["validation"]["all_checks_pass"] is True
    )
    o_ok = (
        snap["p0o"]["score"]["verdict"] == "FAIL"
        and snap["p0o"]["score"]["all_gates_pass"] is False
        and snap["p0o"]["validation"]["all_checks_pass"] is True
    )
    l_ok = (
        snap["p0l"]["score"]["verdict"] == "FAIL"
        and snap["p0l"]["score"]["all_cells_pass"] is False
        and snap["p0l"]["validation"]["recomputed_score_verdict"] == "FAIL"
    )
    k_ok = (
        snap["p0k"]["score"]["verdict"] == "FAIL"
        and snap["p0k"]["validation"]["score_verdict"] == "FAIL"
        and snap["p0k"]["score"]["gates"].get("K-JOINT-GAIN") is False
    )
    e_ok = (
        snap["p0e"]["score"]["verdict"] == "PASS"
        and snap["p0e"]["score"]["all_gates"] is True
        and all(bool(v) for v in snap["p0e"]["score"]["gates"].values())
    )
    exp_b = OLD_EXPECTED["p0b"]["branch_verdicts"]
    b_ok = (
        snap["p0b"]["score"]["nested_branch_verdicts"] == exp_b
        and snap["p0b"]["validation"]["branch_verdicts"] == exp_b
        and snap["p0b"]["score"]["verdict_present"] is False
        and snap["p0b"]["score"]["gates_present"] is False
    )
    hash_names = [
        k for k in status_checks
        if k.endswith("_sha_expected") or k.endswith("_readonly_listed_matching")
    ]
    checks = {
        "p0d_v2_fail_preserved": bool(d_ok),
        "p0o_fail_preserved": bool(o_ok),
        "p0l_fail_preserved": bool(l_ok),
        "p0k_fail_preserved": bool(k_ok),
        "p0k_joint_gain_false_preserved": bool(
            snap["p0k"]["score"]["gates"].get("K-JOINT-GAIN") is False),
        "p0e_pass_preserved": bool(e_ok),
        "p0b_branch_strings_preserved": bool(b_ok),
        "old_hashes_unchanged": bool(
            all(status_checks[k] is True for k in hash_names)),
        "old_status_checks_all_pass": bool(all(status_checks.values())),
    }
    return {
        "checks": checks,
        "failed_gates_observed": {
            "p0d_v2": failed_gates("p0d"),
            "p0o": failed_gates("p0o"),
            "p0l": failed_gates("p0l"),
            "p0k": failed_gates("p0k"),
        },
        "all_ok": bool(all(checks.values())),
        "note": (
            "Old P0 FAIL/PASS statuses and frozen hashes are snapshotted read-only; "
            "no old artifact is modified or reinterpreted."
        ),
    }


# ---------------------------------------------------------------------------
# Shared joint cache
# ---------------------------------------------------------------------------
def _build_joint_cache(protocol: dict, quick: bool = False):
    t0 = time.time()
    cfg = protocol["common"]
    animals_all = list(cfg["animals"])
    arms = list(cfg["arms"])
    h_values = [4, 8]
    animals = animals_all[:1] if quick else animals_all
    cache = {}
    entries = []
    all_finite_flag = True
    complete_flag = True
    for animal in animals:
        old, old_path = P0._load_old_cell(animal)
        rec = R.B.reconstruct_filter(animal, old["params"])
        data = R.B.build_animal_arm_data(animal, old, gh_order_select=1024)
        cache[animal] = {}
        for arm in arms:
            cache[animal][arm] = {}
            for H in h_values:
                sim = R.run_joint_sim_stca(animal, arm, H, rec, data, protocol)
                cache[animal][arm][H] = sim
                expected_seed = R.stca_seed(R.JOINT_SEED_PREFIX, animal, arm, H)
                entry = {
                    "animal": animal,
                    "arm": arm,
                    "H": int(H),
                    "old_cell_path": old_path,
                    "seed": int(sim.get("seed")) if sim.get("seed") is not None else None,
                    "expected_seed": int(expected_seed),
                    "seed_matches_rule": bool(sim.get("seed") == expected_seed),
                    "seed_rule": sim.get("seed_rule"),
                    "all_finite": sim.get("all_finite") is True,
                    "all_origins_ok": sim.get("all_origins_ok") is True,
                    "n_origins_success": sim.get("n_origins_success"),
                    "cholesky_ok": sim.get("cholesky_ok") is True,
                }
                entries.append(entry)
                all_finite_flag = bool(
                    all_finite_flag and entry["all_finite"]
                    and entry["all_origins_ok"] and entry["cholesky_ok"]
                    and entry["seed_matches_rule"])
                complete_flag = bool(complete_flag and entry["n_origins_success"] == len(cfg["origins"]))
    expected_count = len(animals_all) * len(arms) * len(h_values)
    meta = {
        "purpose": "shared STCA joint cache reused read-only by P0-T/P0-C/P0-P",
        "animals": animals,
        "formal_animals": animals_all,
        "arms": arms,
        "H_values": h_values,
        "n_entries": len(entries),
        "expected_formal_entry_count": expected_count,
        "complete_for_formal": bool(
            len(entries) == expected_count and set(entries[i]["animal"] for i in range(len(entries))) == set(animals_all)),
        "all_finite": bool(all_finite_flag),
        "all_origins_success": bool(complete_flag),
        "default_seeds_only": True,
        "joint_seed_prefix": R.JOINT_SEED_PREFIX,
        "seed_rule": R.SEED_RULE,
        "seed_rule_expected": (
            "seed = stca_seed(prefix, *parts) = "
            "int.from_bytes(sha256(prefix_with_trailing_pipe + '|'.join(parts)).digest()[:8], 'big') % (2**31 - 1)"
        ),
        "entries": entries,
        "note": (
            "Cache contains default STCA seeds only. B4-seed diagnostic in P0-C is "
            "computed separately and never used as a formal STCA seed."
        ),
    }
    return cache, meta, float(time.time() - t0)


# ---------------------------------------------------------------------------
# Gate checks / normalization
# ---------------------------------------------------------------------------
def _gate_extra_checks(section_name: str, section: dict, protocol: dict):
    cfg = protocol["common"]
    animals = list(cfg["animals"])
    arms = list(cfg["arms"])
    h_values = [4, 8]
    extra = {}
    if section_name == "P0-T":
        anim = section.get("animals") or {}
        extra = {
            "coverage_animals_complete": bool(set(anim) == set(animals) and len(anim) == len(animals)),
            "coverage_arms_complete": bool(
                set(anim) == set(animals) and all(
                    set((anim.get(a) or {}).get("arms", {})) == set(arms)
                    for a in animals)),
            "grid_complete_true": bool(section.get("grid_complete") is True),
        }
    elif section_name in ("P0-C", "P0-P"):
        anim = section.get("animals") or {}
        extra = {
            "coverage_animals_complete": bool(set(anim) == set(animals) and len(anim) == len(animals)),
            "coverage_arms_complete": bool(
                set(anim) == set(animals) and all(
                    set((anim.get(a) or {}).get("arms", {})) == set(arms)
                    for a in animals)),
            "coverage_H_complete": bool(
                set(anim) == set(animals) and all(
                    set(((anim.get(a) or {}).get("arms", {}).get(arm) or {}).get("H", {})) == {str(H) for H in h_values}
                    for a in animals for arm in arms)),
        }
        if section_name == "P0-C":
            sr = section.get("seed_reconciliation") or {}
            extra["seed_reconciliation_definitions_identical"] = bool(
                (sr.get("diagnostic_with_b4_seed") or {}).get(
                    "definitions_identical_under_same_seed") is True
                and sr.get("all_finite") is True)
        else:
            extra["s3_mean_preservation_within_tolerance"] = bool(
                set(anim) == set(animals) and all(
                    (anim.get(a) or {}).get("s3_mean_preservation", {}).get("within_tolerance") is True
                    and (anim.get(a) or {}).get("s3_mean_preservation", {}).get("all_finite") is True
                    for a in animals))
    elif section_name == "P0-Q":
        q = protocol["quadrature"]
        b2_pts, _ = R.b2_hard_points(protocol, cfg["b2_score"])
        n_b2_expected = len(b2_pts)
        n_grid = len(q["stress_lm"]) * len(q["stress_v"]) * len(q["stress_k"])
        n_stress_expected = 2 * n_grid
        summ = section.get("summary") or {}
        b2_res = section.get("b2_points") or []
        stress_res = section.get("stress_results") or []
        meta = section.get("stress_grid_meta") or {}
        extra = {
            "coverage_b2_points_complete": bool(
                len(b2_res) == n_b2_expected and n_b2_expected > 0
                and summ.get("n_b2") == n_b2_expected
                and summ.get("n_b2_expected") == n_b2_expected),
            "coverage_stress_grid_complete": bool(
                len(stress_res) == n_stress_expected
                and summ.get("n_stress_evals") == n_stress_expected
                and meta.get("n_grid_points") == n_grid
                and meta.get("n_evaluations") == n_stress_expected
                and meta.get("lm") == [float(x) for x in q["stress_lm"]]
                and meta.get("v") == [float(x) for x in q["stress_v"]]
                and meta.get("k") == [int(x) for x in q["stress_k"]]),
            "all_b2_records_finite_pass": bool(
                len(b2_res) > 0 and all(
                    r.get("all_finite") is True and r.get("gate_pass") is True
                    for r in b2_res)),
            "all_stress_records_finite_pass": bool(
                len(stress_res) > 0 and all(
                    r.get("all_finite") is True and r.get("gate_pass") is True
                    for r in stress_res)),
        }
    elif section_name == "P0-M":
        mc = protocol["mc"]
        j_animals = list(mc["jensen_animals"])
        j_S = [int(x) for x in mc["jensen_S"]]
        anim = section.get("animals") or {}
        jens = section.get("jensen") or {}
        cells_expected = int(mc["jensen_cells_per_animal_arm"])
        s_ok = bool(set(jens) == set(j_animals))
        arms_ok = bool(
            s_ok and all(set((jens.get(a) or {})) == set(arms) for a in j_animals))
        vals_ok = bool(
            arms_ok and all(
                [int(x) for x in ((jens.get(a) or {}).get(arm) or {}).get("S_values", [])] == j_S
                for a in j_animals for arm in arms))
        cells_ok = bool(
            arms_ok and all(
                ((jens.get(a) or {}).get(arm) or {}).get("n_cells") == cells_expected
                and len(((jens.get(a) or {}).get(arm) or {}).get("cells", [])) == cells_expected
                for a in j_animals for arm in arms))
        extra = {
            "coverage_mc_animals_complete": bool(set(anim) == set(animals) and len(anim) == len(animals)),
            "coverage_jensen_animals_complete": bool(set(jens) == set(j_animals) and len(jens) == len(j_animals)),
            "coverage_jensen_arms_complete": arms_ok,
            "coverage_jensen_S_complete": vals_ok,
            "coverage_jensen_cells_complete": cells_ok,
        }
    elif section_name == "P0-A":
        ab = protocol["ablation"]
        models = list(ab["models"])
        anim = section.get("animals") or {}
        anim_ok = bool(set(anim) == set(animals) and len(anim) == len(animals))
        models_ok = bool(
            anim_ok and all(set((anim.get(a) or {}).get("models", {})) == set(models)
                            for a in animals))
        model_finite = bool(
            models_ok and all(
                ((anim.get(a) or {}).get("models", {}).get(m) or {}).get("all_finite") is True
                and all(k in ((anim.get(a) or {}).get("models", {}).get(m) or {})
                        for k in ("joint", "marginal_nll", "marginal_tail", "matching",
                                  "residual_moments", "free_generation", "all_finite"))
                for a in animals for m in models))
        match_ok = bool(
            anim_ok and all(
                _relaxed_bool_leaves_true((anim.get(a) or {}).get("shared_matching", {}))
                and ((anim.get(a) or {}).get("shared_matching", {}).get("T3_a3", {}).get("converged_all") is True)
                and ((anim.get(a) or {}).get("shared_matching", {}).get("T4_a4", {}).get("converged_all") is True)
                and ((anim.get(a) or {}).get("shared_matching", {}).get("T4_r4", {}).get("all_finite") is True)
                for a in animals))
        extra = {
            "coverage_animals_complete": anim_ok,
            "coverage_models_complete": models_ok,
            "models_all_finite_complete": model_finite,
            "shared_matching_converged_all": match_ok,
        }
    elif section_name == "P1-O":
        opt = protocol["optimizer"]
        exp_arms = list(opt["arms"])
        exp_configs = list(opt["configs"])
        results = section.get("results") or {}
        results_ok = bool(
            set(results) == set(exp_arms) and all(
                set((results.get(a) or {})) == set(exp_configs)
                for a in exp_arms))
        conv = section.get("convergence_audit") or {}
        exp_keys = {f"{a}/{c}" for a in exp_arms for c in exp_configs}
        cmap = conv.get("configs") or {}
        conv_entries_ok = bool(set(cmap) == exp_keys and len(cmap) == len(exp_keys))
        conv_matches_results = bool(results_ok and conv_entries_ok)
        all_succ = []
        all_hit = []
        if conv_matches_results:
            frozen_maxiter = conv.get("frozen_maxiter")
            for a in exp_arms:
                for c in exp_configs:
                    r = (results.get(a) or {}).get(c) or {}
                    op = r.get("optimization") or {}
                    e = cmap.get(f"{a}/{c}") or {}
                    if not (e.get("present") is True and e.get("complete") is True
                            and e.get("all_finite") is True
                            and all(_is_finite_num(e.get(k)) for k in ("F_x0", "F_final",
                                                                       "delta_F_best_minus_x0",
                                                                       "mode_converged_fraction"))):
                        conv_matches_results = False
                    if not (isinstance(op.get("options"), dict) and e.get("maxiter") == op["options"].get("maxiter")):
                        conv_matches_results = False
                    for k in ("nit", "nfev", "njev", "status", "message", "success"):
                        if e.get(k) != op.get(k):
                            conv_matches_results = False
                    for k in ("F_x0", "F_final", "delta_F_best_minus_x0"):
                        if not (_is_finite_num(e.get(k)) and _is_finite_num(op.get(k))
                                and math.isclose(float(e.get(k)), float(op.get(k)),
                                                 rel_tol=1e-12, abs_tol=1e-9)):
                            conv_matches_results = False
                    expected_hit = bool(
                        op.get("status") == 1 and op.get("nit") == frozen_maxiter
                        and op["options"].get("maxiter") == frozen_maxiter)
                    if e.get("hit_frozen_maxiter_with_status1") is not expected_hit:
                        conv_matches_results = False
                    all_succ.append(op.get("success") is True)
                    all_hit.append(expected_hit)
        succ_count = int(sum(1 for x in all_succ if x))
        cnt = len(exp_arms) * len(exp_configs)
        all_succ_expected = bool(cnt > 0 and succ_count == cnt)
        all_hit_expected = bool(cnt > 0 and all(all_hit))
        conv_agg_ok = bool(
            conv.get("config_count") == cnt
            and conv.get("expected_config_count") == cnt
            and conv.get("diagnostics_complete_finite") is True
            and conv.get("optimizer_success_count") == succ_count
            and conv.get("all_optimizer_success_true") is all_succ_expected
            and conv.get("all_hit_status1_maxiter") is all_hit_expected
            and conv.get("frozen_maxiter") == int(opt["lbfgsb"]["maxiter"])
            and not (conv.get("optimizer_convergence_claimed") is True and not all_succ_expected)
            and not (conv.get("optimizer_convergence_claimed") is True and all_hit_expected))
        pc = section.get("penalty_gradient_check") or {}
        pc_ok = bool(
            pc.get("pass") is True
            and pc.get("penalty_gradient_consistent") is True
            and _relaxed_bool_leaves_true(pc)
            and _is_finite_num(pc.get("max_abs_err"))
            and _is_finite_num(pc.get("rel_l2_err"))
            and _is_finite_num(pc.get("abs_tol"))
            and _is_finite_num(pc.get("rel_tol"))
            and float(pc["max_abs_err"]) <= float(pc["abs_tol"])
            and float(pc["rel_l2_err"]) <= float(pc["rel_tol"]))
        pol = section.get("penalty_gradient_policy") or {}
        pol_ok = bool(
            pol.get("penalty_gradient_consistent") is True
            and pol.get("target_formula") == "1e12+sum((x-x0)^2)"
            and pol.get("gradient_formula") == "2*(x-x0)")
        sc = section.get("source_checks") or {}
        src_ok = bool(sc.get("all_ok") is True and _relaxed_bool_leaves_true(sc))
        b3_ref = section.get("b3_reference") or {}
        ref_cfgs = set(opt.get("reference_b3_configs", ["F-F", "F-E", "E-F", "E-E"]))
        b3_ref_ok = bool(
            set((b3_ref.get("arms") or {})) >= set(exp_arms)
            and all(
                set(((b3_ref.get("arms") or {}).get(a) or {}).get("configs", {})) == ref_cfgs
                and all(((b3_ref.get("arms") or {}).get(a) or {}).get("configs", {}).get(c, {}).get("all_finite") is True
                        for c in ref_cfgs)
                for a in exp_arms)
            and b3_ref.get("all_finite") is True)
        b3_comp_ok = bool(
            results_ok and all(
                (((results.get(a) or {}).get(c) or {}).get("b3_comparison") or {}).get("complete") is True
                and (((results.get(a) or {}).get(c) or {}).get("b3_comparison") or {}).get("all_finite") is True
                and (((results.get(a) or {}).get(c) or {}).get("b3_comparison") or {}).get("b3_config_present") is True
                and (((results.get(a) or {}).get(c) or {}).get("b3_comparison") or {}).get("reference_all_finite") is True
                for a in exp_arms for c in exp_configs))
        extra = {
            "coverage_arms_configs_complete": results_ok,
            "quick_false": bool(section.get("quick") is False),
            "convergence_audit_diagnostics_complete_finite": bool(
                conv.get("diagnostics_complete_finite") is True),
            "convergence_audit_consistent_honest": bool(conv_matches_results and conv_agg_ok),
            "penalty_gradient_check_ok": pc_ok,
            "penalty_gradient_policy_ok": pol_ok,
            "source_checks_all_ok": src_ok,
            "b3_reference_complete": b3_ref_ok,
            "b3_comparisons_complete_finite": b3_comp_ok,
        }
    elif section_name == "P1-NB":
        extra = _nb_derived_checks(section, protocol)[0]
    return extra


def _nb_derived_checks(section: dict, protocol: dict):
    nb = protocol["nb"]
    panels_expected = list(nb["panels"])
    panels = section.get("panels") or {}
    required_completion = (
        "panels_complete", "all_panels_finite",
        "truth_and_data_recorded", "em_and_eval_complete",
    )
    completion = section.get("completion") or {}
    required_recovery = {
        "r_error_rel_reduction", "F_non_decreasing_K0", "F_non_decreasing_K1",
        "cov0_K1_not_worse", "e_step_converged_K0", "e_step_converged_K1",
        "eval_nll_K1_not_worse", "lag_cov_K1_not_worse",
        "joint_r_error_rel_reduction_pass",
    }
    g = nb["recovery_gates"]
    r_min = float(g["joint_r_error_rel_reduction_min"])
    checks = {
        "panels_complete": bool(set(panels) == set(panels_expected) and len(panels) == len(panels_expected)),
        "completion_flags_true": bool(
            all(completion.get(k) is True for k in required_completion)),
        "config_hessian_labels_exact": bool(
            (section.get("config") or {}).get("e_step_hessian") == "fisher_scoring"
            and (section.get("config") or {}).get("e_step_exact_observed_hessian") is False),
        "synthetic_data_sha_truth_match": True,
        "arms_complete": True,
        "fit_converged_all": True,
        "fit_diagnostics_finite": True,
        "fisher_exact_labels_all": True,
        "r_update_semantics_ok": True,
        "recovery_reported_matches_recomputed": True,
        "recovery_all_true": True,
        "eval_nll_complete_finite": True,
        "quick_train_not_truncated": True,
        "all_panel_finite": True,
    }
    for panel in panels_expected:
        pan = panels.get(panel) or {}
        if pan.get("quick_truncated_train_bins") is not None:
            checks["quick_train_not_truncated"] = False
        if pan.get("all_finite") is not True:
            checks["all_panel_finite"] = False
        # Independent regeneration of synthetic truth/data metadata.
        data = NB.truth_and_data_stca(panel, protocol)
        di = data["data_info"]
        rec_di = pan.get("data_info") or {}
        for k in ("train_counts_sha256", "eval_counts_sha256",
                  "train_sha256_raw_float64", "eval_sha256_raw_float64",
                  "params_seed", "train_seed", "eval_seed",
                  "train_gamma_clip_count", "eval_gamma_clip_count",
                  "gamma_clip_limit", "T_init_global"):
            if rec_di.get(k) != di.get(k):
                checks["synthetic_data_sha_truth_match"] = False
        tp = pan.get("true_params") or {}
        for k in ("A", "Q", "Pinf", "mu0", "V0", "C", "b", "r"):
            try:
                if not np.array_equal(
                        np.asarray(tp.get(k), dtype=np.float64),
                        np.asarray(data["true"][k], dtype=np.float64)):
                    checks["synthetic_data_sha_truth_match"] = False
            except Exception:
                checks["synthetic_data_sha_truth_match"] = False
        for k in ("theta", "rho"):
            if not (tp.get(k) == float(data["true"][k])):
                checks["synthetic_data_sha_truth_match"] = False
        arms = pan.get("arms") or {}
        if set(arms) != {"K0_frozen", "K1_joint"}:
            checks["arms_complete"] = False
            checks["fit_converged_all"] = False
            checks["fit_diagnostics_finite"] = False
            checks["fisher_exact_labels_all"] = False
            checks["r_update_semantics_ok"] = False
            checks["recovery_all_true"] = False
            checks["recovery_reported_matches_recomputed"] = False
            checks["eval_nll_complete_finite"] = False
            continue
        k0 = arms["K0_frozen"].get("metrics") or {}
        k1 = arms["K1_joint"].get("metrics") or {}
        f0 = arms["K0_frozen"].get("fit_meta") or {}
        f1 = arms["K1_joint"].get("fit_meta") or {}
        for met, fm in ((k0, f0), (k1, f1)):
            if not (met.get("converged") is True and fm.get("converged") is True):
                checks["fit_converged_all"] = False
            iters = fm.get("iterations")
            if not (isinstance(iters, int) and not isinstance(iters, bool)
                    and 1 <= iters <= int(nb["em_max_iter"])):
                checks["fit_converged_all"] = False
            if not (fm.get("fit_returned_finite") is True
                    and fm.get("solver_history_finite") is True
                    and fm.get("r_in_bounds") is True
                    and met.get("fit_returned_finite") is True
                    and met.get("solver_history_finite") is True
                    and met.get("r_in_bounds") is True
                    and met.get("e_step_final_newton_converged") is True):
                checks["fit_diagnostics_finite"] = False
            for keyset in (met, fm):
                if not (keyset.get("e_step_hessian_type") == "fisher_scoring"
                        and keyset.get("e_step_exact_observed_hessian") is False):
                    checks["fisher_exact_labels_all"] = False
            for fld in ("F_initial", "F_final", "iterations",
                        "e_step_newton_converged_fraction",
                        "r_mean_abs_log_err", "r_max_abs_log_err",
                        "cov0_obs_frobenius_rel_err",
                        "lag_cov_mean_frobenius_rel_err", "eval_nll"):
                if not _is_finite_num(met.get(fld)):
                    checks["fit_diagnostics_finite"] = False
            ev = met.get("eval") or {}
            if not (met.get("eval_nll") is not None and _is_finite_num(met.get("eval_nll"))
                    and ev.get("ok") is True and ev.get("all_finite") is True
                    and ev.get("filter_finite") is True):
                checks["eval_nll_complete_finite"] = False
        # Recovery recomputation.
        rec = pan.get("recovery_checks") or {}
        if set(rec) != required_recovery:
            checks["recovery_all_true"] = False
            checks["recovery_reported_matches_recomputed"] = False
        try:
            r0 = float(k0["r_mean_abs_log_err"])
            r1 = float(k1["r_mean_abs_log_err"])
            rec_rel = (r0 - r1) / max(r0, 1e-12)
            recomp = {
                "r_error_rel_reduction": rec_rel,
                "F_non_decreasing_K0": bool(
                    float(k0["F_final"]) - float(k0["F_initial"]) >= float(g["F_final_minus_initial_min"])),
                "F_non_decreasing_K1": bool(
                    float(k1["F_final"]) - float(k1["F_initial"]) >= float(g["F_final_minus_initial_min"])),
                "cov0_K1_not_worse": bool(
                    float(k1["cov0_obs_frobenius_rel_err"])
                    <= (1.0 + float(g["cov0_frobenius_allow_increase"]))
                    * float(k0["cov0_obs_frobenius_rel_err"])),
                "e_step_converged_K0": bool(
                    float(k0["e_step_newton_converged_fraction"]) >= float(g["e_step_converged_fraction_min"])),
                "e_step_converged_K1": bool(
                    float(k1["e_step_newton_converged_fraction"]) >= float(g["e_step_converged_fraction_min"])),
                "eval_nll_K1_not_worse": bool(
                    float(k1["eval_nll"]) <= (1.0 + float(g["eval_nll_allow_increase"]))
                    * float(k0["eval_nll"])),
                "lag_cov_K1_not_worse": bool(
                    float(k1["lag_cov_mean_frobenius_rel_err"])
                    <= (1.0 + float(g["lag_cov_mean_frobenius_allow_increase"]))
                    * float(k0["lag_cov_mean_frobenius_rel_err"])),
                "joint_r_error_rel_reduction_pass": bool(rec_rel >= r_min),
            }
            for k, val in recomp.items():
                rep = rec.get(k)
                if isinstance(val, bool):
                    if rep is not val:
                        checks["recovery_reported_matches_recomputed"] = False
                else:
                    if not (_is_finite_num(rep) and _is_finite_num(val)
                            and math.isclose(float(rep), float(val),
                                             rel_tol=1e-12, abs_tol=1e-12)):
                        checks["recovery_reported_matches_recomputed"] = False
                if (isinstance(val, bool) and val is not True) or (not isinstance(val, bool) and not val):
                    checks["recovery_all_true"] = False
            if not all(rec.get(k) is True for k in required_recovery if k != "r_error_rel_reduction"):
                checks["recovery_all_true"] = False
            if not (rec.get("r_error_rel_reduction") is not None
                    and _is_finite_num(rec.get("r_error_rel_reduction"))):
                checks["recovery_all_true"] = False
        except Exception:
            checks["recovery_reported_matches_recomputed"] = False
            checks["recovery_all_true"] = False
        # K0 frozen r / K1 updated r.
        init_r = np.asarray((pan.get("init_params") or {}).get("r"), dtype=np.float64)
        k0_r = np.asarray(k0.get("r_hat"), dtype=np.float64)
        k1_r = np.asarray(k1.get("r_hat"), dtype=np.float64)
        try:
            k0_stayed = bool(np.allclose(k0_r, init_r, rtol=0.0, atol=1e-12))
            k1_changed = bool(not np.allclose(k1_r, init_r, rtol=0.0, atol=1e-12))
        except Exception:
            k0_stayed = False
            k1_changed = False
        if not (k0.get("r_updated") is False and k0.get("r_update_count") == 0
                and k0.get("k0_frozen_r_stayed") is True and k0_stayed):
            checks["r_update_semantics_ok"] = False
        if not (k1.get("r_updated") is True
                and isinstance(k1.get("r_update_count"), int)
                and not isinstance(k1.get("r_update_count"), bool)
                and 1 <= k1.get("r_update_count") <= int(nb["em_max_iter"])
                and k1_changed):
            checks["r_update_semantics_ok"] = False
    if section.get("all_finite") is not True:
        checks["all_panel_finite"] = False
    return checks, {
        "required_completion_keys": list(required_completion),
        "required_recovery_keys": sorted(required_recovery),
        "joint_r_error_rel_reduction_min": r_min,
    }


def _normalize_gate(section_name: str, section: dict, protocol: dict):
    name = SECTION_TO_GATE[section_name]
    requirements = protocol["gates"][name]
    extra = _gate_extra_checks(section_name, section, protocol)
    orig_gate = section.get("gate")
    derived = section_name == "P1-NB"
    if derived:
        derived_checks, _ = _nb_derived_checks(section, protocol)
        reported_label = None
        reported_req = None
        reported_pass = None
        reported_checks = derived_checks
        name_ok = True
        req_ok = True
        checks_match = True
        base_pass = bool(section.get("all_finite") is True and _all_checks_true(derived_checks))
        checks = copy.deepcopy(derived_checks)
        derived_pass_used = bool(_all_checks_true(derived_checks))
    elif isinstance(orig_gate, dict):
        reported_label = orig_gate.get("name")
        reported_req = orig_gate.get("requirements")
        reported_pass = orig_gate.get("pass")
        reported_checks = orig_gate.get("gate_checks")
        section_checks = section.get("gate_checks")
        name_ok = bool(reported_label == name)
        req_ok = bool(reported_req == requirements)
        checks_match = bool(section_checks == reported_checks)
        checks = copy.deepcopy(section_checks if section_checks is not None else reported_checks)
        base_pass = bool(reported_pass is True and section.get("gate_pass") is True
                         and checks_match)
        derived_pass_used = None
    elif isinstance(orig_gate, str):
        reported_label = orig_gate
        reported_req = section.get("gate_requirement")
        reported_pass = section.get("gate_pass")
        reported_checks = section.get("gate_checks")
        name_ok = bool(reported_label == name)
        req_ok = bool(reported_req is None or reported_req == requirements)
        checks_match = True
        checks = copy.deepcopy(reported_checks)
        base_pass = bool(reported_pass is True)
        derived_pass_used = None
    else:
        reported_label = orig_gate
        reported_req = None
        reported_pass = None
        reported_checks = section.get("gate_checks")
        name_ok = False
        req_ok = False
        checks_match = False
        checks = {}
        base_pass = False
        derived_pass_used = None
    if not isinstance(checks, dict):
        checks = {}
    for k, v in extra.items():
        if k in checks and checks[k] != v:
            checks[f"audit_conflict_{k}"] = False
        checks[k] = bool(v)
    checks_all_true = _all_checks_true(checks)
    final_pass = bool(
        base_pass and checks_all_true and name_ok and req_ok and checks_match
        and section.get("all_finite") is True)
    if derived:
        section["gate_checks"] = checks
        section["gate_requirement"] = requirements
        section["gate_pass"] = final_pass
        gate = {
            "name": name,
            "requirements": requirements,
            "pass": final_pass,
            "derived_from_section": True,
            "derived_pass_used": bool(derived_pass_used),
            "section_reported_label": reported_label,
            "section_reported_requirements": reported_req,
            "section_reported_pass": reported_pass,
            "section_all_finite": bool(section.get("all_finite") is True),
            "gate_checks_all_true": checks_all_true,
            "gate_name_consistent": name_ok,
            "requirements_consistent": req_ok,
            "section_checks_match_gate_checks": checks_match,
            "protocol_coverage_checks": extra,
            "gate_checks": checks,
        }
    else:
        section["gate_checks"] = checks
        section["gate_requirement"] = requirements
        section["gate_pass"] = final_pass
        gate = {
            "name": name,
            "requirements": requirements,
            "pass": final_pass,
            "section_reported_label": reported_label,
            "section_reported_requirements": reported_req,
            "section_reported_pass": bool(reported_pass) if reported_pass is not None else False,
            "section_all_finite": bool(section.get("all_finite") is True),
            "gate_checks_all_true": checks_all_true,
            "gate_name_consistent": name_ok,
            "requirements_consistent": req_ok,
            "section_checks_match_gate_checks": checks_match,
            "protocol_coverage_checks": extra,
            "gate_checks": checks,
        }
    section["gate"] = gate
    return gate


# ---------------------------------------------------------------------------
# Run audit
# ---------------------------------------------------------------------------
def run_audit(protocol: dict, quick: bool = False) -> dict:
    t_all = time.time()
    fc = R.verify_frozen(protocol)
    fc_pub = R.frozen_checks_public(fc)
    protocol_sha = R.sha_file(STCA_PROTOCOL_PATH)
    design_path = protocol["design_doc"]
    design_sha = R.sha_file(design_path)
    if not fc.get("all_ok"):
        raise RuntimeError(f"frozen source verification failed before audit: {fc.get('mismatches')}")
    if protocol_sha != STCA_PROTOCOL_SHA:
        raise RuntimeError(f"STCA protocol SHA mismatch: {protocol_sha} != {STCA_PROTOCOL_SHA}")
    if design_sha != STCA_DESIGN_SHA:
        raise RuntimeError(f"STCA design SHA mismatch: {design_sha} != {STCA_DESIGN_SHA}")
    if protocol.get("design_sha256") != STCA_DESIGN_SHA:
        raise RuntimeError("protocol design_sha256 does not match frozen design SHA")
    if protocol.get("same_mice_caveat") != SAME_MICE_CAVEAT:
        raise RuntimeError("protocol same_mice_caveat mismatch")
    if protocol.get("compliance") != COMPLIANCE_EXPECTED:
        raise RuntimeError("protocol compliance flags mismatch")
    if protocol.get("outputs", {}).get("score_path") != FORMAL_SCORE_PATH:
        raise RuntimeError("protocol score_path mismatch")
    if protocol.get("outputs", {}).get("validation_path") != FORMAL_VALIDATION_PATH:
        raise RuntimeError("protocol validation_path mismatch")
    if R.sha_file(STCA_PROTOCOL_PATH) != protocol.get("protocol_sha256"):
        # Protocol files need not embed own sha, but record this separately.
        pass

    timings = {}
    sections = {}

    cache, cache_meta, cache_seconds = _build_joint_cache(protocol, quick=quick)
    timings["joint_cache"] = {"wall_seconds": round(cache_seconds, 3),
                              "section_seconds": round(cache_seconds, 3)}

    def _run(name: str, fn):
        t0 = time.time()
        res = fn()
        wall = time.time() - t0
        timings[name] = {
            "wall_seconds": round(wall, 3),
            "section_seconds": res.get("seconds") if isinstance(res, dict) else None,
        }
        sections[name] = res
        return res

    _run("P0-T", lambda: P0.run_p0_tail(protocol, joint_cache=cache, quick=quick))
    _run("P0-C", lambda: P0.run_p0_cov(protocol, joint_cache=cache, quick=quick))
    _run("P0-P", lambda: P0.run_p0_prob(protocol, joint_cache=cache, quick=quick))
    # Release heavy simulation cache before independent sections.
    cache.clear()
    gc.collect()

    _run("P0-Q", lambda: P0.run_p0_quad(protocol, quick=quick))
    _run("P0-M", lambda: M.run_p0_mc(protocol, quick=quick))
    _run("P0-A", lambda: A.run_p0_ablation(protocol, quick=quick))
    _run("P1-O", lambda: P1O.run_p1o(protocol, quick=quick))
    _run("P1-NB", lambda: NB.run_nb_stca(protocol, quick=quick))

    # Normalize gates; add protocol coverage checks without hiding section reports.
    gates = {}
    for section_name in ("P0-T", "P0-C", "P0-P", "P0-Q", "P0-M",
                         "P0-A", "P1-O", "P1-NB"):
        gate = _normalize_gate(section_name, sections[section_name], protocol)
        gates[gate["name"]] = gate

    for section_name, gate_name in SECTION_TO_GATE.items():
        if gate_name not in gates:
            gates[gate_name] = {
                "name": gate_name,
                "requirements": protocol["gates"][gate_name],
                "pass": False,
                "gate_checks": {},
            }

    snapshot, status_checks, _ = _old_status_snapshot(protocol)
    old_status = {
        "snapshot": snapshot,
        "checks": status_checks,
        "all_checks_pass": bool(all(status_checks.values())),
        "all_hashes_unchanged": bool(all(
            v for k, v in status_checks.items()
            if k.endswith("_sha_expected") or k.endswith("_readonly_listed_matching"))),
        "note": (
            "Independent read-only snapshot of old P0-B/P0-D/P0-O/P0-L/P0-K/P0-E "
            "score+validation hashes and statuses; no old file modified."
        ),
    }
    old_fail = _old_fail_preservation(snapshot, status_checks)

    # Raw finite scan before conversion; expected None sentinels are allowed.
    raw_nonfinite = _scan_nonfinite(sections, "sections")
    nonfinite_records = []
    safe_sections = _json_safe(sections, "sections", nonfinite_records)
    safe_gates = _json_safe(gates, "gates", nonfinite_records)
    safe_timings = _json_safe(timings, "section_timings", nonfinite_records)
    safe_status = _json_safe(old_status, "old_status_preservation", nonfinite_records)
    safe_fail = _json_safe(old_fail, "old_fail_preservation", nonfinite_records)
    safe_cache = _json_safe(cache_meta, "joint_cache_meta", nonfinite_records)
    # Scan after conversion to make sure explicit None sentinels are allowed but
    # no numeric non-finite slipped through.
    post_nonfinite = _scan_nonfinite({
        "sections": safe_sections,
        "gates": safe_gates,
        "old_status_preservation": safe_status,
        "old_fail_preservation": safe_fail,
        "joint_cache_meta": safe_cache,
    }, "score")

    section_flags = {
        k: bool((sections.get(k) or {}).get("all_finite") is True)
        for k in SECTION_TO_GATE
    }
    gates_all_true = bool(
        set(gates) == set(EXPECTED_GATES)
        and all(gates[g].get("pass") is True for g in EXPECTED_GATES))
    gate_pass = bool(gates_all_true and all(section_flags.values()))
    all_finite = bool(
        all(section_flags.values())
        and cache_meta.get("all_finite") is True
        and cache_meta.get("all_origins_success") is True
        and not raw_nonfinite
        and not nonfinite_records
        and not post_nonfinite
        and old_status["all_checks_pass"])
    # Freeze verification after sections to prove nothing frozen changed.
    fc_after = R.verify_frozen(protocol)
    fc_after_pub = R.frozen_checks_public(fc_after)
    frozen_after_ok = bool(fc_after.get("all_ok"))
    protocol_sha_after = R.sha_file(STCA_PROTOCOL_PATH)
    design_sha_after = R.sha_file(design_path)

    quick_out_path = QUICK_SCORE_PATH if quick else protocol["outputs"]["score_path"]
    score = {
        "schema": SCORE_SCHEMA,
        "module": AUDIT_MODULE,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": STCA_PROTOCOL_PATH,
        "protocol_sha256": protocol_sha,
        "design_path": design_path,
        "design_sha256": design_sha,
        "output_path": quick_out_path,
        "formal_score_path": protocol["outputs"]["score_path"],
        "quick": bool(quick),
        "frozen_checks": fc_pub,
        "frozen_ok": bool(fc.get("all_ok") and frozen_after_ok),
        "frozen_checks_after": fc_after_pub,
        "protocol_sha256_after": protocol_sha_after,
        "design_sha256_after": design_sha_after,
        "compliance": dict(COMPLIANCE_EXPECTED),
        "protocol_compliance": dict(protocol.get("compliance", {})),
        "same_mice_caveat": SAME_MICE_CAVEAT,
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "real_panel_joint_fit_hold": True,
        "real_panel_joint_fit_status": "HOLD",
        "scored": False,
        "promotion": "none",
        "sections": safe_sections,
        "gates": safe_gates,
        "gate_pass": gate_pass,
        "all_gates_true": gates_all_true,
        "section_all_finite": section_flags,
        "all_finite": all_finite,
        "nonfinite_raw_count": len(raw_nonfinite),
        "nonfinite_conversion_records": nonfinite_records,
        "nonfinite_post_scan": post_nonfinite,
        "explicit_none_sentinel_count": int(_count_explicit_none(safe_sections)),
        "old_status_preservation": safe_status,
        "old_fail_preservation": safe_fail,
        "joint_cache_meta": safe_cache,
        "section_timings": safe_timings,
        "seconds": round(float(time.time() - t_all), 3),
        "notes": {
            "joint_cache": (
                "Shared P0-T/P0-C/P0-P cache uses default STCA seeds; "
                "B4-seed diagnostic is computed separately and never used as formal seed."
            ),
            "P1-O_convergence": (
                "P1-O convergence diagnostics and optimizer success/failure are reported "
                "as-is from the frozen maxiter budget; no optimizer convergence is claimed "
                "unless the section records it."
            ),
            "P1-NB": (
                "No gate field is emitted by stca_v1_nb.run_nb_stca; the audit derives the "
                "STCA-NB gate from completion booleans, panel recovery checks, synthetic "
                "data/truth SHA match, finite fit diagnostics, Fisher/Exact labels, and EM "
                "convergence. False recovery checks are not ignored."
            ),
            "explicit_none": (
                "Explicit JSON null sentinels are allowed (e.g. undefined correlation "
                "metrics). Numeric NaN/Inf are rejected and recorded; none are expected."
            ),
        },
    }
    # JSON-safety round trip for score itself.
    score_nf = []
    score_safe = _json_safe(score, "$", score_nf)
    score_safe["nonfinite_conversion_records"] = list(
        score_safe.get("nonfinite_conversion_records", [])) + score_nf
    if score_nf:
        score_safe["all_finite"] = False
    # Note: top-level gate_pass is based on section verdicts; all_finite includes
    # additional independent scans. Never claim a gate pass when score is not finite.
    if not score_safe.get("all_finite"):
        score_safe["gate_pass"] = False
        for gname, g in score_safe.get("gates", {}).items():
            if isinstance(g, dict):
                g["pass"] = False
    return score_safe


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _validate_score_sections(score: dict, protocol: dict):
    checks = {}
    details = {}
    sections = score.get("sections") if isinstance(score.get("sections"), dict) else {}
    gates = score.get("gates") if isinstance(score.get("gates"), dict) else {}
    required_sections = ["P0-T", "P0-C", "P0-P", "P0-Q", "P0-M", "P0-A", "P1-O", "P1-NB"]
    checks["sections_all_present"] = bool(all(s in sections for s in required_sections))
    checks["sections_exact_keys"] = bool(set(sections) == set(required_sections))
    checks["gates_exact_keys"] = bool(set(gates) == set(EXPECTED_GATES))

    for sname in required_sections:
        sec = sections.get(sname) if isinstance(sections.get(sname), dict) else {}
        gname = SECTION_TO_GATE[sname]
        sec_gate = sec.get("gate") if isinstance(sec.get("gate"), dict) else {}
        top_gate = gates.get(gname) if isinstance(gates.get(gname), dict) else {}
        checks[f"{sname}_all_finite"] = sec.get("all_finite") is True
        checks[f"{sname}_gate_pass"] = sec.get("gate_pass") is True
        checks[f"{sname}_section_gate_name_requirements"] = bool(
            sec_gate.get("name") == gname
            and sec_gate.get("requirements") == protocol["gates"][gname]
            and sec_gate.get("pass") is True)
        checks[f"{sname}_section_gate_checks_true"] = bool(
            _all_checks_true(sec_gate.get("gate_checks")))
        checks[f"{sname}_section_gate_checks_match_section"] = bool(
            sec_gate.get("gate_checks") == sec.get("gate_checks"))
        checks[f"{sname}_top_gate_name_requirements_pass"] = bool(
            top_gate.get("name") == gname
            and top_gate.get("requirements") == protocol["gates"][gname]
            and top_gate.get("pass") is True)
        checks[f"{sname}_top_gate_checks_true"] = bool(
            _all_checks_true(top_gate.get("gate_checks")))
        checks[f"{sname}_top_gate_checks_equal_section"] = bool(
            top_gate.get("gate_checks") == sec.get("gate_checks"))
        checks[f"{sname}_top_gate_coverage_checks_true"] = bool(
            _all_checks_true(top_gate.get("protocol_coverage_checks")))
        checks[f"{sname}_gate_pass_consistent"] = bool(
            sec.get("gate_pass") is True
            and sec_gate.get("pass") is True
            and top_gate.get("pass") is True)

    # P0-T coverage
    cfg = protocol["common"]
    animals = list(cfg["animals"])
    arms = list(cfg["arms"])
    hset = {"4", "8"}
    sec_t = sections.get("P0-T") if isinstance(sections.get("P0-T"), dict) else {}
    anim_t = sec_t.get("animals") if isinstance(sec_t.get("animals"), dict) else {}
    checks["p0t_animals_exact"] = bool(set(anim_t) == set(animals))
    checks["p0t_arms_exact"] = bool(
        set(anim_t) == set(animals) and all(
            set((anim_t.get(a) or {}).get("arms", {})) == set(arms) for a in animals))
    checks["p0t_grid_complete_true"] = sec_t.get("grid_complete") is True

    # P0-C coverage
    sec_c = sections.get("P0-C") if isinstance(sections.get("P0-C"), dict) else {}
    anim_c = sec_c.get("animals") if isinstance(sec_c.get("animals"), dict) else {}
    checks["p0c_animals_exact"] = bool(set(anim_c) == set(animals))
    checks["p0c_arms_h_exact"] = bool(
        set(anim_c) == set(animals) and all(
            set((anim_c.get(a) or {}).get("arms", {})) == set(arms)
            and all(set(((anim_c.get(a) or {}).get("arms", {}).get(arm) or {}).get("H", {})) == hset
                    for arm in arms)
            for a in animals))
    sr = sec_c.get("seed_reconciliation") if isinstance(sec_c.get("seed_reconciliation"), dict) else {}
    checks["p0c_seed_reconciliation_degree_identical"] = bool(
        (sr.get("diagnostic_with_b4_seed") or {}).get("definitions_identical_under_same_seed") is True
        and sr.get("all_finite") is True)
    checks["p0c_seed_default_vs_b4_recorded"] = bool(
        "stca_default_seed_vs_b4" in sr
        and sr.get("b4_seed") is not None and sr.get("stca_default_seed") is not None
        and sr.get("stca_default_seed") != sr.get("b4_seed"))

    # P0-P coverage
    sec_p = sections.get("P0-P") if isinstance(sections.get("P0-P"), dict) else {}
    anim_p = sec_p.get("animals") if isinstance(sec_p.get("animals"), dict) else {}
    checks["p0p_animals_exact"] = bool(set(anim_p) == set(animals))
    checks["p0p_arms_h_exact"] = bool(
        set(anim_p) == set(animals) and all(
            set((anim_p.get(a) or {}).get("arms", {})) == set(arms)
            and all(set(((anim_p.get(a) or {}).get("arms", {}).get(arm) or {}).get("H", {})) == hset
                    for arm in arms)
            for a in animals))
    checks["p0p_s3_mean_preservation_all"] = bool(
        set(anim_p) == set(animals) and all(
            (anim_p.get(a) or {}).get("s3_mean_preservation", {}).get("within_tolerance") is True
            and (anim_p.get(a) or {}).get("s3_mean_preservation", {}).get("all_finite") is True
            for a in animals))

    # P0-Q coverage
    q = protocol["quadrature"]
    b2_pts, _ = R.b2_hard_points(protocol, cfg["b2_score"])
    n_b2_expected = len(b2_pts)
    n_grid = len(q["stress_lm"]) * len(q["stress_v"]) * len(q["stress_k"])
    n_stress_expected = 2 * n_grid
    sec_q = sections.get("P0-Q") if isinstance(sections.get("P0-Q"), dict) else {}
    summ_q = sec_q.get("summary") if isinstance(sec_q.get("summary"), dict) else {}
    meta_q = sec_q.get("stress_grid_meta") if isinstance(sec_q.get("stress_grid_meta"), dict) else {}
    b2res = sec_q.get("b2_points") if isinstance(sec_q.get("b2_points"), list) else []
    stpres = sec_q.get("stress_results") if isinstance(sec_q.get("stress_results"), list) else []
    checks["p0q_b2_count_expected"] = bool(
        n_b2_expected > 0 and len(b2res) == n_b2_expected
        and summ_q.get("n_b2") == n_b2_expected
        and summ_q.get("n_b2_expected") == n_b2_expected)
    checks["p0q_stress_count_expected"] = bool(
        len(stpres) == n_stress_expected
        and summ_q.get("n_stress_evals") == n_stress_expected
        and meta_q.get("n_grid_points") == n_grid
        and meta_q.get("n_evaluations") == n_stress_expected)
    checks["p0q_stress_axes_match_protocol"] = bool(
        meta_q.get("lm") == [float(x) for x in q["stress_lm"]]
        and meta_q.get("v") == [float(x) for x in q["stress_v"]]
        and meta_q.get("k") == [int(x) for x in q["stress_k"]])
    checks["p0q_records_finite_pass"] = bool(
        len(b2res) > 0 and len(stpres) > 0
        and all(r.get("all_finite") is True and r.get("gate_pass") is True for r in b2res)
        and all(r.get("all_finite") is True and r.get("gate_pass") is True for r in stpres))

    # P0-M coverage
    mc = protocol["mc"]
    j_animals = list(mc["jensen_animals"])
    j_S = [int(x) for x in mc["jensen_S"]]
    cells_expected = int(mc["jensen_cells_per_animal_arm"])
    sec_m = sections.get("P0-M") if isinstance(sections.get("P0-M"), dict) else {}
    anim_m = sec_m.get("animals") if isinstance(sec_m.get("animals"), dict) else {}
    jens = sec_m.get("jensen") if isinstance(sec_m.get("jensen"), dict) else {}
    checks["p0m_animals_exact"] = bool(set(anim_m) == set(animals))
    checks["p0m_jensen_animals_exact"] = bool(set(jens) == set(j_animals))
    checks["p0m_jensen_arms_exact"] = bool(
        set(jens) == set(j_animals) and all(
            set((jens.get(a) or {})) == set(arms) for a in j_animals))
    checks["p0m_jensen_S_exact"] = bool(
        set(jens) == set(j_animals) and all(
            [int(x) for x in (((jens.get(a) or {}).get(arm) or {}).get("S_values", []))] == j_S
            for a in j_animals for arm in arms))
    checks["p0m_jensen_cells_exact"] = bool(
        set(jens) == set(j_animals) and all(
            (((jens.get(a) or {}).get(arm) or {}).get("n_cells") == cells_expected
             and len((((jens.get(a) or {}).get(arm) or {}).get("cells", []))) == cells_expected)
            for a in j_animals for arm in arms))
    gcm = sec_m.get("gate_checks") if isinstance(sec_m.get("gate_checks"), dict) else {}
    checks["p0m_gate_all_pass_flags"] = bool(
        gcm.get("all_animals_pass") is True and gcm.get("all_jensen_pass") is True)

    # P0-A coverage
    ab = protocol["ablation"]
    models = list(ab["models"])
    sec_a = sections.get("P0-A") if isinstance(sections.get("P0-A"), dict) else {}
    anim_a = sec_a.get("animals") if isinstance(sec_a.get("animals"), dict) else {}
    checks["p0a_animals_exact"] = bool(set(anim_a) == set(animals))
    checks["p0a_models_exact"] = bool(
        set(anim_a) == set(animals) and all(
            set((anim_a.get(a) or {}).get("models", {})) == set(models)
            for a in animals))
    checks["p0a_models_all_finite"] = bool(
        set(anim_a) == set(animals) and all(
            ((anim_a.get(a) or {}).get("models", {}).get(m) or {}).get("all_finite") is True
            for a in animals for m in models))
    checks["p0a_shared_matching_converged"] = bool(
        set(anim_a) == set(animals) and all(
            ((anim_a.get(a) or {}).get("shared_matching", {}).get("T3_a3", {}).get("converged_all") is True)
            and ((anim_a.get(a) or {}).get("shared_matching", {}).get("T4_a4", {}).get("converged_all") is True)
            and ((anim_a.get(a) or {}).get("shared_matching", {}).get("T4_r4", {}).get("all_finite") is True)
            for a in animals))

    # P1-O coverage (independent recomputation helpers)
    sec_o = sections.get("P1-O") if isinstance(sections.get("P1-O"), dict) else {}
    p1o_checks = _gate_extra_checks("P1-O", sec_o, protocol)
    for k, v in p1o_checks.items():
        checks[f"p1o_{k}"] = bool(v)
    conv = sec_o.get("convergence_audit") if isinstance(sec_o.get("convergence_audit"), dict) else {}
    details["p1o_convergence"] = {
        "optimizer_convergence_claimed": conv.get("optimizer_convergence_claimed"),
        "optimizer_success_count": conv.get("optimizer_success_count"),
        "config_count": conv.get("config_count"),
        "all_optimizer_success_true": conv.get("all_optimizer_success_true"),
        "all_hit_status1_maxiter": conv.get("all_hit_status1_maxiter"),
        "frozen_maxiter": conv.get("frozen_maxiter"),
        "diagnostics_complete_finite": conv.get("diagnostics_complete_finite"),
    }
    checks["p1o_no_false_convergence_claim"] = bool(
        not (conv.get("optimizer_convergence_claimed") is True
             and conv.get("all_optimizer_success_true") is not True))
    checks["p1o_opt_budget_matches_protocol"] = bool(
        conv.get("frozen_maxiter") == int(protocol["optimizer"]["lbfgsb"]["maxiter"]))
    checks["p1o_f_e_candidate_separate"] = bool(
        sec_o.get("gate_checks", {}).get("f_e_candidate_separate") is True)
    checks["p1o_fisher_exact_separate"] = bool(
        sec_o.get("gate_checks", {}).get("fisher_exact_separate") is True)
    checks["p1o_no_hessian_jitter"] = bool(
        sec_o.get("gate_checks", {}).get("no_hessian_jitter") is True)

    # P1-NB coverage / independent recovery recomputation
    sec_n = sections.get("P1-NB") if isinstance(sections.get("P1-NB"), dict) else {}
    nb_checks, nb_details = _nb_derived_checks(sec_n, protocol)
    for k, v in nb_checks.items():
        checks[f"p1nb_{k}"] = bool(v)
    details["p1nb"] = nb_details

    # Joint cache metadata
    cm = score.get("joint_cache_meta") if isinstance(score.get("joint_cache_meta"), dict) else {}
    ce = cm.get("entries") if isinstance(cm.get("entries"), list) else []
    expected_entries = {(a, arm, H) for a in animals for arm in arms for H in (4, 8)}
    got_entries = [(e.get("animal"), e.get("arm"), e.get("H")) for e in ce if isinstance(e, dict)]
    checks["cache_entries_complete"] = bool(
        len(ce) == len(expected_entries)
        and set(got_entries) == expected_entries
        and len(got_entries) == len(expected_entries)
        and cm.get("n_entries") == len(expected_entries)
        and cm.get("expected_formal_entry_count") == len(expected_entries)
        and cm.get("complete_for_formal") is True)
    checks["cache_default_seeds_rule"] = bool(
        cm.get("default_seeds_only") is True
        and cm.get("joint_seed_prefix") == R.JOINT_SEED_PREFIX
        and cm.get("seed_rule") == R.SEED_RULE
        and all(
            e.get("seed") == R.stca_seed(R.JOINT_SEED_PREFIX, e.get("animal"), e.get("arm"), e.get("H"))
            and e.get("seed_matches_rule") is True
            and e.get("seed") == e.get("expected_seed")
            for e in ce if isinstance(e, dict)))
    checks["cache_all_finite_and_origins"] = bool(
        cm.get("all_finite") is True and cm.get("all_origins_success") is True
        and all(e.get("all_finite") is True and e.get("all_origins_ok") is True
                and e.get("cholesky_ok") is True
                and e.get("n_origins_success") == len(cfg["origins"])
                for e in ce if isinstance(e, dict)))

    # Times / top flags
    st = score.get("section_timings") if isinstance(score.get("section_timings"), dict) else {}
    checks["section_timings_complete"] = bool(
        all(k in st and isinstance(st.get(k), dict)
            and _is_finite_num(st[k].get("wall_seconds"))
            and float(st[k]["wall_seconds"]) >= 0.0
            for k in ["joint_cache", "P0-T", "P0-C", "P0-P", "P0-Q",
                      "P0-M", "P0-A", "P1-O", "P1-NB"]))
    checks["score_seconds_finite"] = bool(
        _is_finite_num(score.get("seconds")) and float(score["seconds"]) >= 0.0)
    checks["score_gate_pass_true"] = score.get("gate_pass") is True
    checks["score_all_gates_true"] = score.get("all_gates_true") is True
    checks["score_all_finite_true"] = score.get("all_finite") is True

    return checks, details


def validate_audit(protocol: dict) -> dict:
    t_all = time.time()
    checks = {}
    details = {}
    errors = []
    score_path = protocol["outputs"]["score_path"]
    validation_path = protocol["outputs"]["validation_path"]
    protocol_sha = R.sha_file(STCA_PROTOCOL_PATH)
    design_path = protocol["design_doc"]
    design_sha = R.sha_file(design_path)
    fc = R.verify_frozen(protocol)
    fc_pub = R.frozen_checks_public(fc)
    checks["protocol_sha_exact"] = bool(protocol_sha == STCA_PROTOCOL_SHA)
    checks["design_sha_exact"] = bool(design_sha == STCA_DESIGN_SHA)
    checks["protocol_design_sha_field_exact"] = bool(
        protocol.get("design_sha256") == STCA_DESIGN_SHA)
    checks["frozen_checks_all_ok"] = bool(fc.get("all_ok"))
    checks["protocol_caveat_exact"] = bool(
        protocol.get("same_mice_caveat") == SAME_MICE_CAVEAT)
    checks["protocol_compliance_exact"] = bool(
        protocol.get("compliance") == COMPLIANCE_EXPECTED)
    checks["protocol_real_panel_hold"] = bool(
        protocol.get("real_panel_joint_fit_authorized") is False
        and protocol.get("real_panel_joint_fit_executed") is False
        and protocol.get("real_panel_joint_fit_hold") is True
        and protocol.get("scored") is False
        and protocol.get("promotion") == "none")
    checks["score_path_formal"] = bool(score_path == FORMAL_SCORE_PATH)
    checks["validation_path_formal"] = bool(validation_path == FORMAL_VALIDATION_PATH)

    score = None
    score_sha = None
    checks["score_exists"] = bool(os.path.exists(score_path))
    if checks["score_exists"]:
        score_sha = R.sha_file(score_path)
        try:
            score = _strict_load_json(score_path)
            checks["score_strict_json_load"] = True
        except Exception as e:
            checks["score_strict_json_load"] = False
            errors.append(f"strict JSON parse failed: {e}")
            score = None
    else:
        checks["score_strict_json_load"] = False
        errors.append(f"score file missing: {score_path}")

    raw_nonfinite = []
    if isinstance(score, dict):
        raw_nonfinite = _scan_nonfinite(score, "score")
    checks["score_no_nonfinite_numbers"] = bool(
        isinstance(score, dict) and not raw_nonfinite)
    if raw_nonfinite:
        details["raw_nonfinite"] = raw_nonfinite[:50]

    required_top = [
        "schema", "protocol_path", "protocol_sha256", "design_path", "design_sha256",
        "frozen_checks", "frozen_ok", "compliance", "same_mice_caveat",
        "real_panel_joint_fit_authorized", "real_panel_joint_fit_executed",
        "real_panel_joint_fit_hold", "scored", "promotion", "quick",
        "all_finite", "sections", "gates", "gate_pass", "all_gates_true",
        "old_status_preservation", "old_fail_preservation", "joint_cache_meta",
    ]
    checks["score_required_top_level_fields"] = bool(
        isinstance(score, dict) and all(k in score for k in required_top))
    checks["score_schema_exact"] = bool(
        isinstance(score, dict) and score.get("schema") == SCORE_SCHEMA)
    checks["score_protocol_path_exact"] = bool(
        isinstance(score, dict) and score.get("protocol_path") == STCA_PROTOCOL_PATH)
    checks["score_design_path_exact"] = bool(
        isinstance(score, dict) and score.get("design_path") == design_path)
    checks["score_protocol_sha_matches"] = bool(
        isinstance(score, dict) and score.get("protocol_sha256") == protocol_sha)
    checks["score_design_sha_matches"] = bool(
        isinstance(score, dict) and score.get("design_sha256") == design_sha)
    checks["score_protocol_sha_frozen"] = bool(
        isinstance(score, dict) and score.get("protocol_sha256") == STCA_PROTOCOL_SHA)
    checks["score_design_sha_frozen"] = bool(
        isinstance(score, dict) and score.get("design_sha256") == STCA_DESIGN_SHA)
    checks["score_sha_after_protocol"] = bool(
        isinstance(score, dict) and score.get("protocol_sha256_after") == protocol_sha)
    checks["score_sha_after_design"] = bool(
        isinstance(score, dict) and score.get("design_sha256_after") == design_sha)
    checks["score_frozen_ok"] = bool(
        isinstance(score, dict) and score.get("frozen_ok") is True)
    checks["score_frozen_checks_equal_fresh"] = bool(
        isinstance(score, dict) and score.get("frozen_checks") == fc_pub)
    checks["score_frozen_checks_after_equal_fresh"] = bool(
        isinstance(score, dict) and score.get("frozen_checks_after") == fc_pub)
    checks["score_compliance_exact"] = bool(
        isinstance(score, dict) and score.get("compliance") == COMPLIANCE_EXPECTED)
    checks["score_protocol_compliance_exact"] = bool(
        isinstance(score, dict) and score.get("protocol_compliance") == COMPLIANCE_EXPECTED)
    checks["score_real_panel_flags"] = bool(
        isinstance(score, dict)
        and score.get("real_panel_joint_fit_authorized") is False
        and score.get("real_panel_joint_fit_executed") is False
        and score.get("real_panel_joint_fit_hold") is True
        and score.get("real_panel_joint_fit_status") == "HOLD"
        and score.get("scored") is False
        and score.get("promotion") == "none")
    checks["score_same_mice_caveat_exact"] = bool(
        isinstance(score, dict) and score.get("same_mice_caveat") == SAME_MICE_CAVEAT)
    checks["score_quick_false"] = bool(
        isinstance(score, dict) and score.get("quick") is False)
    checks["score_output_path_formal"] = bool(
        isinstance(score, dict) and score.get("output_path") == FORMAL_SCORE_PATH
        and score.get("formal_score_path") == FORMAL_SCORE_PATH)
    checks["score_all_finite_true"] = bool(
        isinstance(score, dict) and score.get("all_finite") is True)
    checks["score_gate_pass_true"] = bool(
        isinstance(score, dict) and score.get("gate_pass") is True)
    checks["score_all_gates_true"] = bool(
        isinstance(score, dict) and score.get("all_gates_true") is True)
    checks["score_no_nonfinite_conversion_records"] = bool(
        isinstance(score, dict)
        and score.get("nonfinite_conversion_records") == []
        and score.get("nonfinite_raw_count") == 0
        and score.get("nonfinite_post_scan") == [])

    # Old status independent validation
    fresh_snapshot, fresh_status_checks, _ = _old_status_snapshot(protocol)
    fresh_status = {
        "snapshot": fresh_snapshot,
        "checks": fresh_status_checks,
        "all_checks_pass": bool(all(fresh_status_checks.values())),
        "all_hashes_unchanged": bool(all(
            v for k, v in fresh_status_checks.items()
            if k.endswith("_sha_expected") or k.endswith("_readonly_listed_matching"))),
    }
    fresh_fail = _old_fail_preservation(fresh_snapshot, fresh_status_checks)
    checks["old_status_fresh_all_checks_pass"] = bool(fresh_status["all_checks_pass"])
    checks["old_fail_fresh_all_ok"] = bool(fresh_fail["all_ok"])
    checks["old_status_score_matches_fresh"] = bool(
        isinstance(score, dict)
        and isinstance(score.get("old_status_preservation"), dict)
        and score["old_status_preservation"].get("snapshot") == fresh_snapshot
        and score["old_status_preservation"].get("checks") == fresh_status_checks
        and score["old_status_preservation"].get("all_checks_pass") is True
        and score["old_status_preservation"].get("all_hashes_unchanged") is True)
    checks["old_fail_score_matches_fresh"] = bool(
        isinstance(score, dict)
        and score.get("old_fail_preservation") == _json_safe(fresh_fail))
    details["old_fail_preservation"] = fresh_fail

    # Sections validation
    if isinstance(score, dict):
        sec_checks, sec_details = _validate_score_sections(score, protocol)
        checks.update(sec_checks)
        details["sections"] = sec_details
    else:
        checks["sections_validatable"] = False
        details["sections"] = {"score_loaded": False}

    # Final finite scan of validation output payload itself.
    safe_checks = _json_safe(checks, "checks", [])
    nf_val = []
    payload_for_scan = {
        "checks": safe_checks,
        "details": details,
        "frozen_checks": fc_pub,
        "old_status_snapshot": fresh_snapshot,
    }
    nf_val = _scan_nonfinite(payload_for_scan, "validation_payload")
    checks["validation_payload_no_nonfinite"] = bool(not nf_val)
    checks["validation_payload_explicit_none_allowed"] = True  # None sentinels are allowed.
    # Update after adding final check; all checks must be bool True.
    all_checks_pass = bool(
        all(v is True for v in checks.values())
        and not raw_nonfinite
        and not nf_val
        and isinstance(score, dict)
        and score.get("all_finite") is True)
    all_finite = bool(not raw_nonfinite and not nf_val)
    out = {
        "schema": VALIDATION_SCHEMA,
        "module": AUDIT_MODULE,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "validation_path": validation_path,
        "score_path": score_path,
        "score_sha256": score_sha,
        "protocol_path": STCA_PROTOCOL_PATH,
        "protocol_sha256": protocol_sha,
        "design_path": design_path,
        "design_sha256": design_sha,
        "frozen_checks": fc_pub,
        "frozen_ok": bool(fc.get("all_ok")),
        "checks": safe_checks,
        "all_checks_pass": all_checks_pass,
        "all_finite": all_finite,
        "compliance": dict(COMPLIANCE_EXPECTED),
        "same_mice_caveat": SAME_MICE_CAVEAT,
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "real_panel_joint_fit_hold": True,
        "real_panel_joint_fit_status": "HOLD",
        "scored": False,
        "promotion": "none",
        "quick": False,
        "errors": errors,
        "details": _json_safe(details),
        "raw_nonfinite_count": len(raw_nonfinite),
        "seconds": round(float(time.time() - t_all), 3),
    }
    nf_out = []
    safe_out = _json_safe(out, "$", nf_out)
    if nf_out:
        safe_out["all_checks_pass"] = False
        safe_out["all_finite"] = False
        safe_out["errors"] = list(safe_out.get("errors", [])) + [
            {"nonfinite_validation_output": nf_out[:20]}]
    return safe_out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description="MAGI-HG STCA v1 audit/validation")
    parser.add_argument("command", choices=["run", "validate"])
    parser.add_argument("--quick", action="store_true",
                        help="quick smoke; writes only /tmp/stca_v1_score_quick.json")
    args = parser.parse_args(argv)

    protocol = R.load_protocol()
    if args.command == "run":
        score = run_audit(protocol, quick=bool(args.quick))
        out_path = QUICK_SCORE_PATH if args.quick else protocol["outputs"]["score_path"]
        R.save_json(out_path, score)
        print(json.dumps({
            "command": "run",
            "quick": bool(args.quick),
            "output_path": out_path,
            "gate_pass": score.get("gate_pass"),
            "all_gates_true": score.get("all_gates_true"),
            "all_finite": score.get("all_finite"),
            "gate_pass_by_name": {
                k: (v or {}).get("pass") for k, v in score.get("gates", {}).items()
            },
            "section_timings": score.get("section_timings"),
            "seconds": score.get("seconds"),
        }, indent=2))
        if not args.quick and not score.get("gate_pass"):
            sys.exit(1)
        return
    # validate
    if args.quick:
        raise SystemExit("--quick is only supported for run; formal validate always reads the formal score")
    val = validate_audit(protocol)
    R.save_json(protocol["outputs"]["validation_path"], val)
    print(json.dumps({
        "command": "validate",
        "validation_path": protocol["outputs"]["validation_path"],
        "all_checks_pass": val.get("all_checks_pass"),
        "all_finite": val.get("all_finite"),
        "failed_checks": [k for k, v in val.get("checks", {}).items() if v is not True],
        "seconds": val.get("seconds"),
    }, indent=2))
    if not val.get("all_checks_pass"):
        sys.exit(1)


if __name__ == "__main__":
    main()
