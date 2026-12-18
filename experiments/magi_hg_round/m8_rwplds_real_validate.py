"""Independent validation for M8-RW-PLDS real-data usability run.

Recomputes data manifest hashes, strong-unit sets/splits, per-cell data hashes,
finite checks, 3-cell fresh-process re-execution, protocol SHA checks and a
full score re-aggregation. Writes results/magi_hg/m8_rwplds_real_validation.json.

CLI:
  python -m experiments.magi_hg_round.m8_rwplds_real_validate
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m8_rwplds_real as R

ROOT = contract.ROOT
VALIDATION_PATH = "results/magi_hg/m8_rwplds_real_validation.json"
REPRO_CELLS = ["main_KS043_F-CAP_s1", "split_time_DY_016_F-FREE_w2_s0", "pred_PL050_F-CAP"]


def _sha_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha_y(Y: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(Y, dtype="<i8").tobytes()).hexdigest()


def _load_panels(proto: dict, animal: str):
    e250 = proto["data"]["bin250"][animal]
    e50 = proto["data"]["bin50"][animal]
    return (
        np.load(ROOT / e250["fit_counts_path"]).astype(np.int64),
        np.load(ROOT / e250["eval_counts_path"]).astype(np.int64),
        np.load(ROOT / e50["fit_counts_path"]).astype(np.int64),
        np.load(ROOT / e50["eval_counts_path"]).astype(np.int64),
    )


def _expected_Y(cell: dict, proto: dict, panels: dict):
    a = cell["animal"]
    fit250, ev250, fit50, _ = panels[a]
    s_rule = proto["strong_unit_rule"]["per_animal"][a]
    grid = cell["grid"]
    if grid == "pred":
        units = list(s_rule["units"])
        return fit250[:, units], ev250[:, units]
    if grid == "bin50":
        units = list(s_rule["units"])
        return fit50[:, units], None
    if grid == "split_unit":
        units = list(s_rule["split_unit"][cell["variant"]])
        return fit250[:, units], None
    units = list(s_rule["units"])
    if grid == "split_time":
        w1, w2 = proto["grids"]["split_time"]["windows"]
        a0, a1 = (w1 if cell["variant"] == "w1" else w2)
        return fit250[int(a0):int(a1)][:, units], None
    if grid == "long_t":
        return np.vstack([fit250, ev250])[:, units], None
    return fit250[:, units], None


def validate() -> dict:
    proto = R.load_protocol()
    proto_sha = R.verify_protocol()
    cells = R.build_cells()
    anomalies = []
    warnings = []

    # ---------------- G-PROTO (part 1: cell + score protocol fields) ----------------
    rows = {}
    proto_cell_mismatch = 0
    for c in cells:
        p = ROOT / R.CELL_DIR / f"{c['cell_key']}.json"
        if not p.exists():
            proto_cell_mismatch += 1
            anomalies.append({"type": "missing_cell", "cell": c["cell_key"]})
            continue
        row = json.loads(p.read_text())
        rows[c["cell_key"]] = row
        if (row.get("protocol_sha256") != proto_sha
                or row.get("protocol_recalculated_sha256") != proto_sha):
            proto_cell_mismatch += 1
            anomalies.append({"type": "cell_protocol_sha_mismatch", "cell": c["cell_key"]})
        if row["cell"]["fit_seed"] != R.fit_seed_for(c["grid"], c["animal"], c["seed_idx"]) \
                or row["cell"]["fit_seed"] != c["fit_seed"]:
            proto_cell_mismatch += 1
            anomalies.append({"type": "cell_fit_seed_mismatch", "cell": c["cell_key"]})
        if row["cell"]["cfg"] != proto["fitters"][c["arm"]]:
            proto_cell_mismatch += 1
            anomalies.append({"type": "cell_cfg_mismatch", "cell": c["cell_key"]})

    # ---------------- G-DATA ----------------
    panels = {}
    data_mismatches = []
    data_checked = {
        "fitmeta_files": 0, "plds_fit_files": 0, "panel_files": 0,
        "panel_y_hashes": 0, "block_sum_checks": 0, "strong_unit_sets": 0,
        "cells_y_hashes": 0,
    }
    for a in proto["data"]["cohort"]:
        e250 = proto["data"]["bin250"][a]
        e50 = proto["data"]["bin50"][a]
        meta_path = ROOT / e250["fitmeta_path"]
        if _sha_file(meta_path) != e250["fitmeta_sha256"]:
            data_mismatches.append({"animal": a, "what": "fitmeta_sha"})
        data_checked["fitmeta_files"] += 1
        meta = json.loads(meta_path.read_text())
        fit_path = ROOT / meta["plds_fit_path"]
        fit_sha = _sha_file(fit_path)
        if fit_sha != meta["plds_fit_sha256"] or fit_sha != e250["plds_fit_sha256"]:
            data_mismatches.append({"animal": a, "what": "plds_fit_sha"})
        if meta["plds_fit_path"] != e250["plds_fit_path"]:
            data_mismatches.append({"animal": a, "what": "plds_fit_path"})
        data_checked["plds_fit_files"] += 1
        for e in (e250, e50):
            for key, skey, ykey in (("fit_counts_path", "fit_counts_sha256", "fit_counts_y_sha256"),
                                    ("eval_counts_path", "eval_counts_sha256", "eval_counts_y_sha256")):
                fp = ROOT / e[key]
                if _sha_file(fp) != e[skey]:
                    data_mismatches.append({"animal": a, "what": f"{key}_sha"})
                data_checked["panel_files"] += 1
                arr = np.load(fp).astype(np.int64)
                if _sha_y(arr) != e[ykey]:
                    data_mismatches.append({"animal": a, "what": f"{key}_y_sha"})
                data_checked["panel_y_hashes"] += 1
        fit250, ev250, fit50, ev50 = _load_panels(proto, a)
        n_units = int(proto["data"]["bin250"][a]["n_units"])
        ok_blocks = (np.array_equal(fit50.reshape(440, 5, n_units).sum(axis=1), fit250)
                     and np.array_equal(ev50.reshape(280, 5, n_units).sum(axis=1), ev250))
        if not ok_blocks:
            data_mismatches.append({"animal": a, "what": "bin50_to_bin250_block_sum"})
        data_checked["block_sum_checks"] += 1
        if int(fit250.sum()) != e250["fit_counts_sum"] or int(ev250.sum()) != e250["eval_counts_sum"]:
            data_mismatches.append({"animal": a, "what": "bin250_sums"})
        if int(fit50.sum()) != e50["fit_counts_sum"] or int(ev50.sum()) != e50["eval_counts_sum"]:
            data_mismatches.append({"animal": a, "what": "bin50_sums"})
        # strong-unit recomputation
        npz = np.load(fit_path)
        C = np.asarray(npz["C"], dtype=np.float64)
        mu = fit250.mean(axis=0)
        w = (C ** 2).sum(axis=1) * mu
        sel = [int(u) for u in range(n_units) if w[u] >= float(proto["strong_unit_rule"]["threshold"])]
        s_rule = proto["strong_unit_rule"]["per_animal"][a]
        if sel != s_rule["units"]:
            data_mismatches.append({"animal": a, "what": "strong_units"})
        w_round = [round(float(w[u]), 6) for u in sel]
        if w_round != s_rule["w"]:
            data_mismatches.append({"animal": a, "what": "strong_units_w"})
        ln_round = [round(float(np.linalg.norm(C[u])), 6) for u in sel]
        if ln_round != s_rule["loading_norm"]:
            data_mismatches.append({"animal": a, "what": "strong_units_loading_norm"})
        mu_round = [round(float(mu[u]), 6) for u in sel]
        if mu_round != s_rule["mu_per_bin"]:
            data_mismatches.append({"animal": a, "what": "strong_units_mu"})
        order = sorted(sel, key=lambda u: (-float(w[u]), int(u)))
        half_a = sorted(int(u) for k, u in enumerate(order) if k % 2 == 0)
        half_b = sorted(int(u) for k, u in enumerate(order) if k % 2 == 1)
        if half_a != s_rule["split_unit"]["A"] or half_b != s_rule["split_unit"]["B"]:
            data_mismatches.append({"animal": a, "what": "split_unit"})
        data_checked["strong_unit_sets"] += 1
        panels[a] = (fit250, ev250, fit50, ev50)

    for c in cells:
        row = rows.get(c["cell_key"])
        if row is None:
            continue
        Y, Yev = _expected_Y(c, proto, panels)
        d = row["data"]
        if c["grid"] == "pred":
            if _sha_y(Y) != d["y_fit_sha256"] or _sha_y(Yev) != d["y_eval_sha256"]:
                data_mismatches.append({"cell": c["cell_key"], "what": "y_sha"})
            if int(Yev.sum()) != d["eval_sum_counts"] or int((Yev >= R.N_GRID_MAX).sum()) != d["n_obs_at_cap"]:
                data_mismatches.append({"cell": c["cell_key"], "what": "eval_stats"})
            if list(d["units"]) != list(proto["strong_unit_rule"]["per_animal"][c["animal"]]["units"]):
                data_mismatches.append({"cell": c["cell_key"], "what": "units"})
        else:
            if _sha_y(Y) != d["y_sha256"]:
                data_mismatches.append({"cell": c["cell_key"], "what": "y_sha"})
            if int(Y.sum()) != d["sum_counts"] or list(Y.shape) != d["shape"]:
                data_mismatches.append({"cell": c["cell_key"], "what": "shape_sum"})
        data_checked["cells_y_hashes"] += 1

    g_data_pass = len(data_mismatches) == 0 and len(rows) == len(cells)

    # ---------------- G-FIN ----------------
    fin_issues = []
    nonconverged = []
    hit_cap_cells = []
    near_cap = []
    rowsum_max = 0.0
    for c in cells:
        row = rows.get(c["cell_key"])
        if row is None:
            fin_issues.append({"cell": c["cell_key"], "issue": "missing"})
            continue
        f = row["fit"]
        for k in ("a_hat", "q_hat", "fit_loglik_laplace", "converged", "em_iterations", "hit_cap", "finite"):
            if k not in f:
                fin_issues.append({"cell": c["cell_key"], "issue": f"missing_fit_key_{k}"})
        z = np.asarray(f["z_hat"], dtype=np.float64)
        if not np.isfinite(z).all():
            fin_issues.append({"cell": c["cell_key"], "issue": "nonfinite_z"})
        if not f["finite"]:
            fin_issues.append({"cell": c["cell_key"], "issue": "fit_finite_false"})
        if not f["converged"]:
            nonconverged.append({
                "cell": c["cell_key"], "grid": c["grid"], "animal": c["animal"], "arm": c["arm"],
                "a_hat": f["a_hat"], "q_hat": f["q_hat"], "em_iterations": f["em_iterations"],
                "hit_cap": f["hit_cap"], "fit_loglik_laplace": f["fit_loglik_laplace"],
            })
        if f["hit_cap"]:
            hit_cap_cells.append({"cell": c["cell_key"], "arm": c["arm"], "a_hat": f["a_hat"]})
        elif abs(f["a_hat"]) >= 0.99:
            near_cap.append({"cell": c["cell_key"], "arm": c["arm"], "a_hat": f["a_hat"]})
        if c["grid"] == "pred":
            if not row["finite"]:
                fin_issues.append({"cell": c["cell_key"], "issue": "pred_finite_false"})
            rs = float(row["pmf_rowsum_max_err"])
            rowsum_max = max(rowsum_max, rs)
            if rs >= 1e-9:
                fin_issues.append({"cell": c["cell_key"], "issue": f"pmf_rowsum_err_{rs}"})
            for k, v in row["arms"].items():
                if not np.isfinite(v["mean_nll"]):
                    fin_issues.append({"cell": c["cell_key"], "issue": f"nonfinite_mean_nll_{k}"})
                if v["pred_mean_ratio"] is None or not np.isfinite(v["pred_mean_ratio"]):
                    fin_issues.append({"cell": c["cell_key"], "issue": f"nonfinite_pred_mean_ratio_{k}"})
            for k, v in row["deltas"].items():
                if not np.isfinite(v):
                    fin_issues.append({"cell": c["cell_key"], "issue": f"nonfinite_delta_{k}"})
    g_fin_pass = len(fin_issues) == 0

    # ---------------- G-REPRO ----------------
    repro_detail = []
    for key in REPRO_CELLS:
        cell = [c for c in cells if c["cell_key"] == key][0]
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "repro.json"
            code = (
                "import json, sys\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "from experiments.magi_hg_round import m8_rwplds_real as R\n"
                "cells = R.build_cells()\n"
                "cell = [c for c in cells if c['cell_key'] == sys.argv[2]][0]\n"
                "rec = R.run_pred_cell(cell) if cell['grid'] == 'pred' else R.run_fit_cell(cell)\n"
                "out = {'fit': rec['fit']}\n"
                "if cell['grid'] == 'pred':\n"
                "    out['arms_mean_nll'] = {k: rec['arms'][k]['mean_nll'] for k in rec['arms']}\n"
                "    out['deltas'] = rec['deltas']\n"
                "    out['frac_bins_better_vs_S0'] = rec['frac_bins_better_vs_S0']\n"
                "json.dump(out, open(sys.argv[3], 'w'))\n"
            )
            env = dict(os.environ)
            env.update({"PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
            t0 = time.time()
            subprocess.run([sys.executable, "-u", "-c", code, str(ROOT), key, str(out_path)],
                           check=True, env=env, capture_output=True, text=True, timeout=600)
            fresh = json.loads(out_path.read_text())
            wall = time.time() - t0
        stored = rows[key]
        fit_keys = ("a_hat", "q_hat", "fit_loglik_laplace", "em_iterations", "converged", "hit_cap", "z_hat")
        fit_ok = all(stored["fit"][k] == fresh["fit"][k] for k in fit_keys)
        pred_ok = True
        if cell["grid"] == "pred":
            pred_ok = (
                stored["arms"]["K1"]["mean_nll"] == fresh["arms_mean_nll"]["K1"]
                and stored["arms"]["S0"]["mean_nll"] == fresh["arms_mean_nll"]["S0"]
                and stored["arms"]["EWMA"]["mean_nll"] == fresh["arms_mean_nll"]["EWMA"]
                and stored["arms"]["K4-FULL"]["mean_nll"] == fresh["arms_mean_nll"]["K4-FULL"]
                and stored["deltas"] == fresh["deltas"]
                and stored["frac_bins_better_vs_S0"] == fresh["frac_bins_better_vs_S0"]
            )
        repro_detail.append({"cell": key, "fit_exact": fit_ok, "pred_exact": pred_ok,
                             "walltime_s": round(wall, 2)})
    g_repro_pass = all(r["fit_exact"] and r["pred_exact"] for r in repro_detail)

    # ---------------- G-PROTO (part 2: score re-aggregation) ----------------
    score_path = ROOT / R.SCORE_PATH
    score = json.loads(score_path.read_text())
    orig_score_rel = R.SCORE_PATH
    tmp_rel = "results/magi_hg/m8_rwplds_real_score.recheck.json"
    try:
        R.SCORE_PATH = tmp_rel
        R.aggregate()
        recheck = json.loads((ROOT / tmp_rel).read_text())
    finally:
        R.SCORE_PATH = orig_score_rel
        tmp_path = ROOT / tmp_rel
        if tmp_path.exists():
            tmp_path.unlink()
    for d in (score, recheck):
        d.pop("created_utc", None)
    score_reagg_match = bool(score == recheck)
    score_proto_ok = (score.get("protocol_sha256") == proto_sha
                      and score.get("protocol_recalculated_sha256") == proto_sha)
    score_baseline_checks = {}
    for a in proto["data"]["cohort"]:
        diff = score["tables"]["pred"][a]["baseline_max_abs_diff_CAP_vs_FREE"]
        score_baseline_checks[a] = diff
        if diff > 1e-12:
            warnings.append({"type": "pred_baseline_arm_diff", "animal": a, "max_abs_diff": diff})
        if score["tables"]["pred"][a]["F-CAP"]["main_seed0_bitwise_match"] is not True:
            warnings.append({"type": "pred_main_seed0_not_bitwise_verified", "animal": a})
    g_proto_pass = bool(proto_cell_mismatch == 0 and score_proto_ok and score_reagg_match)

    gates = {
        "G-DATA": g_data_pass,
        "G-FIN": g_fin_pass,
        "G-REPRO": g_repro_pass,
        "G-PROTO": g_proto_pass,
    }
    out = {
        "schema": "magi_hg.m8_rwplds_real.validation.v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_path": R.PROTOCOL_PATH,
        "protocol_sha256": proto_sha,
        "protocol_recalculated_unchanged": True,
        "protocol_sha256_recorded_in_cells": proto_sha,
        "protocol_sha_matches_every_cell": proto_cell_mismatch == 0,
        "scored": False,
        "promotion": "none",
        "all_gates_pass": all(gates.values()),
        "gates": gates,
        "completeness": {"cells_expected": len(cells), "cells_loaded": len(rows),
                         "cells_complete": len(rows) == len(cells)},
        "gate_detail": {
            "G-DATA": {"checked": data_checked, "mismatch_count": len(data_mismatches),
                       "mismatches": data_mismatches[:30]},
            "G-FIN": {"issue_count": len(fin_issues), "issues": fin_issues[:30],
                      "pred_pmf_rowsum_max_err": rowsum_max,
                      "nonconverged_count": len(nonconverged),
                      "nonconverged_cells": nonconverged,
                      "hit_cap_count": len(hit_cap_cells), "hit_cap_cells": hit_cap_cells,
                      "near_cap_count": len(near_cap), "near_cap_cells": near_cap},
            "G-REPRO": {"cells": repro_detail},
            "G-PROTO": {"cell_protocol_mismatch_count": proto_cell_mismatch,
                        "score_protocol_match": score_proto_ok,
                        "score_reaggregation_exact": score_reagg_match,
                        "pred_baseline_max_abs_diff_CAP_vs_FREE": score_baseline_checks},
        },
        "overall_verdict_in_score": score.get("overall_verdict"),
        "anomalies": anomalies + fin_issues[:20],
        "warnings": warnings,
    }
    (ROOT / VALIDATION_PATH).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"[validate] gates={gates} all_pass={out['all_gates_pass']} verdict={score.get('overall_verdict')}")
    return out


def main():
    validate()


if __name__ == "__main__":
    main()
