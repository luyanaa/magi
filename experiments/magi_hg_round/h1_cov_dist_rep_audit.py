"""Offline auditor for H1-Cov-Dist-Rep + H1-Cov-QC against H1-Cov-R receipts, matrices, and numerical parity."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/magi_hg"
PROTOCOL = DATA / "h1_cov_dist_rep_v1_protocol.json"
LOCK = DATA / "h1_cov_dist_rep_v1_execution_lock.json"
RUNNER = Path(__file__).parent / "h1_cov_dist_rep.py"
PRIOR_R_RESULTS = DATA / "h1_cov_r_v1_results.json"
RESULTS = DATA / "h1_cov_dist_rep_v1_results.json"
AUDIT = DATA / "h1_cov_dist_rep_v1_audit.json"


def run_audit() -> dict:
    protocol_raw = PROTOCOL.read_bytes()
    lock_raw = LOCK.read_bytes()
    runner_raw = RUNNER.read_bytes()
    auditor_raw = Path(__file__).read_bytes()
    results_raw = RESULTS.read_bytes()

    protocol = json.loads(protocol_raw)
    lock = json.loads(lock_raw)
    prior_r = json.loads(PRIOR_R_RESULTS.read_bytes())
    res = json.loads(results_raw)

    assert res["status"] == "complete"
    assert res["scored"] is False and res["promotion"] == "none" and res["retrospective"] is True
    assert res["protocol_sha256"] == sha256(protocol_raw).hexdigest()
    assert res["execution_lock_sha256"] == sha256(lock_raw).hexdigest()
    assert lock["sha256"]["results/magi_hg/h1_cov_dist_rep_v1_protocol.json"] == res["protocol_sha256"]
    assert lock["sha256"]["experiments/magi_hg_round/h1_cov_dist_rep.py"] == sha256(runner_raw).hexdigest()
    assert lock["sha256"]["experiments/magi_hg_round/h1_cov_dist_rep_audit.py"] == sha256(auditor_raw).hexdigest()

    # 1. Verify all 140 GET receipts match h1_cov_r_v1_results.json
    prior_gets = {r["key"]: r["sha256"] for r in prior_r["receipts"] if r.get("method") == "GET"}
    curr_gets = {r["key"]: r["sha256"] for r in res["receipts"] if r.get("method") == "GET"}
    assert len(curr_gets) == 140
    assert curr_gets == prior_gets, "GET receipt SHA-256 mismatch vs H1-Cov-R archive"
    assert int(res["body_bytes"]) == int(lock["total_bytes"]) == 10766088085

    # 2. Verify all 70 matrix SHA-256 digests match lock and H1-Cov-R
    curr_digests = {k: v["digest"] for k, v in res["scan_meta"].items()}
    prior_digests = {k: v["digest"] for k, v in prior_r["scan_meta"].items()}
    assert len(curr_digests) == 70
    assert curr_digests == lock["matrix_sha256"]
    assert curr_digests == prior_digests

    # 3. Verify symmetric calibration keys only {"local", "corr_own"} + alpha_q90 parity vs H1-Cov-R
    max_alpha_q90_diff = 0.0
    for subj in protocol["subjects"]:
        assert set(res["calibration"][subj].keys()) == {"local", "corr_own"}
        for base in ("local", "corr_own"):
            diff = abs(
                res["calibration"][subj][base]["gauss_cal_q90"]["alpha_q90"]
                - prior_r["calibration"][subj]["alpha_q90"][base]
            )
            max_alpha_q90_diff = max(max_alpha_q90_diff, diff)
    assert max_alpha_q90_diff <= 1e-11, f"alpha_q90 parity exceeded 1e-11: {max_alpha_q90_diff}"

    # 4. Verify exact 42-day x 6-metric numerical parity vs H1-Cov-R on gauss_raw and gauss_cal_q90
    assert len(res["days"]) == 42
    r_days = {(d["subject"], d["target"]): d for d in prior_r["days"]}
    parity_map = (
        ("local__gauss_raw", "local"),
        ("corr_own__gauss_raw", "corr_own"),
        ("corr_swap__gauss_raw", "corr_swap"),
        ("local__gauss_cal_q90", "local_cal_q90"),
        ("corr_own__gauss_cal_q90", "corr_own_cal_q90"),
        ("corr_swap__gauss_cal_q90", "corr_swap_cal_q90"),
    )
    max_score_parity_diff = 0.0
    for d_row in res["days"]:
        r_row = r_days[(d_row["subject"], d_row["session"])]
        for new_arm, old_arm in parity_map:
            for m in protocol["metrics"]:
                diff = abs(float(d_row["scores"][new_arm][m]) - float(r_row["scores"][old_arm][m]))
                max_score_parity_diff = max(max_score_parity_diff, diff)
    assert max_score_parity_diff <= 1e-11, f"score parity vs H1-Cov-R exceeded 1e-11: {max_score_parity_diff}"

    # 5. Dense 400x400 Cholesky errors <= 1e-9 and finite JSON
    max_dense = {
        k: float(max(d["dense_audit_max_abs_diff"][k] for d in res["days"]))
        for k in ("gauss", "dir_spec_wide", "student_t")
    }
    assert all(v <= 1e-9 for v in max_dense.values())
    assert int(res["summary"]["qc_audit"]["qc1_low_motion_strata"]["all_windows"]["n_windows"]) == 336
    json.dumps(res, allow_nan=False)

    audit_obj = {
        "schema": "magi_hg.h1_cov_dist_rep.audit.v1",
        "results_sha256": sha256(results_raw).hexdigest(),
        "verified_140_get_receipts_match_h1_cov_r": True,
        "verified_70_matrix_digests_match_h1_cov_r": True,
        "verified_complete_42_target_days": True,
        "verified_336_windows": True,
        "verified_symmetric_calibration_local_corr_own_only": True,
        "max_alpha_q90_diff_vs_h1_cov_r": float(max_alpha_q90_diff),
        "max_42day_6metric_parity_diff_vs_h1_cov_r": float(max_score_parity_diff),
        "max_dense_nll_diff": max_dense,
        "scored": False,
        "promotion": "none",
    }
    AUDIT.write_text(json.dumps(audit_obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return audit_obj


if __name__ == "__main__":
    print(json.dumps(run_audit(), ensure_ascii=False, allow_nan=False, indent=2))