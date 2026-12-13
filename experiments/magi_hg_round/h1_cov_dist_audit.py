"""Offline auditor for H1-Cov-Dist results against pinned receipts, matrices, and numerical invariants."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/magi_hg"
PROTOCOL = DATA / "h1_cov_dist_v1_protocol.json"
LOCK = DATA / "h1_cov_dist_v1_execution_lock.json"
PRIOR_RESULTS = DATA / "h1_cov_v1_results.json"
RESULTS = DATA / "h1_cov_dist_v1_results.json"
AUDIT = DATA / "h1_cov_dist_v1_audit.json"


def run_audit() -> dict:
    protocol = json.loads(PROTOCOL.read_bytes())
    lock = json.loads(LOCK.read_bytes())
    prior = json.loads(PRIOR_RESULTS.read_bytes())
    res = json.loads(RESULTS.read_bytes())

    assert res["protocol_sha256"] == sha256(PROTOCOL.read_bytes()).hexdigest()
    assert res["lock_sha256"] == sha256(LOCK.read_bytes()).hexdigest()
    assert protocol["scored"] is False and protocol["promotion"] == "none"

    # 1. Verify all 40 GET SHA-256s match h1_cov_v1_results.json
    prior_gets = {r["key"]: r["sha256"] for r in prior["receipts"] if r.get("method") == "GET"}
    curr_gets = {r["key"]: r["sha256"] for r in res["receipts"] if r.get("method") == "GET"}
    assert len(curr_gets) == 40
    assert curr_gets == prior_gets, "GET receipt SHA-256 mismatch vs frozen H1-Cov archive"

    # 2. Verify all 20 matrix SHA-256s match pinned lock
    assert {k: v["digest"] for k, v in res["matrices"].items()} == lock["matrix_sha256"]

    # 3. Verify dense 400x400 Cholesky cross-check errors <= 1e-9
    max_gauss_diff = max(r["dense_audit_max_abs_diff"]["gauss"] for r in res["day_rows"])
    max_t_diff = max(r["dense_audit_max_abs_diff"]["student_t"] for r in res["day_rows"])
    assert max_gauss_diff <= 1e-9 and max_t_diff <= 1e-9

    # 4. Verify complete 12-day grid & symmetric calibration (no swap-specific params)
    assert len(res["day_rows"]) == 12
    for subj in protocol["subjects"]:
        assert set(res["calibration"][subj].keys()) == {"local", "corr_own"}

    audit_obj = {
        "schema": "magi_hg.h1_cov_dist.audit.v1",
        "results_sha256": sha256(RESULTS.read_bytes()).hexdigest(),
        "verified_40_get_receipts_match_h1_cov": True,
        "verified_20_matrix_digests": True,
        "verified_complete_12_target_days": True,
        "verified_symmetric_calibration_local_corr_own_only": True,
        "max_dense_nll_diff_gauss": float(max_gauss_diff),
        "max_dense_nll_diff_student_t": float(max_t_diff),
        "scored": False,
        "promotion": "none",
    }
    AUDIT.write_text(json.dumps(audit_obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return audit_obj


if __name__ == "__main__":
    print(json.dumps(run_audit(), ensure_ascii=False, allow_nan=False, indent=2))
