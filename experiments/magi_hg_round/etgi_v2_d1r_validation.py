#!/usr/bin/env python3
"""Independent structural, provenance, and consistency validator for ETGI v2 D1-R Phase 1."""
from __future__ import annotations

import argparse
import json
import math
import re
import time

from experiments.magi_hg_round import etgi_v2_d1r_common as R

_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_NONFINITE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:-?Infinity|NaN)(?![A-Za-z0-9_])")


def _strict_const(tok: str) -> None:
    raise ValueError(f"non-finite JSON constant: {tok}")


def _scan_json(rel_path: str) -> dict:
    p = R.ROOT / rel_path
    if not p.is_file():
        return {"path": rel_path, "ok": False, "error": "missing"}
    raw = p.read_bytes()
    text = raw.decode("utf-8")
    stripped = _STRING_RE.sub('""', text)
    nf_cnt = len(_NONFINITE_RE.findall(stripped))
    doc = json.loads(text, parse_constant=_strict_const)
    rec_fin = bool(R.all_finite_obj(doc))
    return {
        "path": rel_path,
        "ok": bool(nf_cnt == 0 and rec_fin),
        "raw_nonfinite_count": nf_cnt,
        "recursive_finite": rec_fin,
        "sha256": R.sha_file(p),
        "size_bytes": len(raw),
        "doc": doc,
    }


def validate(mode: str = "formal") -> dict:
    t0 = time.perf_counter()
    checks: dict[str, dict] = {}
    errors: list[str] = []

    def add(name: str, ok: bool, detail=None) -> None:
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            errors.append(f"check_failed:{name}")

    pre = R.check_prerequisites()
    add("v1_preserve", pre["checks"]["v1_preserve_ok"], {"n": len(R.V1_PINNED_SHA)})
    add("p0_preserve", pre["checks"]["p0_preserve_ok"], {"n": len(R.P0_FROZEN_FILE_SHA)})
    add("d1_preserve", pre["checks"]["d1_preserve_ok"], {"n": len(R.D1_FROZEN_FILE_SHA)})

    pctx = R.check_protocol()
    add("protocol_integrity", pctx["ok"], pctx.get("checks"))

    pscan = _scan_json(R.OUTPUT_PATHS["protocol_path"])
    rscan = _scan_json(R.OUTPUT_PATHS["result_path"])
    add("protocol_strict_finite", pscan["ok"], {"raw_nf": pscan.get("raw_nonfinite_count")})
    add("result_strict_finite", rscan["ok"], {"raw_nf": rscan.get("raw_nonfinite_count"), "bytes": rscan.get("size_bytes")})

    if not rscan.get("doc"):
        raise RuntimeError("D1-R result file missing or unparseable")
    res = rscan["doc"]

    add("result_schema", res.get("schema") == R.SCHEMA_RESULT)
    add("result_mode_formal", res.get("mode") == "formal")
    add("result_binds_protocol", (
        res.get("protocol_sha256") == pctx["protocol_sha256"]
        and res.get("protocol_file_sha256") == pctx["protocol_file_sha256"]
        and res.get("design_sha256") == pctx["design_sha256"]
        and res.get("plan_sha256") == pctx["plan_sha256"]
    ))
    gov = R.governance_flags()
    add("governance_flags", all(res.get(k) == v for k, v in gov.items()))

    recs = res.get("results") or []
    ids = [r.get("record_id") for r in recs]
    sec_counts = {}
    for r in recs:
        sc = r.get("section")
        sec_counts[sc] = sec_counts.get(sc, 0) + 1
    add("records_complete_unique", (
        len(recs) == R.EXPECTED_TOTAL_FITS
        and len(set(ids)) == R.EXPECTED_TOTAL_FITS
        and sec_counts == R.EXPECTED_COUNTS
        and res.get("counts") == R.EXPECTED_COUNTS
    ), {"n": len(recs), "unique": len(set(ids)), "counts": sec_counts})

    r0 = res.get("r0") or {}
    r0_recomp = bool(
        all(c.get("ok") for c in (r0.get("mpmath_mode_checks") or []))
        and all(c.get("ok") for c in (r0.get("grad_checks") or []))
        and all(c.get("ok") for c in (r0.get("grid_convergence") or []))
        and all(c.get("ok") for c in (r0.get("gauge_invariance") or []))
        and all(c.get("ok") for c in (r0.get("mc_moment_checks") or []))
        and len(r0.get("mpmath_mode_checks") or []) == 3
        and len(r0.get("grad_checks") or []) == 3
        and len(r0.get("grid_convergence") or []) == 2
        and len(r0.get("gauge_invariance") or []) == 2
        and len(r0.get("mc_moment_checks") or []) == 2
    )
    add("r0_recomputed_ok", r0_recomp and bool(r0.get("ok")), {"saved_ok": r0.get("ok")})

    # Recompute Laplace Mode cert & Grid boundary mass flags across all records
    cert_bad = 0
    bm_bad = 0
    for r in recs:
        if r.get("engine") == "laplace":
            mc = r.get("mode_cert") or {}
            if r.get("ok"):
                if not (
                    mc.get("cert_ok") is True
                    and mc.get("hess_spd_ok") is True
                    and mc.get("max_newton_dec_err") <= R.MODE_NEWTON_DEC_ERR_TOL
                    and mc.get("max_step_inf") <= R.MODE_STEP_INF_TOL
                    and mc.get("max_scaled_grad_inf") <= R.MODE_SCALED_GRAD_INF_TOL
                ):
                    cert_bad += 1
        elif r.get("engine") == "grid":
            if r.get("ok"):
                bm = r.get("max_boundary_mass")
                if bm is None or bm > R.GRID_BOUNDARY_MASS_TOL:
                    bm_bad += 1
    add("engine_certificates_consistent", cert_bad == 0 and bm_bad == 0, {"cert_bad": cert_bad, "bm_bad": bm_bad})

    recomp_gates = {
        "v1_preserve_ok": bool(pre["checks"]["v1_preserve_ok"]),
        "p0_preserve_ok": bool(pre["checks"]["p0_preserve_ok"]),
        "d1_preserve_ok": bool(pre["checks"]["d1_preserve_ok"]),
        "protocol_ok": bool(pctx["ok"]),
        "complete_all_records": bool(len(recs) == R.EXPECTED_TOTAL_FITS and len(set(ids)) == R.EXPECTED_TOTAL_FITS and sec_counts == R.EXPECTED_COUNTS),
        "r0_oracle_ok": bool(r0_recomp and r0.get("ok")),
        "numeric_all_ok": bool(all(r.get("ok") is True for r in recs)),
    }
    add("gates_match_saved", res.get("gates") == recomp_gates, {"saved": res.get("gates"), "recomputed": recomp_gates})

    pre_after = R.check_prerequisites()
    add("inputs_unchanged", pre_after["ok"] and pre_after["d1_frozen_file_sha256"] == pre["d1_frozen_file_sha256"])

    all_pass = bool(all(c["ok"] for c in checks.values()) and not errors)
    doc = R.artifact_header(R.SCHEMA_VALIDATION, pctx)
    doc.update({
        "mode": mode,
        "command": f"python -m experiments.magi_hg_round.etgi_v2_d1r_validation {mode}",
        "result_path": R.OUTPUT_PATHS["result_path"],
        "result_file_sha256": rscan["sha256"],
        "checks": checks,
        "n_checks": len(checks),
        "n_checks_passed": sum(1 for c in checks.values() if c["ok"]),
        "recomputed_gates": recomp_gates,
        "saved_gates": res.get("gates"),
        "errors": errors,
        "all_checks_pass": all_pass,
        "runtime_seconds": float(time.perf_counter() - t0),
        "all_finite": True,
    })
    doc["all_finite"] = bool(R.all_finite_obj(doc))
    R.write_json(R.VALIDATION_PATH, doc)
    print(json.dumps({
        "validation_path": R.OUTPUT_PATHS["validation_path"],
        "all_checks_pass": all_pass,
        "n_checks_passed": doc["n_checks_passed"],
        "n_checks": doc["n_checks"],
        "errors": errors,
    }, indent=1))
    return doc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("formal",))
    args = parser.parse_args()
    validate(args.mode)


if __name__ == "__main__":
    main()
