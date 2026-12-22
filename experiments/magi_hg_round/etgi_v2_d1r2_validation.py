#!/usr/bin/env python3
"""Independent structural, provenance, and consistency validator for ETGI v2 D1-R Phase 2."""
from __future__ import annotations

import argparse
import json
import re
import time

from experiments.magi_hg_round import etgi_v2_d1r2_common as R2

_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_NONFINITE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:-?Infinity|NaN)(?![A-Za-z0-9_])")


def _strict_const(tok: str) -> None:
    raise ValueError(f"non-finite JSON constant: {tok}")


def _scan_json(rel_path: str) -> dict:
    p = R2.ROOT / rel_path
    if not p.is_file():
        return {"path": rel_path, "ok": False, "error": "missing"}
    raw = p.read_bytes()
    text = raw.decode("utf-8")
    nf_cnt = len(_NONFINITE_RE.findall(_STRING_RE.sub('""', text)))
    doc = json.loads(text, parse_constant=_strict_const)
    rec_fin = bool(R2.all_finite_obj(doc))
    return {"path": rel_path, "ok": bool(nf_cnt == 0 and rec_fin), "raw_nonfinite_count": nf_cnt, "recursive_finite": rec_fin, "sha256": R2.sha_file(p), "size_bytes": len(raw), "doc": doc}


def validate(mode: str = "formal") -> dict:
    t0 = time.perf_counter()
    checks: dict[str, dict] = {}
    errors: list[str] = []

    def add(name: str, ok: bool, detail=None) -> None:
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            errors.append(f"check_failed:{name}")

    pre = R2.check_prerequisites()
    for k in ("v1_preserve_ok", "p0_preserve_ok", "d1_preserve_ok", "d1r1_preserve_ok"):
        add(k, pre["checks"][k])
    pctx = R2.check_protocol()
    add("protocol_integrity", pctx["ok"], pctx.get("checks"))
    pscan = _scan_json(R2.OUTPUT_PATHS["protocol_path"])
    rscan = _scan_json(R2.OUTPUT_PATHS["result_path"])
    add("protocol_strict_finite", pscan["ok"], {"raw_nf": pscan.get("raw_nonfinite_count")})
    add("result_strict_finite", rscan["ok"], {"raw_nf": rscan.get("raw_nonfinite_count"), "bytes": rscan.get("size_bytes")})
    res = rscan["doc"]
    add("result_schema", res.get("schema") == R2.SCHEMA_RESULT)
    add("result_mode_formal", res.get("mode") == "formal")
    add("result_binds_protocol", (
        res.get("protocol_sha256") == pctx["protocol_sha256"]
        and res.get("protocol_file_sha256") == pctx["protocol_file_sha256"]
        and res.get("design_sha256") == pctx["design_sha256"]
        and res.get("plan_sha256") == pctx["plan_sha256"]
    ))
    add("governance_flags", all(res.get(k) == v for k, v in R2.governance_flags().items()))

    recs = res.get("results") or []
    ids = [r.get("record_id") for r in recs]
    sec_counts = {}
    for r in recs:
        sec_counts[r.get("section")] = sec_counts.get(r.get("section"), 0) + 1
    add("records_complete_unique", len(recs) == R2.EXPECTED_TOTAL_FITS and len(set(ids)) == R2.EXPECTED_TOTAL_FITS and sec_counts == R2.EXPECTED_COUNTS, {"n": len(recs), "unique": len(set(ids)), "counts": sec_counts})

    r0 = res.get("r0") or {}
    r0_ok = bool(
        r0.get("ok")
        and (r0.get("nb_torch_lap1") or {}).get("ok")
        and (r0.get("nb_grid_fisher_fd") or {}).get("ok")
        and (r0.get("nb_grid_conv") or {}).get("ok")
        and (r0.get("nb_mc_moments") or {}).get("ok")
        and all(c.get("ok") for c in (r0.get("laplace2_dense_checks") or []))
        and (r0.get("d2_torch_lap1") or {}).get("ok")
        and (r0.get("d2_lap1_fd") or {}).get("ok")
        and (r0.get("d2_decoupled_is") or {}).get("ok")
        and (r0.get("d2_mc_moments") or {}).get("ok")
        and all(c.get("ok") for c in (r0.get("r5_link_autograd") or []))
        and all(c.get("ok") for c in (r0.get("r5_grid_conv") or []))
    )
    add("r0_recomputed_ok", r0_ok)

    # Ensure no hidden Fisher fallback on exact_hess_laplace
    r5_leak = sum(1 for r in recs if r.get("section") == "P2_D" and r.get("engine") == "exact_hess_laplace" and r.get("used_fisher_logdet") is True)
    add("r5_no_silent_fisher_fallback", r5_leak == 0, {"leak": r5_leak})

    concave_ok = all(r.get("ok") is True for r in recs if r.get("section") in ("P2_A", "P2_B", "P2_C"))
    recomp = {
        "v1_preserve_ok": bool(pre["checks"]["v1_preserve_ok"]),
        "p0_preserve_ok": bool(pre["checks"]["p0_preserve_ok"]),
        "d1_preserve_ok": bool(pre["checks"]["d1_preserve_ok"]),
        "d1r1_preserve_ok": bool(pre["checks"]["d1r1_preserve_ok"]),
        "protocol_ok": bool(pctx["ok"]),
        "complete_all_records": bool(len(recs) == R2.EXPECTED_TOTAL_FITS and len(set(ids)) == R2.EXPECTED_TOTAL_FITS and sec_counts == R2.EXPECTED_COUNTS),
        "r0_oracle_ok": bool(r0_ok),
        "concave_numeric_all_ok": bool(concave_ok),
    }
    add("gates_match_saved", res.get("gates") == recomp, {"saved": res.get("gates"), "recomputed": recomp})
    pre_after = R2.check_prerequisites()
    add("inputs_unchanged", pre_after["ok"])

    all_pass = bool(all(c["ok"] for c in checks.values()) and not errors)
    doc = R2.artifact_header(R2.SCHEMA_VALIDATION, pctx)
    doc.update({
        "mode": mode, "result_path": R2.OUTPUT_PATHS["result_path"], "result_file_sha256": rscan["sha256"],
        "checks": checks, "n_checks": len(checks), "n_checks_passed": sum(1 for c in checks.values() if c["ok"]),
        "recomputed_gates": recomp, "saved_gates": res.get("gates"), "errors": errors,
        "all_checks_pass": all_pass, "runtime_seconds": float(time.perf_counter() - t0), "all_finite": True,
    })
    doc["all_finite"] = bool(R2.all_finite_obj(doc))
    R2.write_json(R2.VALIDATION_PATH, doc)
    print(json.dumps({"validation_path": R2.OUTPUT_PATHS["validation_path"], "all_checks_pass": all_pass, "n_checks_passed": doc["n_checks_passed"], "n_checks": doc["n_checks"], "errors": errors}, indent=1))
    return doc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("formal",))
    validate(parser.parse_args().mode)


if __name__ == "__main__":
    main()
