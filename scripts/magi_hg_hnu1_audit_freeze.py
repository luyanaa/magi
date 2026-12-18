"""Freeze the HNU1-R-Audit protocol (gate definitions, perm scale, G3 downsample scope, seeds, pins).

Deterministic: builds results/magi_hg/hnu1_r_audit_v1_protocol.json, prints its SHA-256,
and patches PROTOCOL_SHA256 inside experiments/magi_hg_round/hnu1_r_audit.py.

Usage:
    .venv/bin/python scripts/magi_hg_hnu1_audit_freeze.py
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import hnu1_r_audit_model as model

PROTOCOL_PATH = ROOT / "results/magi_hg/hnu1_r_audit_v1_protocol.json"
RUNNER_PATH = ROOT / "experiments/magi_hg_round/hnu1_r_audit.py"


def _sha256_bytes(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def build_protocol() -> dict:
    hnu1_raw = (ROOT / model.HNU1_PROTOCOL_REL).read_bytes()
    hnu1_sha = _sha256_bytes(hnu1_raw)
    if hnu1_sha != model.HNU1_PROTOCOL_SHA256:
        raise ValueError(f"HNU1-R protocol SHA mismatch: {hnu1_sha} != {model.HNU1_PROTOCOL_SHA256}")
    hnu1_protocol = json.loads(hnu1_raw.decode("utf-8"))

    manifest_raw = (ROOT / model.HNU1_MANIFEST_REL).read_bytes()
    manifest_sha = _sha256_bytes(manifest_raw)
    pinned_manifest_sha = hnu1_protocol["parents"]["hnu1_r_manifest"]["sha256"]
    if manifest_sha != pinned_manifest_sha:
        raise ValueError(f"HNU1-R manifest SHA mismatch vs frozen HNU1-R protocol: {manifest_sha} != {pinned_manifest_sha}")

    spec_raw = (ROOT / model.AUDIT_SPEC_REL).read_bytes()
    spec_sha = _sha256_bytes(spec_raw)

    g1_cfg = {
        **model.DEFAULT_G1_CONFIG,
        "g1c": {
            "status": "FINAL",
            "note": "literature anchor finalized by parent agent 2026-12-16; side evidence only, not used for gate decision.",
            "literature_anchor": dict(model.G1C_LITERATURE_ANCHOR),
        },
        "gate_rule": "pass if G1a trend supported OR G1b adjacency supported; else undetermined (never violation).",
    }
    g2_cfg = {
        **model.DEFAULT_G2_CONFIG,
        "gate_rule": "pass if no leakage and window/index arithmetic correct; flag localizes any failed subgate.",
    }
    g3_cfg = {
        **model.DEFAULT_G3_CONFIG,
        "gate_rule": (
            "flag if max single-donor LOO influence share > 0.20 (G3a), or quality-vs-influence |rho| > 0.40 with "
            "permutation p < 0.05 (G3b), or Frobenius distance-vs-nll rho > 0.40 with one-sided permutation p < 0.05 (G3c); "
            "undetermined if fewer than min_subjects completed unseen primary subjects."
        ),
    }
    g4_cfg = {
        **model.DEFAULT_G4_CONFIG,
        "gate_rule": (
            "pass if all 30 subjects x 10 sessions cache integrity + manifest alignment verified, no flagged alignment "
            "session, and static dummy-TR/tSNR review clean; flag lists problem sessions/issues; undetermined if cache incomplete."
        ),
    }
    return {
        "schema": "magi_hg.hnu1_r_audit.protocol.v1",
        "lane": "hnu1_r_audit_session_order_donor_dependence_extraction_fidelity",
        "scope": (
            "Preregistered offline audit of frozen HNU1-R scorer/extractor: G1 session-order indirect evidence "
            "(G1a QC trend, G1b AR(1) adjacency structure, G1c literature anchor PENDING), G2 causal-split static "
            "review + synthetic replay (G2a LOO-session exclusion, G2b K=1 prefix causality, G2c local window index "
            "arithmetic, G2d CRN seed structure), G3 donor-dependence replay (pre-registered downsampled single cell "
            "K=4, B=120s, H1_student_t_cv, corr_swap only), G4 extraction fidelity (cache integrity, dice/coverage "
            "stability, dummy-TR/tSNR static review). Audit-only: scored=false, promotion=none."
        ),
        "scored": False,
        "retrospective": True,
        "promotion": "none",
        "parents": {
            "hnu1_r_protocol": {
                "path": model.HNU1_PROTOCOL_REL,
                "sha256": hnu1_sha,
            },
            "hnu1_r_manifest": {
                "path": model.HNU1_MANIFEST_REL,
                "sha256": manifest_sha,
            },
            "audit_spec": {
                "path": model.AUDIT_SPEC_REL,
                "sha256": spec_sha,
            },
        },
        "pinned_hnu1_r_protocol_sha256": hnu1_sha,
        "cohort": {
            "n_subjects_total": 30,
            "g1_g4_subjects": "all 30 manifest subjects (26 unseen primary + 4 dev excluded from primary)",
            "g3_subjects": "completed unseen primary subjects only (LOO donor pool)",
            "sessions": list(hnu1_protocol["cohort"]["history_sessions_ordered"])
            + list(hnu1_protocol["cohort"]["target_sessions"]),
        },
        "permutation": {
            "n_perm": model.PERM_N,
            "g1a_seed": model.G1A_SEED,
            "g1b_seed": model.G1B_SEED,
            "g3_seed": model.G3_PERM_SEED,
            "g1a_scheme": "within-subject independent session-label permutation (rng.permuted along session axis)",
            "g1b_scheme": "within-subject independent session-label permutation of AR(1) correlation matrices",
            "g3_scheme": "donor-label permutation for G3b; within-receiver donor permutation for G3c",
        },
        "G3_downsampled_scope": {
            "family": model.DEFAULT_G3_CONFIG["family"],
            "base_cov": model.DEFAULT_G3_CONFIG["base_cov"],
            "k_hist": model.DEFAULT_G3_CONFIG["k_hist"],
            "budget_s": model.DEFAULT_G3_CONFIG["budget_s"],
            "origins": list(hnu1_protocol["design"]["shared_eval_origins"]),
            "target_sessions": list(hnu1_protocol["cohort"]["target_sessions"]),
            "rationale": "Full grid replay exceeds 2h CPU budget; single pre-registered reference cell captures donor dependence.",
        },
        "gates": {
            "G1": g1_cfg,
            "G2": g2_cfg,
            "G3": g3_cfg,
            "G4": g4_cfg,
        },
        "runtime_budget_cpu_hours_max": 2,
        "artifacts": {
            "results": "results/magi_hg/hnu1_r_audit_v1_results.json",
        },
    }


def render_protocol(protocol: dict) -> str:
    return json.dumps(protocol, ensure_ascii=False, indent=2) + "\n"


def freeze(protocol_path: Path = PROTOCOL_PATH, runner_path: Path = RUNNER_PATH) -> dict:
    protocol = build_protocol()
    text = render_protocol(protocol)
    protocol_path.parent.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(text, encoding="utf-8")
    new_sha = _sha256_bytes(text.encode("utf-8"))

    runner_src = runner_path.read_text(encoding="utf-8")
    pattern = r'PROTOCOL_SHA256 = "(?:__PENDING_FREEZE__|[0-9a-f]{64})"'
    new_src, n_sub = re.subn(pattern, f'PROTOCOL_SHA256 = "{new_sha}"', runner_src)
    if n_sub != 1:
        raise ValueError(f"PROTOCOL_SHA256 substitution count {n_sub} != 1 in {runner_path.name}")
    runner_path.write_text(new_src, encoding="utf-8")
    return {
        "protocol_path": str(protocol_path),
        "protocol_sha256": new_sha,
        "runner_path": str(runner_path),
    }


def main() -> None:
    info = freeze()
    print(f"audit protocol: {info['protocol_path']}")
    print(f"audit protocol sha256: {info['protocol_sha256']}")
    print(f"runner PROTOCOL_SHA256 updated: {info['runner_path']}")


if __name__ == "__main__":
    main()
