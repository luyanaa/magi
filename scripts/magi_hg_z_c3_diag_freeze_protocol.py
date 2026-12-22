"""Generate / freeze the Z-P0-C3-Diagnostic protocol (fixed-scale vs decoupled-scale ablation).

Default mode is a dry run: builds the protocol in memory, prints its SHA-256,
and writes neither the protocol JSON nor the runner SHA pin.  Pass ``--write``
to write the protocol file byte-deterministically and patch
``PROTOCOL_SHA256`` in the diagnostic runner.

Usage:
    .venv/bin/python scripts/magi_hg_z_c3_diag_freeze_protocol.py
    .venv/bin/python scripts/magi_hg_z_c3_diag_freeze_protocol.py --write
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORE = ROOT / "results/magi_hg/z_p0_c2_param_store_v1"
DEFAULT_C3_PROTOCOL = ROOT / "results/magi_hg/z_p0_c3_unified_prob_v1_protocol.json"
DEFAULT_C3_RESULTS = ROOT / "results/magi_hg/z_p0_c3_unified_prob_v1_results.json"
DEFAULT_PREREG_DOC = ROOT / "docs/MAGI_HG_Z_P0_C3_DIAGNOSTIC.zh-CN.md"
DEFAULT_PROTOCOL = ROOT / "results/magi_hg/z_p0_c3_diag_scale_v1_protocol.json"
DEFAULT_RUNNER = ROOT / "experiments/magi_hg_round/z_p0_c3_diag_scale.py"


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except Exception:
        return str(Path(path).resolve())


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_protocol(
    store_dir: Path = DEFAULT_STORE,
    c3_protocol_path: Path = DEFAULT_C3_PROTOCOL,
    c3_results_path: Path = DEFAULT_C3_RESULTS,
    prereg_doc_path: Path = DEFAULT_PREREG_DOC,
    created_utc: str | None = None,
) -> dict:
    """Build the diagnostic protocol deterministically from the frozen C3 anchors."""
    store_dir = Path(store_dir)
    c3_protocol_path = Path(c3_protocol_path)
    c3_results_path = Path(c3_results_path)
    prereg_doc_path = Path(prereg_doc_path)

    c3_protocol = json.loads(c3_protocol_path.read_text(encoding="utf-8"))
    c3_pin = c3_protocol["pinned_inputs"]
    store_pin = c3_pin["param_store"]

    manifest_sha = _sha_file(store_dir / "manifest.json")
    if store_pin.get("manifest_sha256") and manifest_sha != store_pin["manifest_sha256"]:
        raise ValueError("param store manifest differs from frozen C3 protocol pin")

    param_store = {
        "path": _rel(store_dir) + "/",
        "manifest_sha256": manifest_sha,
        "c2_protocol_sha256": store_pin.get("c2_protocol_sha256"),
        "bitvalidation_verdict": store_pin.get("bitvalidation_verdict"),
        "per_fish_bundle_sha256": store_pin.get("per_fish_bundle_sha256"),
    }

    pinned_inputs = {
        "param_store": param_store,
        "c1_results": {
            "path": c3_pin.get("c1_results_path"),
            "sha256": c3_pin.get("c1_results_sha256"),
        },
        "t5_results": {
            "path": c3_pin.get("t5_results_path"),
            "sha256": c3_pin.get("t5_results_sha256"),
        },
        "c3_protocol": {"path": _rel(c3_protocol_path), "sha256": _sha_file(c3_protocol_path)},
        "c3_results": {"path": _rel(c3_results_path), "sha256": _sha_file(c3_results_path)},
        "prereg_doc": {"path": _rel(prereg_doc_path), "sha256": _sha_file(prereg_doc_path)},
        "t5_params_pinned": c3_pin["t5_params_pinned"],
    }

    arms = {
        "CD-0": {
            "scale_mode": "coupled",
            "description": "original T5-VB shared scale g scaling both Q and R; must bit-reproduce C3-2 (raw column) and C3-3 (r_a3 column)",
        },
        "CD-1": {
            "scale_mode": "fixed",
            "description": "fixed global scale g=1 pinned: every s_hat usage in path scoring/predictive distribution replaced by 1.0",
        },
        "CD-2": {
            "scale_mode": "decoupled",
            "description": "decoupled scale: g scales only latent (posterior-state + process-noise) covariance; probe observation R/lambda unscaled",
        },
    }
    columns = {
        "raw": {
            "r_source": "raw_r_d1",
            "r_matrix": "r_d1 * I (C3-2 observation calibration)",
            "c3_anchor_arm": "C3-2",
        },
        "r_a3": {
            "r_source": "a3_frozen",
            "r_matrix": "frozen r_a3 from param store (C3-3 observation calibration)",
            "c3_anchor_arm": "C3-3",
        },
    }

    protocol = {
        "schema": "magi_hg.z_p0_c3_diag_scale.protocol.v1",
        "lane": "z_p0_c3_diag_scale",
        "scope": (
            "Preregistered Wave-4 mechanism-diagnostic counterfactual ablation on 22 Borealis v1.1 fish: "
            "T5 global-scale coupling fixed (g=1) vs decoupled (g scales Q only, R/lambda unscaled) "
            "against CD-0 (original) under raw r_d1 and frozen r_a3 observation calibrations, "
            "2 slices x k grid, zero-refit, scored=false."
        ),
        "blind_6": False,
        "nl3": False,
        "promotion": "none",
        "scored": False,
        "retrospective": True,
        "prospective_specificity": None,
        "parents": {
            "z_p0_c3_unified_prob_protocol": {
                "path": _rel(c3_protocol_path),
                "sha256": _sha_file(c3_protocol_path),
            },
            "z_p0_c3_unified_prob_results": {
                "path": _rel(c3_results_path),
                "sha256": _sha_file(c3_results_path),
            },
            "z_p0_c3_diag_prereg": {
                "path": _rel(prereg_doc_path),
                "sha256": _sha_file(prereg_doc_path),
            },
            "c3_param_store_manifest": {
                "path": _rel(store_dir / "manifest.json"),
                "sha256": manifest_sha,
            },
        },
        "data": dict(c3_protocol.get("data", {})),
        "fish": list(c3_protocol["fish"]),
        "panel": c3_protocol["panel"],
        "clock": c3_protocol["clock"],
        "slices": c3_protocol["slices"],
        "columns": columns,
        "column_order": ["raw", "r_a3"],
        "arms": arms,
        "arm_order": ["CD-0", "CD-1", "CD-2"],
        "model": c3_protocol["model"],
        "identifiability": {
            "scale_layers": c3_protocol.get("identifiability", {}).get("scale_layers", []),
            "scale_mode_definitions": {
                "coupled": "C_path = s_hat * (C_state + C_Q + diag(R/lam))",
                "fixed": "C_path = C_state + C_Q + diag(R/lam)",
                "decoupled": "C_path = s_hat * (C_state + C_Q) + diag(R/lam)",
            },
            "filter_semantics": "CD-0 (coupled) and CD-2 (decoupled) share one frozen C3 T5-VB filter path (m, P_bar, lambda) per fish/slice/column/k; CD-1 (fixed) runs an independent InvGamma-frozen filter (a_curr=b_curr=a0, tau_s=1, VB iterates lambda only) and therefore has its own m/P/lambda sequence; scoring uses s_hat=1 for CD-1",
        },
        "pinned_inputs": pinned_inputs,
        "evaluation": {
            "no_p_values": False,
            "no_promotion": True,
            "execution_context": "process_pool_or_single_process",
            "h0_invariant": "CD-0 raw column must bit-reproduce C3-2 archive and CD-0 r_a3 column must bit-reproduce C3-3 archive per fish/slice/k/metric (max_abs_err==0.0); deviation blocks downstream contrasts",
            "generation_metrics_k": 38,
            "path_scoring_clock": "identical to C3: guardrail k in eval_guardrails_k; origins from target_spontaneous_s with path_horizon_s and origin_stride_s",
            "crn_seed_derivation": "path_mc_seed_t5 + 1000*f_idx + b_budget + 600; per-origin np.random.default_rng([mc_seed, o_i, 5]); each scale mode redraws identical gamma_mc, gamma_es, chi0, chi1 from a fresh generator",
            "four_way_decomposition": {
                "components": [
                    "spon_nll_decomp_pred_mean_bias",
                    "spon_nll_decomp_post_state_cov",
                    "spon_nll_decomp_process_noise",
                    "spon_nll_decomp_probe_obs_noise",
                ],
                "accounting": "responsibility-weighted exact split of T5 mixture log-likelihood; residual term -> pred_mean_bias; covariance log-volume split across state/process/obs via trace shares tr(C_s C_ref^-1) normalized to 1; mixture entropy/normalisation offset (H(pi)-log B) split equally; total NLL unchanged",
                "conservation": "sum of four components equals spon_nll_decomp_total == spon_joint_nll within floating tolerance",
            },
        },
        "artifacts": {
            "protocol": "results/magi_hg/z_p0_c3_diag_scale_v1_protocol.json",
            "results": "results/magi_hg/z_p0_c3_diag_scale_v1_results.json",
        },
        "created_utc": created_utc or datetime.now(timezone.utc).isoformat(),
    }
    return protocol


def _patch_runner_sha(runner_path: Path, new_sha: str) -> None:
    src = Path(runner_path).read_text(encoding="utf-8")
    new_src, n_sub = re.subn(
        r'PROTOCOL_SHA256 = (?:"[0-9a-f]{64}"|"__PENDING_FREEZE__")',
        f'PROTOCOL_SHA256 = "{new_sha}"',
        src,
        count=1,
    )
    if n_sub != 1:
        raise ValueError(f"PROTOCOL_SHA256 substitution count {n_sub} != 1 in {runner_path}")
    Path(runner_path).write_text(new_src, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE)
    ap.add_argument("--c3-protocol", type=Path, default=DEFAULT_C3_PROTOCOL)
    ap.add_argument("--c3-results", type=Path, default=DEFAULT_C3_RESULTS)
    ap.add_argument("--prereg-doc", type=Path, default=DEFAULT_PREREG_DOC)
    ap.add_argument("--protocol-out", type=Path, default=DEFAULT_PROTOCOL)
    ap.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    ap.add_argument("--created-utc", default=None)
    ap.add_argument("--write", action="store_true", help="write protocol JSON and patch runner PROTOCOL_SHA256")
    args = ap.parse_args()

    protocol = build_protocol(
        store_dir=args.store,
        c3_protocol_path=args.c3_protocol,
        c3_results_path=args.c3_results,
        prereg_doc_path=args.prereg_doc,
        created_utc=args.created_utc,
    )
    text = json.dumps(protocol, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    sha = _sha_text(text)
    if args.write:
        Path(args.protocol_out).write_text(text, encoding="utf-8")
        _patch_runner_sha(Path(args.runner), sha)
        print(f"protocol written: {_rel(args.protocol_out)}")
        print(f"runner PROTOCOL_SHA256 updated: {_rel(args.runner)}")
        print(f"protocol sha256: {sha}")
    else:
        print(f"protocol sha256: {sha}")
        print(f"[dry-run] protocol not written: {_rel(args.protocol_out)} (pass --write to freeze)")


if __name__ == "__main__":
    main()
