"""Generate / freeze the Z-P0-C5 stable-routing protocol (frozen policy bank / continuous weighting / consensus selection).

Default mode is a dry run: builds the protocol in memory, prints its SHA-256,
and writes neither the protocol JSON nor the runner SHA pin.  Pass ``--write``
to write the protocol file byte-deterministically and patch
``PROTOCOL_SHA256`` in the C5 runner.

Usage:
    .venv/bin/python scripts/magi_hg_z_c5_freeze_protocol.py
    .venv/bin/python scripts/magi_hg_z_c5_freeze_protocol.py --write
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
DEFAULT_C2_PROTOCOL = ROOT / "results/magi_hg/z_p0_c2_mismatch_selection_v1_protocol.json"
DEFAULT_C2_RESULTS = ROOT / "results/magi_hg/z_p0_c2_mismatch_selection_v1_results.json"
DEFAULT_PREREG_DOC = ROOT / "docs/MAGI_HG_Z_P0_C5_STABLE_ROUTING.zh-CN.md"
DEFAULT_PROTOCOL = ROOT / "results/magi_hg/z_p0_c5_stable_routing_v1_protocol.json"
DEFAULT_RUNNER = ROOT / "experiments/magi_hg_round/z_p0_c5_stable_routing.py"


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except Exception:
        return str(Path(path).resolve())


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_protocol(
    store_dir: Path = DEFAULT_STORE,
    c2_protocol_path: Path = DEFAULT_C2_PROTOCOL,
    c2_results_path: Path = DEFAULT_C2_RESULTS,
    prereg_doc_path: Path = DEFAULT_PREREG_DOC,
    created_utc: str | None = None,
) -> dict:
    """Build the C5 protocol deterministically from the frozen C2 anchors."""
    store_dir = Path(store_dir)
    c2_protocol_path = Path(c2_protocol_path)
    c2_results_path = Path(c2_results_path)
    prereg_doc_path = Path(prereg_doc_path)

    c2_protocol = json.loads(c2_protocol_path.read_text(encoding="utf-8"))
    manifest_sha = _sha_file(store_dir / "manifest.json")

    per_fish_sha: dict[str, str] = {}
    manifest = json.loads((store_dir / "manifest.json").read_text(encoding="utf-8"))
    bundles = manifest.get("bundles", manifest if isinstance(manifest, dict) else {})
    if isinstance(bundles, dict):
        for fname, entry in sorted(bundles.items()):
            if isinstance(entry, dict) and "sha256" in entry:
                per_fish_sha[fname] = entry["sha256"]
    if not per_fish_sha:
        for npz in sorted(store_dir.glob("bundle_f*.npz")):
            per_fish_sha[npz.name] = _sha_file(npz)

    pinned_inputs = {
        "param_store": {
            "path": _rel(store_dir) + "/",
            "manifest_sha256": manifest_sha,
            "per_fish_bundle_sha256": per_fish_sha,
        },
        "c2_protocol": {"path": _rel(c2_protocol_path), "sha256": _sha_file(c2_protocol_path)},
        "c2_results": {"path": _rel(c2_results_path), "sha256": _sha_file(c2_results_path)},
        "prereg_doc": {"path": _rel(prereg_doc_path), "sha256": _sha_file(prereg_doc_path)},
    }

    sel = c2_protocol["model"]["selection"]

    arms = {
        "C5-A0": {
            "group": "A", "caliber": "T-Select",
            "order_source": "frozen task_order from param store (std_riccati)",
            "description": "bit-replay anchor: frozen std_riccati nested order, zero adaptation",
        },
        "C5-A1": {
            "group": "A", "caliber": "T-Select",
            "candidates": ["std_riccati", "joint_est_sync", "rotating_static"],
            "description": "frozen policy bank + prefix validation (k=24 subset, one-step MSE on obs_anc_spon[20:60)) "
            "+ conservative fallback to std_riccati if relative improvement < delta=0.005",
        },
        "C5-A2": {
            "group": "A", "caliber": "T-Select",
            "order_source": "joint_est_sync recomputed via frozen greedy_joint_est_sync_order(alpha=0.5) on store inputs",
            "description": "always joint_est_sync: isolates candidate value from validation-selection value",
        },
        "C5-B0": {
            "group": "B", "caliber": "T-Utilize",
            "description": "uniform weights w_j=1 on all 38 channels (k38 equal-weight anchor)",
        },
        "C5-B1": {
            "group": "B", "caliber": "T-Utilize",
            "weight_rule": "w_j = 1/(1 + om_j/om_med)",
            "description": "continuous mismatch downweighting, exponent 1",
        },
        "C5-B2": {
            "group": "B", "caliber": "T-Utilize",
            "weight_rule": "w_j = 1/(1 + om_j/om_med)^2",
            "description": "continuous mismatch downweighting, exponent 2 (shrinkage-strength sensitivity)",
        },
        "C5-C1": {
            "group": "C", "caliber": "T-Select",
            "description": "bootstrap-consensus order: B=50 perturbed greedy mis_full_lam1 reruns, "
            "pi_j = inclusion frequency at k=24, consensus order = pi descending, ties by channel index ascending",
        },
        "C5-C2": {
            "group": "C", "caliber": "T-Select",
            "candidates": ["consensus", "std_riccati"],
            "description": "consensus order + prefix validation against std_riccati (same mechanism as A1)",
        },
    }

    protocol = {
        "schema": "magi_hg.z_p0_c5_stable_routing.protocol.v1",
        "lane": "z_p0_c5_stable_routing",
        "scope": (
            "Preregistered Wave-4 stable active sensing on 22 Borealis v1.1 fish: "
            "decision-layer freedom reduction for sensor selection — frozen policy bank with prefix validation "
            "and conservative fallback (A), continuous observation weighting R_eff,jj = R_jj/w_j (B, T-Utilize caliber), "
            "bootstrap-consensus selection (C) — against frozen std_riccati anchor, zero-refit on the serialized "
            "param store, scored=false. Selection stability and task risk evaluated as co-primary readouts; "
            "acquire-limited (T-Select) and utilize-limited (T-Utilize) calibers strictly separated."
        ),
        "blind_6": False,
        "nl3": False,
        "promotion": "none",
        "scored": False,
        "retrospective": True,
        "prospective_specificity": None,
        "parents": {
            "z_p0_c2_mismatch_selection_protocol": {
                "path": _rel(c2_protocol_path),
                "sha256": _sha_file(c2_protocol_path),
            },
            "z_p0_c2_mismatch_selection_results": {
                "path": _rel(c2_results_path),
                "sha256": _sha_file(c2_results_path),
            },
            "z_p0_c5_prereg": {
                "path": _rel(prereg_doc_path),
                "sha256": _sha_file(prereg_doc_path),
            },
            "c2_param_store_manifest": {
                "path": _rel(store_dir / "manifest.json"),
                "sha256": manifest_sha,
            },
        },
        "data": dict(c2_protocol.get("data", {})),
        "fish": list(c2_protocol["fish"]),
        "panel": c2_protocol["panel"],
        "clock": c2_protocol["clock"],
        "slices": c2_protocol["slices"],
        "backbone": "B1_a3_prefix_diag_r",
        "arms": arms,
        "arm_order": ["C5-A0", "C5-A1", "C5-A2", "C5-B0", "C5-B1", "C5-B2", "C5-C1", "C5-C2"],
        "model": dict(c2_protocol["model"]),
        "c5": {
            "k_grid": [16, 24, 32, 38],
            "guardrail_k_grid": [24, 38],
            "backbone": "B1_a3_prefix_diag_r",
            "validation_window_s": [20, 60],
            "validation_k": 24,
            "fallback_delta_rel": 0.005,
            "bootstrap_B": 50,
            "bootstrap_perturb": "om_diag_pos_j * (1+u), u ~ U(-0.01, 0.01) iid per channel",
            "bootstrap_seed_base": 20261401,
            "bootstrap_seed_derivation": "np.random.default_rng([20261401, f_idx, slice_idx])",
            "consensus_pi_k": 24,
            "consensus_greedy": "greedy_mismatch_nested_order(mode='mis_full', lambda_m=1.0, lambda_f=0.0, omega_psd from store, perturbed diagonal)",
            "rotating_static_seed_derivation": "np.random.default_rng([20261301+1000, f_idx, 1, 24]); first block of rng.choice(38, 24, replace=False) in draw order, remaining channels ascending",
            "joint_est_sync_alpha": float(sel["joint_est_sync_alpha"]),
            "dropout_p": float(sel["dropout_p"]),
            "dropout_seeds": list(sel["dropout_seeds"]),
            "random_seed_0": int(sel["random_seeds"][0]),
            "weight_source": "store derived__{slice}__B1_a3_prefix_diag_r__om_diag_pos, om_med = 38-channel median",
        },
        "evaluation": {
            "no_p_values": False,
            "no_promotion": True,
            "execution_context": "process_pool_or_single_process",
            "h0_invariant": (
                "execution-context invariance: sequential in-process re-evaluation of all 22 fish must be "
                "bit-identical (max_abs_err==0.0) to the parallel archived rows; cross-wave comparison of "
                "C5-A0 vs C2 run2 std_riccati is descriptive-only (max_abs_delta distribution, no pass/fail gate)"
            ),
            "caliber_separation": "T-Select arms (A,C) evaluated on k grid; T-Utilize arms (B) evaluated at full 38-channel single point with k_eff = sum(w_j) reported; no cross-caliber strict superiority claims",
            "crn": "shared perturbation stream across policies within fish/slice (common random numbers)",
        },
        "artifacts": {
            "protocol": "results/magi_hg/z_p0_c5_stable_routing_v1_protocol.json",
            "results": "results/magi_hg/z_p0_c5_stable_routing_v1_results.json",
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
    ap.add_argument("--c2-protocol", type=Path, default=DEFAULT_C2_PROTOCOL)
    ap.add_argument("--c2-results", type=Path, default=DEFAULT_C2_RESULTS)
    ap.add_argument("--prereg-doc", type=Path, default=DEFAULT_PREREG_DOC)
    ap.add_argument("--protocol-out", type=Path, default=DEFAULT_PROTOCOL)
    ap.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    ap.add_argument("--created-utc", default=None)
    ap.add_argument("--write", action="store_true", help="write protocol JSON and patch runner PROTOCOL_SHA256")
    args = ap.parse_args()

    protocol = build_protocol(
        store_dir=args.store,
        c2_protocol_path=args.c2_protocol,
        c2_results_path=args.c2_results,
        prereg_doc_path=args.prereg_doc,
        created_utc=args.created_utc,
    )
    payload = json.dumps(protocol, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"[Z-P0-C5-freeze] protocol sha256 = {digest}")
    if not args.write:
        print("[Z-P0-C5-freeze] dry run: nothing written")
        return
    if args.protocol_out.exists():
        raise FileExistsError(f"protocol already exists (frozen artifacts are immutable): {args.protocol_out}")
    args.protocol_out.write_text(payload, encoding="utf-8")
    _patch_runner_sha(args.runner, digest)
    print(f"[Z-P0-C5-freeze] wrote {args.protocol_out}; patched {args.runner}")


if __name__ == "__main__":
    main()
