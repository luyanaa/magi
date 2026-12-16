"""Generate / freeze the Z-External-E2 timeshift validation protocol.

Default mode is a dry run: builds the protocol in memory, prints its SHA-256,
and writes neither the protocol JSON nor the runner SHA pin.  Pass ``--write``
to write the protocol file byte-deterministically and patch
``PROTOCOL_SHA256`` in the E2 runner.

The protocol embeds the C5 protocol's c5/model/slices/clock sections verbatim so
the frozen derive/eval machinery consumes it unmodified; the tail clock lives in
the E2 model file as constants mirrored from the frozen prereg.

Usage:
    .venv/bin/python scripts/magi_hg_z_external_e2_freeze_protocol.py
    .venv/bin/python scripts/magi_hg_z_external_e2_freeze_protocol.py --write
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
DEFAULT_C5_PROTOCOL = ROOT / "results/magi_hg/z_p0_c5_stable_routing_v1_protocol.json"
DEFAULT_C5_RESULTS = ROOT / "results/magi_hg/z_p0_c5_stable_routing_v1_results.json"
DEFAULT_ZMAP_PROTOCOL = ROOT / "results/magi_hg/zmap_v1_protocol.json"
DEFAULT_PREREG_DOC = ROOT / "docs/MAGI_HG_Z_EXTERNAL_E2_TIMESHIFT.zh-CN.md"
DEFAULT_PROTOCOL = ROOT / "results/magi_hg/z_external_e2_timeshift_v1_protocol.json"
DEFAULT_RUNNER = ROOT / "experiments/magi_hg_round/z_external_e2_timeshift.py"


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
    c5_protocol_path: Path = DEFAULT_C5_PROTOCOL,
    c5_results_path: Path = DEFAULT_C5_RESULTS,
    zmap_protocol_path: Path = DEFAULT_ZMAP_PROTOCOL,
    prereg_doc_path: Path = DEFAULT_PREREG_DOC,
    created_utc: str | None = None,
) -> dict:
    """Build the E2 protocol deterministically from the frozen C2/C5 anchors."""
    store_dir = Path(store_dir)
    c5_protocol_path = Path(c5_protocol_path)

    c2_protocol = json.loads(Path(c2_protocol_path).read_text(encoding="utf-8"))
    c5_protocol = json.loads(c5_protocol_path.read_text(encoding="utf-8"))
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

    protocol = {
        "schema": "magi_hg.z_external_e2_timeshift.protocol.v1",
        "lane": "z_external_e2_timeshift",
        "scope": (
            "Z-External-E2 within-session temporal independence validation: frozen C5 stable-routing "
            "candidates (bitwise-inherited orders/weights/validation chosen) evaluated zero-refit on the "
            "causally disjoint tail epoch [540,780)s (nominal dark flash [600,780)s), 22 Borealis v1.1 fish. "
            "Regime-shift + time-shift confound declared; failure symmetry: bounds extrapolation scope, "
            "never negates original conclusions. scored=false, no promotion."
        ),
        "blind_6": False,
        "nl3": False,
        "promotion": "none",
        "scored": False,
        "retrospective": True,
        "prospective_specificity": None,
        "parents": {
            "z_external_e2_prereg": {
                "path": _rel(prereg_doc_path),
                "sha256": _sha_file(prereg_doc_path),
            },
            "z_p0_c5_stable_routing_protocol": {
                "path": _rel(c5_protocol_path),
                "sha256": _sha_file(c5_protocol_path),
            },
            "z_p0_c5_stable_routing_results": {
                "path": _rel(c5_results_path),
                "sha256": _sha_file(c5_results_path),
            },
            "z_p0_c2_mismatch_selection_protocol": {
                "path": _rel(c2_protocol_path),
                "sha256": _sha_file(c2_protocol_path),
            },
            "z_p0_c2_mismatch_selection_results": {
                "path": _rel(c2_results_path),
                "sha256": _sha_file(c2_results_path),
            },
            "zmap_v1_protocol": {
                "path": _rel(zmap_protocol_path),
                "sha256": _sha_file(zmap_protocol_path),
            },
            "c2_param_store_manifest": {
                "path": _rel(store_dir / "manifest.json"),
                "sha256": manifest_sha,
            },
        },
        "param_store": {
            "path": _rel(store_dir) + "/",
            "manifest_sha256": manifest_sha,
            "per_fish_bundle_sha256": per_fish_sha,
        },
        "data": dict(c2_protocol.get("data", {})),
        "fish": list(c2_protocol["fish"]),
        "panel": c2_protocol["panel"],
        "clock": c2_protocol["clock"],
        "slices": c2_protocol["slices"],
        "backbone": "B1_a3_prefix_diag_r",
        "arms": dict(c5_protocol["arms"]),
        "arm_order": list(c5_protocol["arm_order"]),
        "model": dict(c2_protocol["model"]),
        "c5": dict(c5_protocol["c5"]),
        "tail": {
            "block_s": [540, 780],
            "spon_rel": [0, 180],
            "gap_rel": [30, 60],
            "eval_rel": [60, 90],
            "abs_spon": [600, 780],
            "abs_gap": [630, 660],
            "abs_eval": [660, 690],
            "he4_validation_window_rel": [80, 120],
            "he4_validation_window_abs": [620, 660],
            "normalization": "frozen: standardize [0,60)s prefix stats; centering mu_b/mu_h from [0,180)s prefix means; NO tail-local renormalization",
            "filter_start": "cold start at tail block row 0 (abs t=540), symmetric with original cold start at t=0",
            "dropout_burnin_note": "original dropout burn-in 60s; tail mirror d_start=1 (no burn-in), shared by all arms",
        },
        "evaluation": {
            "no_p_values": False,
            "no_promotion": True,
            "execution_context": "process_pool_or_single_process",
            "h0_invariant": (
                "execution-context invariance: sequential in-process double evaluation must be bit-identical "
                "(max_abs_err==0.0); extraction-chain bitwise gate must pass for all 22 fish before evaluation; "
                "inheritance bitwise check: re-derived orders/weights/validation/pi/stability must be bit-exact "
                "against the frozen C5 archive"
            ),
            "exclusion": "D1 scaling-law parameters explicitly out of scope (HD2 falsified; refit violates zero-refit discipline)",
        },
        "artifacts": {
            "protocol": "results/magi_hg/z_external_e2_timeshift_v1_protocol.json",
            "results": "results/magi_hg/z_external_e2_timeshift_v1_results.json",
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
    ap.add_argument("--c5-protocol", type=Path, default=DEFAULT_C5_PROTOCOL)
    ap.add_argument("--c5-results", type=Path, default=DEFAULT_C5_RESULTS)
    ap.add_argument("--zmap-protocol", type=Path, default=DEFAULT_ZMAP_PROTOCOL)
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
        c5_protocol_path=args.c5_protocol,
        c5_results_path=args.c5_results,
        zmap_protocol_path=args.zmap_protocol,
        prereg_doc_path=args.prereg_doc,
        created_utc=args.created_utc,
    )
    payload = json.dumps(protocol, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"[Z-Ext-E2-freeze] protocol sha256 = {digest}")
    if not args.write:
        print("[Z-Ext-E2-freeze] dry run: nothing written")
        return
    if args.protocol_out.exists():
        raise FileExistsError(f"protocol already exists (frozen artifacts are immutable): {args.protocol_out}")
    args.protocol_out.write_text(payload, encoding="utf-8")
    _patch_runner_sha(args.runner, digest)
    print(f"[Z-Ext-E2-freeze] wrote {args.protocol_out}; patched {args.runner}")


if __name__ == "__main__":
    main()
