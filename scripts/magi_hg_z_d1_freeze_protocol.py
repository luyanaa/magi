"""Generate / freeze the Z-P0-D1 decision-complexity scaling protocol.

Default mode is a dry run: builds the protocol in memory, prints its SHA-256,
and writes neither the protocol JSON nor the runner SHA pin. Pass ``--write``
to write the protocol file byte-deterministically and patch
``PROTOCOL_SHA256`` in the D1 runner.

Usage:
    .venv/bin/python scripts/magi_hg_z_d1_freeze_protocol.py
    .venv/bin/python scripts/magi_hg_z_d1_freeze_protocol.py --write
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
DEFAULT_PREREG_DOC = ROOT / "docs/MAGI_HG_Z_P0_D1_SCALING.zh-CN.md"
DEFAULT_PROTOCOL = ROOT / "results/magi_hg/z_p0_d1_scaling_v1_protocol.json"
DEFAULT_RUNNER = ROOT / "experiments/magi_hg_round/z_p0_d1_scaling.py"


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
    prereg_doc_path: Path = DEFAULT_PREREG_DOC,
    created_utc: str | None = None,
) -> dict:
    """Build the D1 protocol deterministically from the frozen C2 anchors."""
    store_dir = Path(store_dir)
    c2_protocol_path = Path(c2_protocol_path)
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

    protocol = {
        "schema": "magi_hg.z_p0_d1_scaling.protocol.v1",
        "lane": "z_p0_d1_scaling",
        "scope": (
            "Preregistered semi-synthetic validation of the decision-complexity excess-risk scaling law "
            "O(sigma * sqrt(log|S| / n_eff)) on frozen per-fish linear-Gaussian generative models derived "
            "from the serialized param store (22 fish x 2 slices, zero refit). TRUE risk J_n(S) is exactly "
            "computable (deterministic Riccati covariance propagation, held-out 19-channel one-step MSE, "
            "same functional as the validation estimator). Validation estimator J-hat_n(S) is the same "
            "functional estimated on n samples of one simulated noise realization; device verified unbiased "
            "(MC mean vs exact J bias < 0.005 at n in {60,180,420}). scored=false, no_promotion."
        ),
        "promotion": "none",
        "scored": False,
        "parents": {
            "z_p0_c2_mismatch_selection_protocol": {
                "path": _rel(c2_protocol_path),
                "sha256": _sha_file(c2_protocol_path),
            },
            "z_p0_d1_prereg": {
                "path": _rel(prereg_doc_path),
                "sha256": _sha_file(prereg_doc_path),
            },
            "c2_param_store_manifest": {
                "path": _rel(store_dir / "manifest.json"),
                "sha256": manifest_sha,
            },
        },
        "pinned_inputs": {
            "param_store": {
                "path": _rel(store_dir) + "/",
                "manifest_sha256": manifest_sha,
                "per_fish_bundle_sha256": per_fish_sha,
            },
        },
        "data": dict(c2_protocol.get("data", {})),
        "fish": list(c2_protocol["fish"]),
        "clock": c2_protocol["clock"],
        "slices": c2_protocol["slices"],
        "backbone": "B1_a3_prefix_diag_r",
        "d1": {
            "subset_k": 24,
            "n_channels": 38,
            "windows_n": [20, 30, 60, 120, 180, 420],
            "bank_sizes": [1, 16, 256, 1024, 4096],
            "bank_max": 4096,
            "bank_nested": True,
            "n_rep": 100,
            "seed_bank_derivation": "np.random.default_rng([20261501, f_idx, slice_idx]); nested bank drawn sequentially, rng.choice(38, 24, replace=False) per member",
            "seed_sim_derivation": "np.random.default_rng([20261502, f_idx, slice_idx, rep])",
            "x0_init": "N(0, c0_cov) matching the filter prior",
            "excess_def": "J_n(Shat) - J_n(Sstar), both within-bank (Shat = argmin J-hat, Sstar = argmin J); bank-internal oracle floor shrinkage declared in prereg section 1",
            "eps0_rule": "half of the global minimum positive excess across all samples",
            "device_selfcheck": "bank_size=1 mechanical zero excess for all (n, rep); MC convergence spot-check at n=420 (replicate-mean vs exact J bias < 0.02) per fish-slice, abort on failure",
        },
        "evaluation": {
            "no_promotion": True,
            "regression": "log excess = c + beta_n log n + beta_S log log|S|, main level = cross-replicate median per (fish x slice x n x |S|); slices regressed separately",
            "hypotheses": {
                "HD1": "monotone trends: excess decreasing in n and increasing in |S|, both Spearman Holm p < 0.05 with correct direction",
                "HD2": "beta_n 95% CI covers -0.5 AND beta_S 95% CI covers +0.5",
                "HD3": "form discrimination by leave-one-fish-out R2 vs alternatives; theory allowed to lose",
                "HD4": "sigma calibration descriptive only",
            },
        },
        "artifacts": {
            "protocol": "results/magi_hg/z_p0_d1_scaling_v1_protocol.json",
            "results": "results/magi_hg/z_p0_d1_scaling_v1_results.json",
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
    ap.add_argument("--prereg-doc", type=Path, default=DEFAULT_PREREG_DOC)
    ap.add_argument("--protocol-out", type=Path, default=DEFAULT_PROTOCOL)
    ap.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    ap.add_argument("--created-utc", default=None)
    ap.add_argument("--write", action="store_true", help="write protocol JSON and patch runner PROTOCOL_SHA256")
    args = ap.parse_args()

    protocol = build_protocol(
        store_dir=args.store,
        c2_protocol_path=args.c2_protocol,
        prereg_doc_path=args.prereg_doc,
        created_utc=args.created_utc,
    )
    payload = json.dumps(protocol, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"[Z-P0-D1-freeze] protocol sha256 = {digest}")
    if not args.write:
        print("[Z-P0-D1-freeze] dry run: nothing written")
        return
    if args.protocol_out.exists():
        raise FileExistsError(f"protocol already exists (frozen artifacts are immutable): {args.protocol_out}")
    args.protocol_out.write_text(payload, encoding="utf-8")
    _patch_runner_sha(args.runner, digest)
    print(f"[Z-P0-D1-freeze] wrote {args.protocol_out}; patched {args.runner}")


if __name__ == "__main__":
    main()
