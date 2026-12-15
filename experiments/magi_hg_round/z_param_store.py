"""Versioned binary store for frozen MAGI-HG per-fish parameter bundles.

Schema ``magi_hg.param_store.v1``. The store is the zero-refit foundation for
cross-wave ablation: once written, downstream waves must deserialize ``A, Q,
H, R, C0, W`` (and the C2-policy derived inputs) instead of re-fitting them,
so that "policy change" is numerically isolated from "base-parameter drift"
(see docs/MAGI_HG_Z_P0_C2_MISMATCH_SELECTION.zh-CN.md section 1.5).

Layout::

    <store_dir>/
        manifest.json          # schema, provenance, per-fish sha256 of npz bytes
        bundle_f00.npz         # uncompressed npz, exact float64/int64 roundtrip
        bundle_f01.npz
        ...

npz key grammar (flat, ``__`` separated)::

    fit__<slice>__<field>            fitted base parameters (a_c2, q_c2_opt, r_a3, ...)
    data__<slice>__<field>           deterministic data transforms (st_pre, mu_h, ...)
    data__fish__<field>              fish-level data transforms (st_held)
    derived__<slice>__<field>        slice-level derived inputs (w_task, guardrail blocks)
    derived__<slice>__<bb>__<field>  per-backbone policy inputs (c0_cov, om_*, best_lam)
    scalar__<slice>__<field>         slice-level scalars as 0-d arrays (b, r_d1)
    scalar__fish__<field>            fish-level scalars (n_anc, n_held)
    meta_json                        uint8 buffer: JSON meta (fish name, refs, cv_meta)

Bit-exactness contract: arrays are written uncompressed with explicit dtype and
C-contiguous layout; loading must reproduce values bitwise (np.array_equal).
"""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

SCHEMA = "magi_hg.param_store.v1"

LAYERS = ("fit", "data", "derived", "scalar")


def _key(*parts: str) -> str:
    return "__".join(str(p) for p in parts)


def write_fish_bundle(
    store_dir: Path,
    f_idx: int,
    arrays: dict[str, np.ndarray],
    meta: dict,
) -> Path:
    """Write one fish bundle. ``arrays`` keys must already follow the key grammar."""
    store_dir = Path(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    for key, arr in arrays.items():
        a = np.asarray(arr)
        if not a.flags.c_contiguous:
            a = np.ascontiguousarray(a)
        payload[key] = a
    payload["meta_json"] = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
    out = store_dir / f"bundle_f{int(f_idx):02d}.npz"
    with out.open("wb") as fh:  # overwrite-safe: store is written once per extraction run
        np.savez(fh, **payload)
    return out


def bundle_sha256(store_dir: Path, f_idx: int) -> str:
    return sha256((Path(store_dir) / f"bundle_f{int(f_idx):02d}.npz").read_bytes()).hexdigest()


def write_manifest(store_dir: Path, manifest: dict) -> Path:
    store_dir = Path(store_dir)
    manifest = dict(manifest)
    manifest["schema"] = SCHEMA
    out = store_dir / "manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out


def load_manifest(store_dir: Path) -> dict:
    manifest = json.loads((Path(store_dir) / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"param store schema mismatch: {manifest.get('schema')!r} != {SCHEMA!r}")
    return manifest


def load_fish_bundle(store_dir: Path, f_idx: int, verify: bool = True) -> dict:
    """Load one fish bundle -> {"arrays": dict, "meta": dict}. Optionally verify manifest hash."""
    store_dir = Path(store_dir)
    path = store_dir / f"bundle_f{int(f_idx):02d}.npz"
    if verify:
        manifest = load_manifest(store_dir)
        expect = manifest.get("bundles", {}).get(str(int(f_idx)), {}).get("sha256")
        if expect is not None and sha256(path.read_bytes()).hexdigest() != expect:
            raise ValueError(f"bundle hash mismatch: {path.name}")
    arrays: dict[str, np.ndarray] = {}
    meta: dict = {}
    with np.load(path, allow_pickle=False) as zf:
        for key in zf.files:
            if key == "meta_json":
                meta = json.loads(bytes(zf[key].tobytes()).decode("utf-8"))
            else:
                arrays[key] = np.asarray(zf[key])
    return {"arrays": arrays, "meta": meta}


def diff_arrays(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> list[str]:
    """Return list of keys that differ bitwise (missing, dtype, shape, or value)."""
    problems: list[str] = []
    for key in sorted(set(a) | set(b)):
        if key not in a:
            problems.append(f"{key}: missing in first")
        elif key not in b:
            problems.append(f"{key}: missing in second")
        else:
            x, y = a[key], b[key]
            if x.dtype != y.dtype:
                problems.append(f"{key}: dtype {x.dtype} vs {y.dtype}")
            elif x.shape != y.shape:
                problems.append(f"{key}: shape {x.shape} vs {y.shape}")
            elif not np.array_equal(x, y):
                problems.append(f"{key}: values differ (max abs {np.max(np.abs(x - y)):.3e})")
    return problems
