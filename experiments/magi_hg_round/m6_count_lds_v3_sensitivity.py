"""M6-0 v3 sensitivity analyses (audit-corrected scorer, post-primary).

Identical design to the v2 sensitivity runner but uses the corrected v3
scoring implementation. Fits are rerun per resolution (arms are refit at the
sensitivity resolution by design); the v2_sens fit artifacts are NOT reused
because the fits are resolution-conditional, not scorer-dependent — actually
the fits depend only on resolution and data, not on the scorer, so v2_sens
fits are byte-valid here. We reuse them after SHA-independent existence
checks (fit_one refuses to overwrite, and the fit parameters are
scorer-independent).

Two frozen secondary endpoints, run ONLY after the primary score stage:
  - bin250: exact block sums of the sealed 50 ms grid into 250 ms bins; arms refit.
  - k2: latent dimensionality 2 instead of 4 at 50 ms bins; arms refit.

Implementation: the frozen v2 runner reads BIN_MS / LATENT_K / ORIGINS_S /
ARTIFACT_DIR as module globals at call time, so sensitivity is an exact replay
of frozen arithmetic under patched constants — no forked mathematics. Patched
copies are confined to this process; frozen artifacts are never overwritten
(fit_one refuses to overwrite existing npz files, and outputs go to a separate
sensitivity directory).

Usage:
    .venv/bin/python -m experiments.magi_hg_round.m6_count_lds_v3_sensitivity [bin250|k2|all]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from . import launch_contract as contract, m0_ibl_sources as src
from . import m6_count_lds_v3 as m6

RESULTS_PATH = "results/magi_hg/m6_count_lds_v3_sensitivity.json"
SENS_DIR = "artifacts/magi_hg/m6_count_lds_v3_sens"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def block_sum(counts: np.ndarray, factor: int) -> np.ndarray:
    """Exact block sums: rows grouped in non-overlapping chunks of `factor`."""
    n_rows, n_units = counts.shape
    whole = (n_rows // factor) * factor
    trimmed = counts[:whole]
    return trimmed.reshape(whole // factor, factor, n_units).sum(axis=1).astype(np.int32)


def reuse_fits_from_v2_sens(sens_dir: Path, name: str) -> None:
    """Sensitivity fits depend only on data and resolution, never on the scorer.
    Copy v2_sens fit npz bytes verbatim into the v3 sensitivity dir."""
    srcdir = contract.ROOT / "artifacts/magi_hg/m6_count_lds_v2_sens" / name
    if not srcdir.exists():
        return
    sens_dir.mkdir(parents=True, exist_ok=True)
    for npz in sorted(srcdir.glob("*_fit.npz")):
        dst = sens_dir / npz.name
        if dst.exists():
            if hashlib.sha256(dst.read_bytes()).hexdigest() != hashlib.sha256(npz.read_bytes()).hexdigest():
                raise src.IntakeError(f"Sensitivity fit collision at {dst}")
            continue
        shutil.copy2(npz, dst)


def prepare_artifacts(subjects: list[str], sens_dir: Path, bin_factor: int) -> None:
    """Write transformed fit/eval count panels for the sensitivity; never overwrite."""
    sens_dir.mkdir(parents=True, exist_ok=True)
    srcdir = contract.ROOT / m6.ARTIFACT_DIR
    for subj in subjects:
        for split in ("fit", "eval"):
            src_path = srcdir / f"{subj}_{split}_counts.npy"
            dst = sens_dir / f"{subj}_{split}_counts.npy"
            arr = np.load(src_path)
            out = block_sum(arr, bin_factor) if bin_factor > 1 else arr.copy()
            if dst.exists():
                if hashlib.sha256(dst.read_bytes()).hexdigest() != hashlib.sha256(out.tobytes()).hexdigest():
                    raise src.IntakeError(f"Sensitivity artifact collision at {dst}")
                continue
            with dst.open("xb") as fh:
                np.save(fh, out)


def load_or_fit(subj: str, cfg: dict, sens_dir: Path) -> dict:
    """Reuse byte-identical v2_sens fit npz files when present (scorer-independent);
    otherwise run fit_one."""
    arms_out = {}
    complete = True
    for arm in ("G", "P", "NB"):
        npz = sens_dir / f"{subj}_arm{arm}_fit.npz"
        if npz.exists():
            with npz.open("rb") as fh:
                z = np.load(fh)
                arms_out[arm] = {"path": str(npz.relative_to(contract.ROOT)),
                                 "sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
                                 "fit_loglik": float(z["fit_loglik"]),
                                 "em_iterations": int(z["em_iterations"]),
                                 "converged": bool(z["converged"])}
        else:
            complete = False
    if complete:
        return {"subject": subj, "arms": arms_out}
    return m6.fit_one(subj, cfg)


def run_sensitivity(name: str, bin_ms: int, k: int, cfg: dict) -> dict:
    subjects = []
    cust_doc = json.loads((contract.ROOT / "results/magi_hg/m6_count_lds_v2_custodian.json").read_text())
    for animal in cust_doc["animals"]:
        if animal.get("custodian_pass"):
            subjects.append(animal["subject"])
    sens_dir = contract.ROOT / SENS_DIR / name
    factor = bin_ms // m6.BIN_MS
    prepare_artifacts(subjects, sens_dir, factor)
    reuse_fits_from_v2_sens(sens_dir, name)

    # patch module constants inside this process only — must land BEFORE any
    # call chain that re-reads the globals (score/fit read them at call time).
    saved = {kk: getattr(m6, kk) for kk in ("BIN_MS", "LATENT_K", "BINS_PER_S", "ARTIFACT_DIR")}
    m6.BIN_MS = bin_ms
    m6.LATENT_K = k
    m6.BINS_PER_S = int(round(1000 / bin_ms))
    m6.ARTIFACT_DIR = str(Path(SENS_DIR) / name)
    try:
        animals_out = []
        for subj in subjects:
            fit_entry = load_or_fit(subj, cfg, sens_dir)
            animals_out.append(m6.score_animal(subj, fit_entry, cfg))
    finally:
        for kk, vv in saved.items():
            setattr(m6, kk, vv)
    endpoints = {}
    for key in ("P_minus_G", "NB_minus_P", "P_minus_H0"):
        endpoints[key] = {"per_animal": {a["subject"]: a["delta_nll"][key] for a in animals_out},
                          "mean": float(np.mean([a["delta_nll"][key] for a in animals_out]))}
    return {"sensitivity": name, "bin_ms": bin_ms, "latent_k": k,
            "subjects": subjects, "animals": animals_out, "endpoints": endpoints}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("which", nargs="?", default="all", choices=["bin250", "k2", "all"])
    args = parser.parse_args()
    cfg = m6._load_pinned_protocol()
    out_path = contract.ROOT / RESULTS_PATH
    if out_path.exists():
        doc = json.loads(out_path.read_text())
    else:
        doc = {"schema": "magi_hg.m6_count_lds.sensitivity.v2", "protocol": {
            "path": m6.PROTOCOL_PATH, "sha256": m6.PROTOCOL_SHA256}, "runs": {}}
    which = ("bin250", "k2") if args.which == "all" else (args.which,)
    for name in which:
        if name in doc["runs"]:
            raise src.IntakeError(f"Sensitivity {name} already executed; refusing re-run")
    for name in which:
        if name == "bin250":
            doc["runs"][name] = run_sensitivity(name, 250, m6.LATENT_K, cfg)
        else:
            doc["runs"][name] = run_sensitivity(name, 50, 2, cfg)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    shutil.move(str(tmp), str(out_path))
    print(f"wrote {RESULTS_PATH} ({list(doc['runs'])})")


if __name__ == "__main__":
    main()
