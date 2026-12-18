"""M6-1 sensitivity analyses: bin250 exact block sums and k2 latent dimensionality.

Frozen-protocol sensitivities: all arms refit per resolution. Carried-forward
animals reuse v2_sens fit bytes (fits depend only on data and resolution, never
on the scorer); extension animals are refit here. Scoring reuses the exact
m6_1 decomposition machinery under patched module constants, confined to this
process.

Usage:
    .venv/bin/python -m experiments.magi_hg_round.m6_1_decomposition_sensitivity [bin250|k2|all]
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
from . import m6_1_decomposition as m61

RESULTS_PATH = "results/magi_hg/m6_1_decomposition_v1_sensitivity.json"
SENS_DIR = "artifacts/magi_hg/m6_1_decomposition_v1_sens"

ENDPOINT_KEYS = ["SL_P_minus_H0", "P_minus_FH_P", "P_minus_PI_P",
                 "SL_NB_minus_H0", "NB_minus_FH_NB", "NB_minus_PI_NB",
                 "P_minus_G", "NB_minus_P", "P_minus_H0"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def block_sum(counts: np.ndarray, factor: int) -> np.ndarray:
    n_rows, n_units = counts.shape
    whole = (n_rows // factor) * factor
    trimmed = counts[:whole]
    return trimmed.reshape(whole // factor, factor, n_units).sum(axis=1).astype(np.int32)


def prepare_panels(subjects_dirs, sens_dir: Path, bin_factor: int) -> None:
    sens_dir.mkdir(parents=True, exist_ok=True)
    for subj, base_dir in subjects_dirs:
        for split in ("fit", "eval"):
            src_path = contract.ROOT / base_dir / f"{subj}_{split}_counts.npy"
            dst = sens_dir / f"{subj}_{split}_counts.npy"
            arr = np.load(src_path)
            out = block_sum(arr, bin_factor) if bin_factor > 1 else arr.copy()
            if dst.exists():
                if hashlib.sha256(dst.read_bytes()).hexdigest() != hashlib.sha256(out.tobytes()).hexdigest():
                    raise src.IntakeError(f"Sensitivity artifact collision at {dst}")
                continue
            with dst.open("xb") as fh:
                np.save(fh, out)


def reuse_carried_fits(carried: list[str], sens_dir: Path, name: str) -> None:
    srcdir = contract.ROOT / "artifacts/magi_hg/m6_count_lds_v2_sens" / name
    if not srcdir.exists():
        raise src.IntakeError(f"v2_sens fit source missing: {srcdir}")
    sens_dir.mkdir(parents=True, exist_ok=True)
    for subj in carried:
        for arm in ("G", "P", "NB"):
            npz = srcdir / f"{subj}_arm{arm}_fit.npz"
            if not npz.exists():
                continue  # incomplete coverage: refit path handles
            dst = sens_dir / npz.name
            if dst.exists():
                if _sha(dst) != _sha(npz):
                    raise src.IntakeError(f"Sensitivity fit collision at {dst}")
                continue
            shutil.copy2(npz, dst)


def load_or_fit(subj: str, cfg: dict, sens_dir: Path) -> dict:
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
    screen_doc = json.loads((contract.ROOT / m61.SCREEN_PATH).read_text())
    cohort = screen_doc["cohort"]
    carried = [s for s in cohort if s in m61.CARRIED]
    subjects_dirs = [(s, m61.V2_ARTIFACT_DIR) if s in m61.CARRIED else (s, m61.M61_ARTIFACT_DIR)
                     for s in cohort]
    sens_dir = contract.ROOT / SENS_DIR / name
    factor = bin_ms // m61.BIN_MS
    prepare_panels(subjects_dirs, sens_dir, factor)
    reuse_carried_fits(carried, sens_dir, name)

    # patch BOTH modules' constants inside this process only
    saved_v3 = {kk: getattr(m6, kk) for kk in ("BIN_MS", "LATENT_K", "BINS_PER_S", "ARTIFACT_DIR")}
    saved_m61 = {kk: getattr(m61, kk) for kk in ("BIN_MS", "BINS_PER_S")}
    m6.BIN_MS = bin_ms
    m6.LATENT_K = k
    m6.BINS_PER_S = int(round(1000 / bin_ms))
    m6.ARTIFACT_DIR = str(Path(SENS_DIR) / name)
    m61.BIN_MS = bin_ms
    m61.BINS_PER_S = int(round(1000 / bin_ms))
    try:
        animals_out = []
        for subj in cohort:
            fit_entry = load_or_fit(subj, cfg, sens_dir)
            animals_out.append(m61.score_animal_m61(subj, fit_entry, cfg, str(Path(SENS_DIR) / name)))
    finally:
        for kk, vv in saved_v3.items():
            setattr(m6, kk, vv)
        for kk, vv in saved_m61.items():
            setattr(m61, kk, vv)
    endpoints = {}
    for key in ENDPOINT_KEYS:
        per = {a["subject"]: a["delta_nll"][key] for a in animals_out}
        endpoints[key] = {"per_animal": per,
                          "mean": float(np.mean(list(per.values()))),
                          "negative_count": sum(1 for v in per.values() if v < 0)}
    return {"sensitivity": name, "bin_ms": bin_ms, "latent_k": k,
            "subjects": cohort, "animals": animals_out, "endpoints": endpoints}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("which", nargs="?", default="all", choices=["bin250", "k2", "all"])
    args = parser.parse_args()
    cfg = m61.load_protocol()
    out_path = contract.ROOT / RESULTS_PATH
    if out_path.exists():
        doc = json.loads(out_path.read_text())
    else:
        doc = {"schema": "magi_hg.m6_1.sensitivity.v1", "protocol": {
            "path": m61.PROTOCOL_PATH, "sha256": m61.PROTOCOL_SHA256}, "runs": {}}
    which = ("bin250", "k2") if args.which == "all" else (args.which,)
    for name in which:
        if name in doc["runs"]:
            raise src.IntakeError(f"Sensitivity {name} already executed; refusing re-run")
    for name in which:
        if name == "bin250":
            doc["runs"][name] = run_sensitivity(name, 250, 4, cfg)
        else:
            doc["runs"][name] = run_sensitivity(name, 50, 2, cfg)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    shutil.move(str(tmp), str(out_path))
    print(f"wrote {RESULTS_PATH} ({list(doc['runs'])})")


if __name__ == "__main__":
    main()
