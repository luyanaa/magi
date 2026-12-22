"""MAGI-HG Wave-1 Chain B: Matched-Resolution (bin50 -> bin250 prediction).

Question: does the bin50 PLDS fit already contain the 250ms shared
information?  B-Aggregate causally filters the bin50 panel to each 250ms bin
boundary and forward-rolls the bin50 latent dynamics in 50ms steps with an
MC composite-Poisson predictive pmf, scoring on the exact bin250 P2 origin
grid (48 origins x 8 x 250ms bins).  Reference arms C0-C4 are read bitwise
from the archived P2 bin250 cells (no rerun, no refit).

Frozen protocol: results/magi_hg/wave1_protocol.json
  SHA-256 93afee99ddee88ff2e61b477e72e03e3212fb7db29dc8c4f658985a56369917c
The P2 protocol and its archived real/sim cells are read-only inputs; frozen
modules (m6_plds, m6_count_lds_v3, m6_1a_*, p2_cosmoothing) are imported
read-only and never modified.  scored=false; promotion=none.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sla

from . import launch_contract as contract
from . import m6_plds
from . import m6_count_lds_v3 as v3
from . import m6_1a_horizon_v3 as hv3
from . import m6_1a_bin250_a2 as a2bin250
from . import p2_cosmoothing as p2

WAVE1_PROTOCOL_PATH = "results/magi_hg/wave1_protocol.json"
WAVE1_PROTOCOL_SHA256 = (
    "93afee99ddee88ff2e61b477e72e03e3212fb7db29dc8c4f658985a56369917c"
)
CELL_DIR = "results/magi_hg/wave1_matched_resolution_cells"
SCORE_PATH = "results/magi_hg/wave1_matched_resolution_score.json"
P2_REAL_DIR = "results/magi_hg/p2_cosmoothing_real_cells"
P2_SIM_DIR = "results/magi_hg/p2_cosmoothing_sim_cells"

ANIMALS = [
    "CSH_ZAD_025", "DY_009", "DY_016", "KS043",
    "PL033", "PL050", "UCLA048",
]
SIM_SEEDS = (101, 202, 303)
SIM_TRUTH = "S_PLDS"

BIN50_DT = 0.05
BIN250_DT = 0.25
SUBSTEPS_PER_250 = 5
H250 = 8
H1S_BINS = 4
N_GRID = 200
MC_DRAWS = 256
MC_SEED_BASE_REAL = 90601
MC_SEED_STRIDE = 7919
CEILING = 2e-4

_ETA_CLIP = m6_plds._ETA_CLIP


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _as64(x):
    return np.asarray(x, dtype=np.float64)


def _write_json(path: Path, doc: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, path)


def _bitwise_pair(a, b) -> dict:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return {"bitwise_equal": False, "max_abs_diff": None,
                "shape_a": list(a.shape), "shape_b": list(b.shape)}
    same = bool(a.dtype == b.dtype and a.tobytes() == b.tobytes())
    if a.size == 0:
        mad = 0.0
    else:
        mad = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    return {"bitwise_equal": same, "max_abs_diff": mad}


def _stats(vals) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "n_positive": int(np.sum(a > 0.0)),
        "n_negative": int(np.sum(a < 0.0)),
        "values": [float(v) for v in a],
    }


def _wilcoxon_one_sided_greater(vals) -> dict:
    import scipy.stats as sst
    a = np.asarray(vals, dtype=np.float64)
    nz = a[a != 0.0]
    if nz.size == 0:
        return {"Wplus": 0.0, "p_greater_exact": 1.0, "n_nonzero": 0}
    ranks = sst.rankdata(np.abs(nz))
    wplus = float(np.sum(ranks[nz > 0.0]))
    p = float(sst.wilcoxon(nz, alternative="greater", method="exact").pvalue)
    return {"Wplus": wplus, "p_greater_exact": p, "n_nonzero": int(nz.size)}


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------

def load_wave1_protocol() -> dict:
    p = contract.ROOT / WAVE1_PROTOCOL_PATH
    _require(p.exists(), f"protocol missing {WAVE1_PROTOCOL_PATH}")
    blob = p.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    _require(sha == WAVE1_PROTOCOL_SHA256,
             f"wave1 protocol sha mismatch: {sha} != frozen {WAVE1_PROTOCOL_SHA256}")
    proto = json.loads(blob)
    _require(proto.get("schema") == "magi_hg.wave1.protocol.v1",
             "protocol schema mismatch")
    common = proto.get("common", {})
    _require(common.get("scored") is False, "protocol scored must be false")
    _require(common.get("promotion") == "none", "protocol promotion must be none")
    _require(list(proto.get("execution_revisions", [])) == [],
             "protocol execution_revisions must be empty")
    _require(list(common.get("animals", [])) == ANIMALS,
             "protocol animals mismatch")
    _require("chain_B_matched_resolution" in proto,
             "protocol missing chain_B_matched_resolution")
    return proto


def check_protocol() -> dict:
    proto = load_wave1_protocol()
    p2_sha = _sha_file(contract.ROOT / p2.PROTOCOL_PATH)
    _require(p2_sha == p2.PROTOCOL_SHA256, "p2 protocol sha mismatch")
    return {
        "protocol_path": WAVE1_PROTOCOL_PATH,
        "protocol_sha256_pinned": WAVE1_PROTOCOL_SHA256,
        "protocol_recalculated_sha256": _sha_file(contract.ROOT / WAVE1_PROTOCOL_PATH),
        "sha_match": True,
        "schema": proto["schema"],
        "animals": ANIMALS,
        "frozen_at_utc": proto.get("frozen_at_utc"),
        "p2_protocol_path": p2.PROTOCOL_PATH,
        "p2_protocol_sha256_pinned": p2.PROTOCOL_SHA256,
        "p2_protocol_recalculated_sha256": p2_sha,
        "p2_protocol_sha_match": True,
    }


# ---------------------------------------------------------------------------
# bin50 masked/empty filter + B-Aggregate MC composite Poisson pmf
# ---------------------------------------------------------------------------

def _chol_like_p2(P):
    P = m6_plds._sym(np.asarray(P, dtype=np.float64))
    try:
        return np.linalg.cholesky(P)
    except np.linalg.LinAlgError:
        P = m6_plds._sym_floor(P, 1e-12)
        return np.linalg.cholesky(P)


def b_aggregate_predictive_pmf(params, unit_indices, m_origin, P_origin,
                               dt50, horizon250, sub_steps, n_grid, seed,
                               mc_draws) -> np.ndarray:
    """Composite Poisson predictive pmf for 250ms bins from a bin50 PLDS.

    MC discipline (identical constants/seed-stream pattern to v3
    ``predictive_count_pmf``): S=256 latent trajectory draws; grid 0..200 with
    the final bin as the tail event {N >= 200} via ``m6_plds._mixture_pmf``.
    One RNG per origin (seed = mc_seed_base + oi * mc_seed_stride).  Draw
    order: initial boundary state z0 ~ N(m_origin, P_origin) as (S, k)
    standard normals, then for each of 5*horizon250 50ms steps draw (S, k)
    standard normals, z <- A z + chol(Q) eps.  Conditional on each 50ms
    trajectory, the five Poisson rates are superposed: the 250ms bin count is
    Poisson(sum of the five 50ms rates); the mixture over the S trajectories
    is the composite Poisson pmf.
    """
    A = _as64(params["A"])
    Q = m6_plds._sym_floor(params["Q"], 1e-12)
    C = _as64(params["C"])
    b = _as64(params["b"])
    units = np.atleast_1d(np.asarray(unit_indices, dtype=np.int64))
    C_use = C[units]
    b_use = b[units]
    k = A.shape[0]
    n_units = C_use.shape[0]
    S = int(mc_draws)
    H = int(horizon250)
    sub = int(sub_steps)
    _require(S >= 1 and H >= 1 and sub >= 1, "bad MC/geometry constants")
    rng = m6_plds._make_rng(int(seed))
    Lq = np.linalg.cholesky(Q)
    L0 = _chol_like_p2(P_origin)
    m0 = _as64(m_origin)
    z = m0[None, :] + rng.standard_normal((S, k)) @ L0.T
    lam_blocks = [np.zeros((S, n_units), dtype=np.float64) for _ in range(H)]
    for step in range(H * sub):
        z = z @ A.T + rng.standard_normal((S, k)) @ Lq.T
        eta = z @ C_use.T + b_use[None, :]
        lam = float(dt50) * m6_plds._safe_exp(eta)
        lam_blocks[step // sub] += lam
    pmfs = [
        m6_plds._mixture_pmf(lb, None, int(n_grid), "poisson", S)
        for lb in lam_blocks
    ]
    return np.stack(pmfs, axis=0)


# ---------------------------------------------------------------------------
# real data asset loading and reference arms
# ---------------------------------------------------------------------------

def _load_bin50_params(animal: str) -> dict:
    meta_rel = f"artifacts/magi_hg/m6_1a/bin50/{animal}_m61a_fitmeta.json"
    meta_path = contract.ROOT / meta_rel
    _require(meta_path.exists(), f"missing bin50 fitmeta {meta_rel}")
    meta = json.loads(meta_path.read_text())
    _require(meta.get("subject") == animal, f"fitmeta subject mismatch {animal}")
    _require(meta.get("resolution") == "bin50", f"fitmeta resolution mismatch {animal}")
    _require(float(meta.get("dt")) == BIN50_DT, f"fitmeta dt mismatch {animal}")
    _require(int(meta.get("lags")) == 20, f"fitmeta lags mismatch {animal}")
    plds_rel = meta["plds_fit_path"]
    plds_path = contract.ROOT / plds_rel
    _require(plds_path.exists(), f"missing bin50 PLDS fit {plds_rel}")
    plds_sha = _sha_file(plds_path)
    _require(plds_sha == meta["plds_fit_sha256"],
             f"bin50 PLDS fit SHA mismatch {animal}")
    pz = np.load(plds_path)
    params = {}
    for key in ("A", "Q", "C", "b", "mu0", "V0"):
        _require(key in pz.files, f"PLDS fit missing {key}")
        params[key] = np.array(pz[key], dtype=np.float64, copy=True)
    _require(params["A"].shape == (4, 4), f"A shape mismatch {animal}")
    _require(params["C"].shape[1] == 4, f"C shape mismatch {animal}")
    n_units = int(params["C"].shape[0])
    _require(params["b"].shape == (n_units,), f"b shape mismatch {animal}")
    for key in ("A", "Q", "C", "b", "mu0", "V0"):
        _require(np.isfinite(params[key]).all(), f"nonfinite param {key} {animal}")
    provenance = {
        "fitmeta_path": meta_rel, "fitmeta_sha256": _sha_file(meta_path),
        "plds_fit_path": plds_rel, "plds_fit_sha256": plds_sha,
        "plds_fit_sha_verified": True,
        "n_units": n_units,
    }
    # optional consistency with the archived P2 bin50 cell provenance
    p2b_rel = f"{P2_REAL_DIR}/{animal}_bin50_cell.json"
    p2b_path = contract.ROOT / p2b_rel
    p2_bin50_consistent = None
    if p2b_path.exists():
        p2b = json.loads(p2b_path.read_text())
        prov = p2b.get("provenance", {})
        p2_bin50_consistent = bool(
            prov.get("plds_fit_path") == plds_rel
            and prov.get("plds_fit_sha256") == plds_sha)
        provenance["p2_bin50_cell_path"] = p2b_rel
        provenance["p2_bin50_cell_sha256"] = _sha_file(p2b_path)
        provenance["p2_bin50_provenance_consistent"] = p2_bin50_consistent
    return {"params": params, "meta": meta, "provenance": provenance}


def _load_real_panels(animal: str, n_units: int) -> dict:
    f50, e50 = hv3.load_panels(animal, "bin50")
    f250, e250 = hv3.load_panels(animal, "bin250")
    f50 = np.asarray(f50, dtype=np.int64)
    e50 = np.asarray(e50, dtype=np.int64)
    f250 = np.asarray(f250, dtype=np.int64)
    e250 = np.asarray(e250, dtype=np.int64)
    _require(f50.shape == (2200, n_units), f"bin50 fit shape mismatch {animal}: {f50.shape}")
    _require(e50.shape == (1400, n_units), f"bin50 eval shape mismatch {animal}: {e50.shape}")
    _require(f250.shape == (440, n_units), f"bin250 fit shape mismatch {animal}: {f250.shape}")
    _require(e250.shape == (280, n_units), f"bin250 eval shape mismatch {animal}: {e250.shape}")
    _require(np.all(f50 >= 0) and np.all(e50 >= 0)
             and np.all(f250 >= 0) and np.all(e250 >= 0),
             f"negative counts {animal}")
    Y50 = np.vstack([f50, e50])
    Y250 = np.vstack([f250, e250])
    sum5 = Y50.reshape(720, SUBSTEPS_PER_250, n_units).sum(axis=1)
    align = bool(np.array_equal(sum5.astype(np.int64), Y250))
    _require(align, f"bin250 != sum of 5 bin50 counts {animal}")
    dir50 = hv3.panel_dir(animal, "bin50")
    dir250 = hv3.panel_dir(animal, "bin250")
    files = {}
    for label, d, fn in (
        ("bin50_fit", dir50, f"{animal}_fit_counts.npy"),
        ("bin50_eval", dir50, f"{animal}_eval_counts.npy"),
        ("bin250_fit", dir250, f"{animal}_fit_counts.npy"),
        ("bin250_eval", dir250, f"{animal}_eval_counts.npy"),
    ):
        p = contract.ROOT / d / fn
        _require(p.exists(), f"missing panel file {p}")
        files[label] = {"path": str(p.relative_to(contract.ROOT)),
                        "sha256": _sha_file(p)}
    return {
        "fit50": f50, "eval50": e50, "Y50": Y50,
        "fit250": f250, "eval250": e250, "Y250": Y250,
        "bin250_equals_sum5_bin50": align,
        "files": files,
    }


def _load_ref_bin250(animal: str, n_units: int) -> dict:
    json_rel = f"{P2_REAL_DIR}/{animal}_bin250_cell.json"
    npz_rel = f"{P2_REAL_DIR}/{animal}_bin250_scores.npz"
    json_path = contract.ROOT / json_rel
    npz_path = contract.ROOT / npz_rel
    _require(json_path.exists() and npz_path.exists(),
             f"missing P2 bin250 reference cell {animal}")
    cell = json.loads(json_path.read_text())
    _require(cell.get("protocol_sha256") == p2.PROTOCOL_SHA256,
             f"reference cell p2 protocol sha mismatch {animal}")
    _require(cell.get("animal") == animal, f"reference animal mismatch {animal}")
    _require(cell.get("resolution") == "bin250",
             f"reference resolution mismatch {animal}")
    _require(cell.get("finite_all") is True, f"reference nonfinite {animal}")
    origins = [int(x) for x in cell["origins_r0_abs"]]
    formula = [int(440 + t[2]) for t in p2._real_origins("bin250", 440)]
    _require(origins == formula, f"reference origins mismatch grid {animal}")
    _require(len(origins) == 48, f"reference origins count != 48 {animal}")
    heldout = [int(x) for x in cell["heldout_indices"]]
    _require(heldout == p2.heldout_indices(n_units),
             f"reference heldout mismatch p2 selection {animal}")
    _require(len(heldout) == 12, f"reference heldout count != 12 {animal}")

    ref = np.load(npz_path)
    _require(np.array_equal(ref["origins_r0_abs"].astype(np.int64),
                            np.asarray(origins, dtype=np.int64)),
             f"ref npz origins mismatch {animal}")
    _require(np.array_equal(ref["heldout_indices"].astype(np.int64),
                            np.asarray(heldout, dtype=np.int64)),
             f"ref npz heldout mismatch {animal}")

    arm_risks = {}
    arm_risks_2s = {}
    xchecks = {}
    all_bits = True
    max_reduction_diff = 0.0
    for arm in ("C0", "C1", "C2", "C3", "C4"):
        rj = np.asarray(cell["arms"][arm]["risk_1s_per_heldout_unit"],
                        dtype=np.float64)
        rn = np.asarray(ref[f"risk1_{arm}"], dtype=np.float64)
        rj2 = np.asarray(cell["arms"][arm]["risk_2s_per_heldout_unit"],
                         dtype=np.float64)
        nll_key = "nll_C3" if arm == "C3" else f"nll_{arm}_held"
        nll = np.asarray(ref[nll_key], dtype=np.float64)
        _require(nll.ndim == 3 and nll.shape[0] == 48
                 and nll.shape[1] == 8 and nll.shape[2] == 12,
                 f"ref nll shape mismatch {animal} {arm}: {nll.shape}")
        rec = nll[:, :H1S_BINS, :].mean(axis=(0, 1))
        rec2 = nll[:, :H250, :].mean(axis=(0, 1))
        rec_diff = float(np.max(np.abs(rec - rj)))
        rec2_diff = float(np.max(np.abs(rec2 - rj2)))
        max_reduction_diff = max(max_reduction_diff, rec_diff)
        bit_json_npz = bool(rj.dtype == rn.dtype and rj.tobytes() == rn.tobytes())
        bit_json_npz_2s = bool(rec2_diff <= 1e-12)
        mean_exact = bool(float(cell["arms"][arm]["risk_1s_mean"]) == float(np.mean(rj)))
        median_exact = bool(float(cell["arms"][arm]["risk_1s_median"]) == float(np.median(rj)))
        ok = bool(bit_json_npz and bit_json_npz_2s and mean_exact and median_exact)
        all_bits = all_bits and ok
        xchecks[arm] = {
            "json_vs_npz_risk1_bitwise": bit_json_npz,
            "json_vs_npz_nll_risk2_max_abs_diff": rec2_diff,
            "json_vs_npz_risk2_match_1e-12": bit_json_npz_2s,
            "json_risk1_mean_exact": mean_exact,
            "json_risk1_median_exact": median_exact,
            "nll_to_risk1_reduction_max_abs_diff": rec_diff,
            "finite": bool(np.isfinite(nll).all()),
        }
        arm_risks[arm] = rj
        arm_risks_2s[arm] = rj2
    _require(len(set(int(x) for x in heldout)) == 12,
             f"heldout not unique {animal}")
    return {
        "cell": cell, "npz": ref,
        "json_path": json_rel, "json_sha256": _sha_file(json_path),
        "npz_path": npz_rel, "npz_sha256": _sha_file(npz_path),
        "origins_r0_abs": origins,
        "heldout": heldout,
        "arm_risk1": arm_risks,
        "arm_risk2": arm_risks_2s,
        "crosscheck": {
            "path_json": json_rel, "sha256_json": _sha_file(json_path),
            "path_npz": npz_rel, "sha256_npz": _sha_file(npz_path),
            "checks": xchecks,
            "bitwise_all": bool(all_bits),
            "note": "reference arms are read bitwise from the archived P2 "
                    "bin250 JSON and verified against the archived P2 NPZ "
                    "risk arrays; nll->risk reduction is checked to 1e-12 "
                    "roundoff only (np.mean layout).",
            "nll_reduction_max_abs_diff": max_reduction_diff,
        },
    }


# ---------------------------------------------------------------------------
# G-CAUSAL gates for the new B-Aggregate arm
# ---------------------------------------------------------------------------

def _nll_from_pmf(pmf, obs, n_grid):
    # pmf shape (H, n_units, n_grid+1), obs shape (H, n_units)
    H = obs.shape[0]
    n = obs.shape[1]
    capped = np.minimum(obs, int(n_grid))
    ar_h = np.arange(H)
    ar_n = np.arange(n)
    out = np.empty((H, n), dtype=np.float64)
    for b in range(H):
        out[b] = -np.log(np.maximum(pmf[b, ar_n, capped[b]], 1e-300))
    return out


def gate_causal_real(hist50, params, origins_r0_abs, Y250, heldout,
                     nll_full, nll_masked, sm_full, sP_full,
                     masked_series_cache, selected_oi) -> dict:
    max_boundary = 5 * max(int(r) for r in origins_r0_abs)
    rows = []
    all_ok = True
    max_diff = 0.0
    for oi in selected_oi:
        r0 = int(origins_r0_abs[oi])
        boundary = 5 * r0
        pert = hist50.copy()
        pert[boundary:] = (hist50[boundary:].astype(np.int64) * 5 + 13) % 997
        n_changed = int(np.sum(pert[boundary:] != hist50[boundary:]))
        _require(n_changed > 0, "post-origin perturbation changed nothing")
        seed = MC_SEED_BASE_REAL + int(oi) * MC_SEED_STRIDE

        # full-data arm: feed the perturbed full panel, check causal state and
        # derived predictions at this origin are bitwise unchanged
        _, _, sm_p, sP_p = m6_plds._filter_history(
            pert.astype(np.float64), params, "poisson", BIN50_DT,
            return_series=True)
        st_m = _bitwise_pair(sm_p[boundary - 1], sm_full[boundary - 1])
        st_P = _bitwise_pair(sP_p[boundary - 1], sP_full[boundary - 1])
        pmf_p = b_aggregate_predictive_pmf(
            params, np.arange(hist50.shape[1]), sm_p[boundary - 1],
            sP_p[boundary - 1], BIN50_DT, H250, SUBSTEPS_PER_250,
            N_GRID, seed, MC_DRAWS)
        obs = Y250[r0:r0 + H250]
        nll_p = _nll_from_pmf(pmf_p, obs, N_GRID)
        nll_bits = _bitwise_pair(nll_p, nll_full[oi])
        full_ok = bool(st_m["bitwise_equal"] and st_P["bitwise_equal"]
                       and nll_bits["bitwise_equal"])
        for v in (st_m, st_P, nll_bits):
            if v.get("max_abs_diff") is not None:
                max_diff = max(max_diff, float(v["max_abs_diff"]))

        # masked arm: feed perturbed full panel to masked filter per heldout
        # unit; state and derived single-unit predictions at origin unchanged
        masked_ok = True
        masked_max_diff = 0.0
        masked_fail = []
        for ui, j in enumerate(heldout):
            mfin_j, Pfin_j, ms_j, Ps_j = p2.filter_history_masked(
                pert, params, "poisson", BIN50_DT, [j],
                return_series=True)
            orig_ms, orig_Ps = masked_series_cache[j]
            stm = _bitwise_pair(ms_j[boundary - 1], orig_ms[boundary - 1])
            stp = _bitwise_pair(Ps_j[boundary - 1], orig_Ps[boundary - 1])
            pmf_j = b_aggregate_predictive_pmf(
                params, [j], ms_j[boundary - 1], Ps_j[boundary - 1],
                BIN50_DT, H250, SUBSTEPS_PER_250, N_GRID, seed, MC_DRAWS)
            nll_j = _nll_from_pmf(pmf_j, obs[:, j:j + 1], N_GRID)[:, 0]
            nll_bits_j = _bitwise_pair(nll_j, nll_masked[oi, :, ui])
            ok_j = bool(stm["bitwise_equal"] and stp["bitwise_equal"]
                        and nll_bits_j["bitwise_equal"])
            if not ok_j:
                masked_ok = False
                masked_fail.append({
                    "unit": int(j),
                    "state_m": stm, "state_P": stp, "nll": nll_bits_j,
                })
            for v in (stm, stp, nll_bits_j):
                if v.get("max_abs_diff") is not None:
                    masked_max_diff = max(masked_max_diff, float(v["max_abs_diff"]))
        max_diff = max(max_diff, masked_max_diff)
        row_ok = bool(full_ok and masked_ok)
        all_ok = all_ok and row_ok
        rows.append({
            "oi": int(oi), "origin_r0_250": r0,
            "bin50_boundary": boundary, "n_changed_cells": n_changed,
            "full_data_state_m": st_m, "full_data_state_P": st_P,
            "full_data_pred_nll_bitwise": nll_bits,
            "masked_units_checked": len(heldout),
            "masked_all_bitwise": masked_ok,
            "masked_max_abs_diff": masked_max_diff,
            "masked_failures": masked_fail,
            "all_bitwise": row_ok,
        })

    # held-out unit perturbation across all times: j-masked state and
    # predictions invariant; unmasked full-data control changes
    held_rows = []
    all_held_ok = True
    for ui, j in enumerate(heldout):
        Yp = hist50.copy()
        Yp[:, j] = (hist50[:, j].astype(np.int64) * 7 + 29) % 1009
        n_changed = int(np.sum(Yp[:, j] != hist50[:, j]))
        _require(n_changed > 0, "heldout perturbation changed nothing")
        mfin2, Pfin2, ms2, Ps2 = p2.filter_history_masked(
            Yp, params, "poisson", BIN50_DT, [j], return_series=True,
            n_steps=max_boundary)
        orig_ms, orig_Ps = masked_series_cache[j]
        state_m = _bitwise_pair(ms2, orig_ms)
        state_P = _bitwise_pair(Ps2, orig_Ps)
        pmf_checks = []
        pmf_ok = True
        pmf_max_diff = 0.0
        for oi in selected_oi:
            r0 = int(origins_r0_abs[oi])
            boundary = 5 * r0
            seed = MC_SEED_BASE_REAL + int(oi) * MC_SEED_STRIDE
            p1 = b_aggregate_predictive_pmf(
                params, [j], orig_ms[boundary - 1], orig_Ps[boundary - 1],
                BIN50_DT, H250, SUBSTEPS_PER_250, N_GRID, seed, MC_DRAWS)
            p2b = b_aggregate_predictive_pmf(
                params, [j], ms2[boundary - 1], Ps2[boundary - 1],
                BIN50_DT, H250, SUBSTEPS_PER_250, N_GRID, seed, MC_DRAWS)
            bp = _bitwise_pair(p1, p2b)
            pmf_checks.append({"oi": int(oi), **bp})
            if not bp["bitwise_equal"]:
                pmf_ok = False
            if bp.get("max_abs_diff") is not None:
                pmf_max_diff = max(pmf_max_diff, float(bp["max_abs_diff"]))
        row_ok = bool(state_m["bitwise_equal"] and state_P["bitwise_equal"]
                      and pmf_ok)
        all_held_ok = all_held_ok and row_ok
        held_rows.append({
            "heldout_unit": int(j), "n_changed_cells": n_changed,
            "masked_state_series_m": state_m,
            "masked_state_series_P": state_P,
            "derived_pmf_checks": pmf_checks,
            "derived_pmf_max_abs_diff": pmf_max_diff,
            "all_bitwise": row_ok,
        })

    # unmasked control: perturb one held-out unit and verify full-data filter
    j0 = int(heldout[0])
    Yp0 = hist50.copy()
    Yp0[:, j0] = (hist50[:, j0].astype(np.int64) * 7 + 29) % 1009
    _, _, sm_ctrl, sP_ctrl = m6_plds._filter_history(
        Yp0[:max_boundary].astype(np.float64), params, "poisson", BIN50_DT,
        return_series=True)
    ctrl_m = _bitwise_pair(sm_ctrl, sm_full)
    unmasked_changed = bool((not ctrl_m["bitwise_equal"])
                            and float(ctrl_m["max_abs_diff"]) > 0.0)
    pass_all = bool(all_ok and all_held_ok and unmasked_changed)
    return {
        "type": "post_origin_and_heldout_unit_bitwise_perturbation",
        "selected_oi": [int(x) for x in selected_oi],
        "post_origin_rows": rows,
        "post_origin_max_abs_diff": float(max_diff),
        "post_origin_bitwise_all": bool(all_ok),
        "heldout_unit_rows": held_rows,
        "heldout_state_perturbation_invariance": bool(
            all(r["masked_state_series_m"]["bitwise_equal"]
                and r["masked_state_series_P"]["bitwise_equal"]
                for r in held_rows)),
        "heldout_derived_predictions_invariant": bool(
            all(all(x["bitwise_equal"] for x in r["derived_pmf_checks"])
                for r in held_rows)),
        "heldout_all_bitwise": bool(all_held_ok),
        "unmasked_control_changed": unmasked_changed,
        "unmasked_control_max_abs_diff": float(ctrl_m["max_abs_diff"]),
        "pass": pass_all,
    }


# ---------------------------------------------------------------------------
# real cell
# ---------------------------------------------------------------------------

def run_real_cell(animal: str) -> dict:
    load_wave1_protocol()
    p2.load_protocol()
    _require(animal in ANIMALS, f"unknown animal {animal}")
    out_dir = contract.ROOT / CELL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_path = out_dir / f"{animal}_matched_resolution_cell.json"
    npz_path = out_dir / f"{animal}_matched_resolution_scores.npz"
    if cell_path.exists() and npz_path.exists():
        old = json.loads(cell_path.read_text())
        if (old.get("protocol_sha256") == WAVE1_PROTOCOL_SHA256
                and old.get("animal") == animal):
            print(f"[real] skip existing {cell_path}", flush=True)
            return old
    t_all = time.time()

    bin50 = _load_bin50_params(animal)
    params = bin50["params"]
    n_units = int(params["C"].shape[0])
    ref = _load_ref_bin250(animal, n_units)
    origins_r0_abs = ref["origins_r0_abs"]
    heldout = ref["heldout"]
    origins_s = [r // 4 for r in origins_r0_abs]
    for r in origins_r0_abs:
        _require(r % 4 == 0, f"bin250 origin not 250ms-aligned {animal}")
    boundary_indices = [5 * r for r in origins_r0_abs]
    max_boundary = max(boundary_indices)

    panels = _load_real_panels(animal, n_units)
    f50, e50 = panels["fit50"], panels["eval50"]
    hist50 = panels["Y50"]
    Y250 = panels["Y250"]
    _require(hist50.shape[0] == 3600 and Y250.shape[0] == 720,
             "unexpected panel length")

    # ---- full-data bin50 causal filter to every 250ms boundary
    t0 = time.time()
    _, _, sm, sP = m6_plds._filter_history(
        hist50[:max_boundary].astype(np.float64), params, "poisson",
        BIN50_DT, return_series=True)
    t_filter_full = time.time() - t0

    ar_n = np.arange(n_units)
    nll_full = np.empty((len(origins_r0_abs), H250, n_units), dtype=np.float64)
    pmf_sum_dev = 0.0
    t0 = time.time()
    for oi, r0 in enumerate(origins_r0_abs):
        boundary = boundary_indices[oi]
        seed = MC_SEED_BASE_REAL + oi * MC_SEED_STRIDE
        pmf = b_aggregate_predictive_pmf(
            params, ar_n, sm[boundary - 1], sP[boundary - 1],
            BIN50_DT, H250, SUBSTEPS_PER_250, N_GRID, seed, MC_DRAWS)
        _require(np.isfinite(pmf).all(), f"nonfinite pmf full {animal} oi={oi}")
        sum_dev = float(np.max(np.abs(pmf.sum(axis=2) - 1.0)))
        pmf_sum_dev = max(pmf_sum_dev, sum_dev)
        obs = Y250[r0:r0 + H250]
        nll_full[oi] = _nll_from_pmf(pmf, obs, N_GRID)
    t_score_full = time.time() - t0

    # ---- held-out masked variant (secondary)
    masked_series_cache = {}
    nll_masked = np.empty((len(origins_r0_abs), H250, len(heldout)),
                          dtype=np.float64)
    t0 = time.time()
    t_mask_filter = 0.0
    t_mask_score = 0.0
    for ui, j in enumerate(heldout):
        tf0 = time.time()
        mfin_j, Pfin_j, ms_j, Ps_j = p2.filter_history_masked(
            hist50, params, "poisson", BIN50_DT, [j],
            return_series=True, n_steps=max_boundary)
        t_mask_filter += time.time() - tf0
        masked_series_cache[j] = (ms_j, Ps_j)
        ts0 = time.time()
        for oi, r0 in enumerate(origins_r0_abs):
            boundary = boundary_indices[oi]
            seed = MC_SEED_BASE_REAL + oi * MC_SEED_STRIDE
            pmf_j = b_aggregate_predictive_pmf(
                params, [j], ms_j[boundary - 1], Ps_j[boundary - 1],
                BIN50_DT, H250, SUBSTEPS_PER_250, N_GRID, seed, MC_DRAWS)
            obs_j = Y250[r0:r0 + H250, j:j + 1]
            nll_masked[oi, :, ui] = _nll_from_pmf(pmf_j, obs_j, N_GRID)[:, 0]
        t_mask_score += time.time() - ts0
    t_score_masked = time.time() - t0

    # ---- risks and readouts
    risk1_full_all = nll_full[:, :H1S_BINS, :].mean(axis=(0, 1))
    risk2_full_all = nll_full[:, :H250, :].mean(axis=(0, 1))
    risk1_full = risk1_full_all[heldout]
    risk2_full = risk2_full_all[heldout]
    risk1_masked = nll_masked[:, :H1S_BINS, :].mean(axis=(0, 1))
    risk2_masked = nll_masked[:, :H250, :].mean(axis=(0, 1))
    arms_out = {
        "B_aggregate_full_primary": {
            "definition": "bin50 causal filter to 250ms boundaries + 50ms MC "
                          "trajectory rollout (256 draws) + 5x50ms Poisson "
                          "superposition; full-data filter",
            "risk_1s_per_heldout_unit": [float(x) for x in risk1_full],
            "risk_2s_per_heldout_unit": [float(x) for x in risk2_full],
            "risk_1s_mean": float(np.mean(risk1_full)),
            "risk_1s_median": float(np.median(risk1_full)),
            "risk_2s_mean": float(np.mean(risk2_full)),
            "risk_2s_median": float(np.median(risk2_full)),
            "risk_1s_all_units_mean": float(np.mean(risk1_full_all)),
            "risk_1s_all_units_median": float(np.median(risk1_full_all)),
            "per_lag_mean_nll": [float(x) for x in nll_full.mean(axis=(0, 2))],
            "per_origin_mean_1s_nll": [
                float(x) for x in nll_full[:, :H1S_BINS, :].mean(axis=(1, 2))],
            "finite": bool(np.isfinite(nll_full).all()),
        },
        "B_aggregate_masked_secondary": {
            "definition": "same construction using j-masked bin50 causal "
                          "filter per held-out unit",
            "risk_1s_per_heldout_unit": [float(x) for x in risk1_masked],
            "risk_2s_per_heldout_unit": [float(x) for x in risk2_masked],
            "risk_1s_mean": float(np.mean(risk1_masked)),
            "risk_1s_median": float(np.median(risk1_masked)),
            "risk_2s_mean": float(np.mean(risk2_masked)),
            "risk_2s_median": float(np.median(risk2_masked)),
            "per_lag_mean_nll": [float(x) for x in nll_masked.mean(axis=(0, 2))],
            "per_origin_mean_1s_nll": [
                float(x) for x in nll_masked[:, :H1S_BINS, :].mean(axis=(1, 2))],
            "finite": bool(np.isfinite(nll_masked).all()),
        },
    }
    ref_r = ref["arm_risk1"]
    e_mr_full = ref_r["C4"] - risk1_full          # literal protocol formula
    native_adv = risk1_full - ref_r["C4"]         # positive = native 250ms better
    e_mr_c0 = ref_r["C0"] - risk1_full
    e_mr_masked_c3 = ref_r["C3"] - risk1_masked
    e_mr_masked_c0 = ref_r["C0"] - risk1_masked
    e_mr_c3_full = ref_r["C3"] - risk1_full
    e_mr_2s_full = ref["arm_risk2"]["C4"] - risk2_full
    readout = {
        "sign_convention": (
            "risk = 1s NLL (lower is better), as in P2. "
            "E_MR_literal = risk(bin250 native C4) - risk(B_aggregate_full). "
            "native_advantage = risk(B_aggregate_full) - risk(bin250 native C4) "
            "= -E_MR_literal (positive means native 250ms better). "
            "The frozen protocol text's directional branch "
            "'E_MR >= +2e-4 -> bin250_native_better' corresponds to "
            "native_advantage >= +2e-4 under NLL risk."
        ),
        "E_MR_C4_minus_Bagg_full_per_unit": [float(x) for x in e_mr_full],
        "E_MR_C4_minus_Bagg_full": _stats(e_mr_full),
        "E_MR_C4_minus_Bagg_full_mean": float(np.mean(e_mr_full)),
        "E_MR_C4_minus_Bagg_full_median": float(np.median(e_mr_full)),
        "native_advantage_Bagg_minus_C4_per_unit": [float(x) for x in native_adv],
        "native_advantage_Bagg_minus_C4": _stats(native_adv),
        "C0_minus_Bagg_full_per_unit": [float(x) for x in e_mr_c0],
        "C0_minus_Bagg_full": _stats(e_mr_c0),
        "C0_minus_Bagg_full_mean": float(np.mean(e_mr_c0)),
        "C0_minus_Bagg_full_median": float(np.median(e_mr_c0)),
        "C3_minus_Bagg_full": _stats(e_mr_c3_full),
        "C4_minus_Bagg_full_2s": _stats(e_mr_2s_full),
        "heldout_masked_secondary": {
            "E_MR_C3_minus_Bagg_masked_per_unit": [float(x) for x in e_mr_masked_c3],
            "E_MR_C3_minus_Bagg_masked": _stats(e_mr_masked_c3),
            "C0_minus_Bagg_masked": _stats(e_mr_masked_c0),
            "C4_minus_Bagg_masked": _stats(ref_r["C4"] - risk1_masked),
        },
    }

    # ---- gates
    p2_proto_sha = _sha_file(contract.ROOT / p2.PROTOCOL_PATH)
    g_data = {
        "protocol_sha_verified": True,
        "protocol_recalculated_sha256": _sha_file(contract.ROOT / WAVE1_PROTOCOL_PATH),
        "p2_protocol_sha_verified": bool(p2_proto_sha == p2.PROTOCOL_SHA256),
        "p2_protocol_recalculated_sha256": p2_proto_sha,
        "bin50_artifacts": bin50["provenance"],
        "panels": panels["files"],
        "bin250_equals_sum5_bin50": bool(panels["bin250_equals_sum5_bin50"]),
        "reference_json": ref["json_path"],
        "reference_json_sha256": ref["json_sha256"],
        "reference_npz": ref["npz_path"],
        "reference_npz_sha256": ref["npz_sha256"],
        "n_units": n_units,
        "panel_shapes": {
            "bin50_fit": list(f50.shape), "bin50_eval": list(e50.shape),
            "bin250_fit": list(panels["fit250"].shape),
            "bin250_eval": list(panels["eval250"].shape),
        },
        "pass": bool(bin50["provenance"]["plds_fit_sha_verified"]
                     and panels["bin250_equals_sum5_bin50"]
                     and p2_proto_sha == p2.PROTOCOL_SHA256),
    }
    g_cross = {
        **ref["crosscheck"],
        "origins_grid_identical": True,
        "heldout_selection_identical": True,
        "reference_arms_used": ["C0", "C1", "C2", "C3", "C4"],
        "pass": bool(ref["crosscheck"]["bitwise_all"]),
    }
    t0 = time.time()
    g_causal = gate_causal_real(
        hist50, params, origins_r0_abs, Y250, heldout,
        nll_full, nll_masked, sm, sP, masked_series_cache,
        selected_oi=[0, 23, 47])
    t_causal = time.time() - t0
    g_mask = p2.gate_mask_synthetic()
    finite_ok = bool(
        np.isfinite(nll_full).all() and np.isfinite(nll_masked).all()
        and np.isfinite(pmf_sum_dev) and pmf_sum_dev < 1e-9
        and all(np.isfinite(params[k]).all()
                for k in ("A", "Q", "C", "b", "mu0", "V0"))
        and np.isfinite(sm).all() and np.isfinite(sP).all()
    )
    g_fin = {
        "nll_full_finite": bool(np.isfinite(nll_full).all()),
        "nll_masked_finite": bool(np.isfinite(nll_masked).all()),
        "params_finite": bool(all(np.isfinite(params[k]).all()
                                  for k in ("A", "Q", "C", "b", "mu0", "V0"))),
        "filter_series_finite": bool(np.isfinite(sm).all() and np.isfinite(sP).all()),
        "pmf_max_row_sum_deviation": float(pmf_sum_dev),
        "pass": finite_ok,
    }

    # ---- persist score arrays
    np.savez_compressed(
        npz_path,
        origins_r0_abs=np.asarray(origins_r0_abs, dtype=np.int64),
        origins_s=np.asarray(origins_s, dtype=np.int64),
        bin50_boundary_indices=np.asarray(boundary_indices, dtype=np.int64),
        bin50_state_indices=np.asarray([b - 1 for b in boundary_indices],
                                       dtype=np.int64),
        heldout_indices=np.asarray(heldout, dtype=np.int64),
        nll_B_agg_full=nll_full,
        nll_B_agg_masked=nll_masked,
        risk1_B_agg_full_all=risk1_full_all,
        risk1_B_agg_full=risk1_full,
        risk2_B_agg_full=risk2_full,
        risk1_B_agg_masked=risk1_masked,
        risk2_B_agg_masked=risk2_masked,
        ref_risk1_C0=ref_r["C0"], ref_risk1_C1=ref_r["C1"],
        ref_risk1_C2=ref_r["C2"], ref_risk1_C3=ref_r["C3"],
        ref_risk1_C4=ref_r["C4"],
    )
    npz_sha = _sha_file(npz_path)

    out = {
        "schema": "magi_hg.wave1.matched_resolution.real_cell.v1",
        "protocol_sha256": WAVE1_PROTOCOL_SHA256,
        "protocol_recalculated_sha256": _sha_file(contract.ROOT / WAVE1_PROTOCOL_PATH),
        "p2_protocol_sha256": p2.PROTOCOL_SHA256,
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "animal": animal,
        "geometry": {
            "scoring_resolution": "bin250",
            "bin250_dt": BIN250_DT,
            "horizon_bins": H250,
            "n_origins": len(origins_r0_abs),
            "origins_r0_abs": origins_r0_abs,
            "origins_s": origins_s,
            "bin50_dt": BIN50_DT,
            "bin50_substeps_per_250ms": SUBSTEPS_PER_250,
            "bin50_filter_steps": max_boundary,
            "bin50_boundary_indices": boundary_indices,
            "mc_draws": MC_DRAWS,
            "n_grid": N_GRID,
            "mc_seed_base": MC_SEED_BASE_REAL,
            "mc_seed_stride": MC_SEED_STRIDE,
            "mc_seed_per_origin": [
                MC_SEED_BASE_REAL + oi * MC_SEED_STRIDE
                for oi in range(len(origins_r0_abs))],
            "mc_construction": (
                "boundary posterior z0~N(m,P); 40 sequential 50ms steps "
                "z<-A z + chol(Q) eps (256 trajectory draws); 5x50ms rates "
                "summed per 250ms bin; Poisson superposition conditional on "
                "trajectory; mixture over 256 draws on grid 0..200 with tail "
                "bin {N>=200} via m6_plds._mixture_pmf"
            ),
        },
        "heldout_indices": heldout,
        "heldout_selection": "from archived P2 bin250 cell; verified equal "
                             "np.random.default_rng(4242).permutation(n)[:12]",
        "reference_arms": {
            arm: {
                "risk_1s_per_heldout_unit": ref["cell"]["arms"][arm]["risk_1s_per_heldout_unit"],
                "risk_1s_mean": ref["cell"]["arms"][arm]["risk_1s_mean"],
                "risk_1s_median": ref["cell"]["arms"][arm]["risk_1s_median"],
            } for arm in ("C0", "C1", "C2", "C3", "C4")
        },
        "arms": arms_out,
        "readout": readout,
        "finite_all": finite_ok,
        "gates": {
            "G-DATA": g_data,
            "G-CAUSAL": g_causal,
            "G-FIN": g_fin,
            "G-MASK_synthetic": g_mask,
            "G-CROSSCHECK": g_cross,
        },
        "score_seconds": {
            "full_data_filter": round(t_filter_full, 3),
            "full_data_aggregate_score": round(t_score_full, 3),
            "masked_filter_total": round(t_mask_filter, 3),
            "masked_aggregate_score": round(t_mask_score, 3),
            "masked_total": round(t_score_masked, 3),
            "causal_gate": round(t_causal, 3),
        },
        "cell_npz_path": str(npz_path.relative_to(contract.ROOT)),
        "cell_npz_sha256": npz_sha,
        "seconds": round(time.time() - t_all, 2),
    }
    _write_json(cell_path, out)
    print(
        f"[real] {animal} E_MR(C4-Bagg) mean={readout['E_MR_C4_minus_Bagg_full_mean']:+.6e} "
        f"med={readout['E_MR_C4_minus_Bagg_full_median']:+.6e} "
        f"native_adv mean={readout['native_advantage_Bagg_minus_C4']['mean']:+.6e} "
        f"C0-Bagg mean={readout['C0_minus_Bagg_full_mean']:+.6e} "
        f"gates data={g_data['pass']} causal={g_causal['pass']} "
        f"fin={g_fin['pass']} cross={g_cross['pass']} ({out['seconds']}s) -> {cell_path}",
        flush=True)
    return out


# ---------------------------------------------------------------------------
# simulation calibration (S_PLDS, seeds 101/202/303)
# ---------------------------------------------------------------------------

def _plds_refine_50ms(truth250: dict) -> dict:
    """Time-consistent 50ms refinement of a 250ms PLDS truth.

    A50 = A250^(1/5); Q50 solves Q250 = sum_{j=0}^{4} A50^j Q50 (A50^T)^j.
    """
    A250 = _as64(truth250["A"])
    Q250 = _as64(truth250["Q"])
    A50c = sla.expm(sla.logm(A250) / 5.0)
    _require(np.max(np.abs(np.imag(A50c))) < 1e-10,
             "5th-root refinement produced non-real A50")
    A50 = np.real(A50c)
    k = A50.shape[0]
    K = np.zeros((k * k, k * k), dtype=np.float64)
    Ak = np.eye(k)
    for _ in range(5):
        K += np.kron(Ak, Ak)
        Ak = Ak @ A50
    q50 = np.linalg.solve(K, Q250.reshape(-1, order="F")).reshape(k, k, order="F")
    q50 = 0.5 * (q50 + q50.T)
    cov = np.zeros_like(Q250)
    Ak = np.eye(k)
    for _ in range(5):
        cov += Ak @ q50 @ Ak.T
        Ak = Ak @ A50
    return {
        "A50": A50, "Q50": q50,
        "params50": {"A": A50, "Q": q50, "C": _as64(truth250["C"]),
                     "b": _as64(truth250["b"]), "mu0": _as64(truth250["mu0"]),
                     "V0": _as64(truth250["V0"])},
        "A50_power5_max_abs_diff": float(np.max(np.abs(np.linalg.matrix_power(A50, 5) - A250))),
        "Q50_five_step_cov_max_abs_diff": float(np.max(np.abs(cov - Q250))),
        "Q50_min_eig": float(np.linalg.eigvalsh(q50).min()),
    }


def _native_c0_c4_nll(Yfit, Yev, params, origins_r0, dt,
                      mc_seed_base, mc_seed_stride) -> dict:
    """Native 250ms C0 and C4 NLL arrays (for sim calibration)."""
    Yfit = np.asarray(Yfit, dtype=np.int64)
    Yev = np.asarray(Yev, dtype=np.int64)
    hist_full = np.vstack([Yfit, Yev])
    n = hist_full.shape[1]
    ar_n = np.arange(n)
    O = len(origins_r0)
    H = H250
    rates = Yfit.mean(axis=0) / float(dt)
    h0_pmf = v3.poisson_homogeneous_pmf(rates, dt, N_GRID)
    nll_C0 = np.empty((O, H, n), dtype=np.float64)
    max_r0 = int(max(origins_r0))
    _, _, sm, sP = m6_plds._filter_history(
        hist_full[:max_r0].astype(np.float64), params, "poisson", dt,
        return_series=True)
    nll_C4 = np.empty((O, H, n), dtype=np.float64)
    for oi, r0 in enumerate(origins_r0):
        obs = hist_full[int(r0):int(r0) + H]
        capped = np.minimum(obs, N_GRID)
        for b in range(H):
            nll_C0[oi, b] = -np.log(np.maximum(h0_pmf[ar_n, capped[b]], 1e-300))
        seed = int(mc_seed_base) + oi * int(mc_seed_stride)
        res = m6_plds.predictive_count_pmf(
            {"params": params, "z_mean": sm[int(r0) - 1][None, :],
             "z_var": sP[int(r0) - 1][None, :, :], "arm": "poisson", "dt": dt},
            None, H, N_GRID, seed, MC_DRAWS)
        for b in range(H):
            nll_C4[oi, b] = -np.log(
                np.maximum(res[b, ar_n, capped[b]], 1e-300))
    return {"C0": nll_C0, "C4": nll_C4}


def _score_bagg_sim(fit50_params, Y50, Y250, origins_r0, mc_seed_base,
                    mc_seed_stride) -> dict:
    n = Y250.shape[1]
    ar_n = np.arange(n)
    max_boundary = 5 * max(int(r) for r in origins_r0)
    _, _, sm, sP = m6_plds._filter_history(
        Y50[:max_boundary].astype(np.float64), fit50_params, "poisson",
        BIN50_DT, return_series=True)
    nll = np.empty((len(origins_r0), H250, n), dtype=np.float64)
    for oi, r0 in enumerate(origins_r0):
        boundary = 5 * int(r0)
        seed = int(mc_seed_base) + oi * int(mc_seed_stride)
        pmf = b_aggregate_predictive_pmf(
            fit50_params, ar_n, sm[boundary - 1], sP[boundary - 1],
            BIN50_DT, H250, SUBSTEPS_PER_250, N_GRID, seed, MC_DRAWS)
        nll[oi] = _nll_from_pmf(pmf, Y250[int(r0):int(r0) + H250], N_GRID)
    return {"nll": nll}


def run_sim_cell(seed: int) -> dict:
    load_wave1_protocol()
    p2.load_protocol()
    _require(int(seed) in SIM_SEEDS, f"seed {seed} not frozen {SIM_SEEDS}")
    out_dir = contract.ROOT / CELL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_path = out_dir / f"sim_{SIM_TRUTH}_s{int(seed)}_matched_resolution_cell.json"
    npz_path = out_dir / f"sim_{SIM_TRUTH}_s{int(seed)}_matched_resolution_scores.npz"
    if cell_path.exists() and npz_path.exists():
        old = json.loads(cell_path.read_text())
        if (old.get("protocol_sha256") == WAVE1_PROTOCOL_SHA256
                and int(old.get("seed", -1)) == int(seed)):
            print(f"[sim] skip existing {cell_path}", flush=True)
            return old
    t_all = time.time()
    seed = int(seed)

    # 1) regenerate archived P2 S_PLDS 250ms panel and verify SHA
    gen_meta, Y250_arch = p2._sim_generate(SIM_TRUTH, seed)
    Y250_arch = np.asarray(Y250_arch, dtype=np.int64)
    panel_sha = _sha_bytes(Y250_arch.tobytes())
    arch_path = contract.ROOT / P2_SIM_DIR / f"sim_{SIM_TRUTH}_s{seed}.json"
    _require(arch_path.exists(), f"missing archived sim cell {arch_path}")
    arch_cell = json.loads(arch_path.read_text())
    _require(arch_cell.get("truth") == SIM_TRUTH
             and int(arch_cell.get("seed")) == seed,
             "archived sim cell identity mismatch")
    _require(panel_sha == arch_cell.get("panel_sha256"),
             f"S_PLDS panel SHA mismatch seed {seed}: {panel_sha}")

    # 2) reproduce archived P2 native bin250 arms bitwise
    dt = 0.25
    T_FIT = int(p2.SIM_GEOMETRY["t_fit_bins"])
    Yfit = Y250_arch[:T_FIT]
    Yev = Y250_arch[T_FIT:]
    hrng = np.random.default_rng(p2.HELDOUT_SEED)
    heldout = [int(x) for x in hrng.permutation(20).tolist()[:p2.HELDOUT_N]]
    origins_r0 = [int(440 + oi * 8) for oi in range(24)]
    emcfg = {"max_iterations": 50, "rel_tol": 1e-5}
    t0 = time.time()
    fit250 = m6_plds.fit_plds(
        Yfit.astype(np.float64), 4, dt, "poisson", emcfg,
        np.random.default_rng(seed + 13))
    fit250_seconds = time.time() - t0
    mc_seed_base_sim = seed * 1000 + 17
    scored250 = p2.score_panel(
        Yfit, Yev, fit250["params"], heldout, origins_r0, dt, 4, H250,
        N_GRID, MC_DRAWS, mc_seed_base_sim, MC_SEED_STRIDE)
    summ250 = p2.summarize_scores(scored250, dt, H250)
    arch_checks = {}
    arch_ok = True
    for arm in ("C0", "C1", "C2", "C3", "C4"):
        ours = np.asarray(summ250["arms"][arm]["risk_1s_per_heldout_unit"])
        arch_r = np.asarray(arch_cell["arms"][arm]["risk_1s_per_heldout_unit"],
                            dtype=np.float64)
        bit = _bitwise_pair(ours, arch_r)
        mean_eq = bool(float(summ250["arms"][arm]["risk_1s_mean"])
                       == float(arch_cell["arms"][arm]["risk_1s_mean"]))
        med_eq = bool(float(summ250["arms"][arm]["risk_1s_median"])
                      == float(arch_cell["arms"][arm]["risk_1s_median"]))
        ok = bool(bit["bitwise_equal"] and mean_eq and med_eq)
        arch_ok = arch_ok and ok
        arch_checks[arm] = {
            "risk1_bitwise": bit, "risk1_mean_exact": mean_eq,
            "risk1_median_exact": med_eq,
        }
    nll250_C0 = scored250["nll"]["C0"]
    nll250_C4 = scored250["nll"]["C4"]
    risk1_C4_all = nll250_C4[:, :H1S_BINS, :].mean(axis=(0, 1))
    risk1_C0_all = nll250_C0[:, :H1S_BINS, :].mean(axis=(0, 1))

    # 3) companion 50ms panel by equal-probability multinomial thinning of the
    #    archived 250ms counts (valid 50ms Poisson thinning of S_PLDS truth)
    t0 = time.time()
    rng_split = np.random.default_rng(seed + 211)
    Y50_split = np.zeros((3600, 20), dtype=np.int64)
    probs = [0.2, 0.2, 0.2, 0.2, 0.2]
    for t in range(720):
        for u in range(20):
            c = int(Y250_arch[t, u])
            if c > 0:
                Y50_split[5 * t:5 * t + 5, u] = rng_split.multinomial(c, probs)
    _require(np.array_equal(Y50_split.reshape(720, 5, 20).sum(axis=1),
                            Y250_arch),
             "split50 sum does not equal archived panel")
    split_sha = _sha_bytes(Y50_split.tobytes())
    t_split = time.time() - t0

    t0 = time.time()
    fit50_split = m6_plds.fit_plds(
        Y50_split[:2200].astype(np.float64), 4, BIN50_DT, "poisson",
        emcfg, np.random.default_rng(seed + 13))
    fit50_split_seconds = time.time() - t0
    bagg_split = _score_bagg_sim(
        fit50_split["params"], Y50_split, Y250_arch, origins_r0,
        mc_seed_base_sim, MC_SEED_STRIDE)
    nll50_split = bagg_split["nll"]
    risk1_B_split_all = nll50_split[:, :H1S_BINS, :].mean(axis=(0, 1))
    risk1_B_split = risk1_B_split_all[heldout]
    risk1_C4 = risk1_C4_all[heldout]
    risk1_C0 = risk1_C0_all[heldout]

    def _metrics(rC4, rC0, rB):
        e_lit = rC4 - rB
        adv = rB - rC4
        c0b = rC0 - rB
        return {
            "E_MR_literal_C4_minus_Bagg_mean": float(np.mean(e_lit)),
            "E_MR_literal_C4_minus_Bagg_median": float(np.median(e_lit)),
            "native_advantage_Bagg_minus_C4_mean": float(np.mean(adv)),
            "native_advantage_Bagg_minus_C4_median": float(np.median(adv)),
            "C0_minus_Bagg_mean": float(np.mean(c0b)),
            "C0_minus_Bagg_median": float(np.median(c0b)),
            "per_unit_E_MR_C4_minus_Bagg": [float(x) for x in e_lit],
            "risk_C4_mean": float(np.mean(rC4)),
            "risk_C0_mean": float(np.mean(rC0)),
            "risk_Bagg_mean": float(np.mean(rB)),
        }

    split_metrics_held = _metrics(risk1_C4, risk1_C0, risk1_B_split)
    split_metrics_all = _metrics(risk1_C4_all, risk1_C0_all, risk1_B_split_all)

    # 4) secondary sensitivity: time-consistent 50ms refinement of the same
    #    S_PLDS truth, aggregate 5x50ms -> 250ms, fit both resolutions
    rng_truth = np.random.default_rng(seed)
    truth250 = a2bin250._plds_truth(rng_truth)
    refine = _plds_refine_50ms(truth250)
    Y50_ref, _ = v3.simulate_plds(refine["params50"], 3600, BIN50_DT, seed + 107)
    Y50_ref = np.asarray(Y50_ref, dtype=np.int64)
    Y250_ref = Y50_ref.reshape(720, 5, 20).sum(axis=1).astype(np.int64)
    ref_fine_sha = _sha_bytes(Y50_ref.tobytes())
    ref_coarse_sha = _sha_bytes(Y250_ref.tobytes())
    t0 = time.time()
    fit50_ref = m6_plds.fit_plds(
        Y50_ref[:2200].astype(np.float64), 4, BIN50_DT, "poisson",
        emcfg, np.random.default_rng(seed + 13))
    fit50_ref_seconds = time.time() - t0
    t0 = time.time()
    fit250_ref = m6_plds.fit_plds(
        Y250_ref[:440].astype(np.float64), 4, dt, "poisson",
        emcfg, np.random.default_rng(seed + 13))
    fit250_ref_seconds = time.time() - t0
    native_ref = _native_c0_c4_nll(
        Y250_ref[:440], Y250_ref[440:], fit250_ref["params"], origins_r0,
        dt, mc_seed_base_sim, MC_SEED_STRIDE)
    nll_ref_C4 = native_ref["C4"]
    nll_ref_C0 = native_ref["C0"]
    bagg_ref = _score_bagg_sim(
        fit50_ref["params"], Y50_ref, Y250_ref, origins_r0,
        mc_seed_base_sim, MC_SEED_STRIDE)
    nll_ref_B = bagg_ref["nll"]
    risk1_ref_C4_all = nll_ref_C4[:, :H1S_BINS, :].mean(axis=(0, 1))
    risk1_ref_C0_all = nll_ref_C0[:, :H1S_BINS, :].mean(axis=(0, 1))
    risk1_ref_B_all = nll_ref_B[:, :H1S_BINS, :].mean(axis=(0, 1))
    refine_metrics_held = _metrics(
        risk1_ref_C4_all[heldout], risk1_ref_C0_all[heldout],
        risk1_ref_B_all[heldout])
    refine_metrics_all = _metrics(
        risk1_ref_C4_all, risk1_ref_C0_all, risk1_ref_B_all)

    np.savez_compressed(
        npz_path,
        origins_r0=origins_r0, heldout_indices=heldout,
        nll_arch_C0=nll250_C0, nll_arch_C4=nll250_C4,
        nll_split50_Bagg=nll50_split,
        nll_ref_C0=nll_ref_C0, nll_ref_C4=nll_ref_C4,
        nll_ref_Bagg=nll_ref_B,
        risk1_split_Bagg_all=risk1_B_split_all,
        risk1_ref_Bagg_all=risk1_ref_B_all,
    )
    npz_sha = _sha_file(npz_path)
    out = {
        "schema": "magi_hg.wave1.matched_resolution.sim_cell.v1",
        "protocol_sha256": WAVE1_PROTOCOL_SHA256,
        "protocol_recalculated_sha256": _sha_file(contract.ROOT / WAVE1_PROTOCOL_PATH),
        "p2_protocol_sha256": p2.PROTOCOL_SHA256,
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "truth": SIM_TRUTH,
        "seed": seed,
        "archived_sim_cell_path": str(arch_path.relative_to(contract.ROOT)),
        "archived_sim_cell_sha256": _sha_file(arch_path),
        "archived_panel_sha256": arch_cell["panel_sha256"],
        "regenerated_panel_sha256": panel_sha,
        "panel_sha_match": bool(panel_sha == arch_cell["panel_sha256"]),
        "generator": gen_meta,
        "geometry": {
            "bin250_dt": dt, "t_fit_bins": T_FIT, "t_eval_bins": 280,
            "n_units": 20, "n_origins": 24, "origin_r0": origins_r0,
            "horizon_bins": H250, "heldout_indices": heldout,
            "mc_seed_base": mc_seed_base_sim, "mc_seed_stride": MC_SEED_STRIDE,
            "bin50_dt": BIN50_DT, "bin50_substeps_per_250ms": SUBSTEPS_PER_250,
        },
        "p2_native_reproduction": {
            "fit_em_iterations": int(fit250["em_iterations"]),
            "fit_converged": bool(fit250["converged"]),
            "fit_seconds": round(float(fit250_seconds), 3),
            "arms": arch_checks,
            "bitwise_all": bool(arch_ok),
            "pass": bool(arch_ok),
        },
        "calibration_p2_panel_split50": {
            "description": "archived P2 S_PLDS 250ms panel regenerated SHA-identical; "
                           "companion 50ms panel by equal-probability multinomial "
                           "thinning of each 250ms count into five 50ms bins; "
                           "bin50 PLDS fit on first 2200 bins; B-Aggregate scored "
                           "on the archived 250ms panel origins",
            "split_rng_seed": seed + 211,
            "split_probs": probs,
            "split50_panel_sha256": split_sha,
            "sum5_equals_archived_panel": True,
            "fit50": {
                "em_iterations": int(fit50_split["em_iterations"]),
                "converged": bool(fit50_split["converged"]),
                "seconds": round(float(fit50_split_seconds), 3),
            },
            "seconds_split": round(float(t_split), 3),
            "heldout_metrics": split_metrics_held,
            "all_units_metrics": split_metrics_all,
        },
        "calibration_time_consistent_refinement": {
            "description": "S_PLDS truth params (same seed) refined to 50ms: "
                           "A50=A250^(1/5), Q50 solves 5-step covariance=Q250; "
                           "50ms counts simulated (3600x20) and summed 5->1 to "
                           "250ms; bin50 and bin250 PLDS each fit natively",
            "A50_power5_max_abs_diff": refine["A50_power5_max_abs_diff"],
            "Q50_five_step_cov_max_abs_diff": refine["Q50_five_step_cov_max_abs_diff"],
            "Q50_min_eig": refine["Q50_min_eig"],
            "simulate_plds_seed_fine": seed + 107,
            "fine_panel_sha256": ref_fine_sha,
            "coarse_panel_sha256": ref_coarse_sha,
            "fit50": {
                "em_iterations": int(fit50_ref["em_iterations"]),
                "converged": bool(fit50_ref["converged"]),
                "seconds": round(float(fit50_ref_seconds), 3),
            },
            "fit250": {
                "em_iterations": int(fit250_ref["em_iterations"]),
                "converged": bool(fit250_ref["converged"]),
                "seconds": round(float(fit250_ref_seconds), 3),
            },
            "heldout_metrics": refine_metrics_held,
            "all_units_metrics": refine_metrics_all,
        },
        "finite_all": bool(
            np.isfinite(nll50_split).all() and np.isfinite(nll250_C4).all()
            and np.isfinite(nll_ref_C4).all() and np.isfinite(nll_ref_B).all()),
        "cell_npz_path": str(npz_path.relative_to(contract.ROOT)),
        "cell_npz_sha256": npz_sha,
        "seconds": round(time.time() - t_all, 2),
    }
    _write_json(cell_path, out)
    print(
        f"[sim] {SIM_TRUTH} s{seed} panel_sha_match={panel_sha == arch_cell['panel_sha256']} "
        f"p2_native_bitwise={arch_ok} split50 native_adv={split_metrics_held['native_advantage_Bagg_minus_C4_mean']:+.6e} "
        f"refine native_adv={refine_metrics_held['native_advantage_Bagg_minus_C4_mean']:+.6e} "
        f"({out['seconds']}s) -> {cell_path}",
        flush=True)
    return out


def sim_aggregate() -> dict:
    load_wave1_protocol()
    rows = {}
    files = {}
    for seed in SIM_SEEDS:
        p = contract.ROOT / CELL_DIR / f"sim_{SIM_TRUTH}_s{seed}_matched_resolution_cell.json"
        _require(p.exists(), f"missing sim cell {p}")
        c = json.loads(p.read_text())
        _require(c.get("protocol_sha256") == WAVE1_PROTOCOL_SHA256,
                 f"sim cell protocol sha mismatch {p}")
        _require(c.get("truth") == SIM_TRUTH and int(c.get("seed")) == int(seed),
                 f"sim cell identity mismatch {p}")
        _require(c.get("panel_sha_match") is True,
                 f"sim cell panel sha mismatch {p}")
        _require(c["p2_native_reproduction"]["pass"] is True,
                 f"sim cell p2 reproduction failed {p}")
        _require(c.get("finite_all") is True, f"sim cell nonfinite {p}")
        rows[seed] = c
        files[str(p.relative_to(contract.ROOT))] = _sha_file(p)

    def _collect(variant_key, field):
        vals = []
        for seed in SIM_SEEDS:
            vals.append(float(rows[seed][variant_key]["heldout_metrics"][field]))
        return vals

    variants = {
        "p2_panel_split50": "calibration_p2_panel_split50",
        "time_consistent_refinement": "calibration_time_consistent_refinement",
    }
    summary_variants = {}
    for name, key in variants.items():
        per_seed = {}
        for seed in SIM_SEEDS:
            mh = rows[seed][key]["heldout_metrics"]
            ma = rows[seed][key]["all_units_metrics"]
            per_seed[str(seed)] = {
                "heldout": {
                    "E_MR_literal_C4_minus_Bagg_mean": mh["E_MR_literal_C4_minus_Bagg_mean"],
                    "E_MR_literal_C4_minus_Bagg_median": mh["E_MR_literal_C4_minus_Bagg_median"],
                    "native_advantage_Bagg_minus_C4_mean": mh["native_advantage_Bagg_minus_C4_mean"],
                    "native_advantage_Bagg_minus_C4_median": mh["native_advantage_Bagg_minus_C4_median"],
                    "C0_minus_Bagg_mean": mh["C0_minus_Bagg_mean"],
                    "C0_minus_Bagg_median": mh["C0_minus_Bagg_median"],
                    "risk_C4_mean": mh["risk_C4_mean"],
                    "risk_C0_mean": mh["risk_C0_mean"],
                    "risk_Bagg_mean": mh["risk_Bagg_mean"],
                },
                "all_units": {
                    "E_MR_literal_C4_minus_Bagg_mean": ma["E_MR_literal_C4_minus_Bagg_mean"],
                    "native_advantage_Bagg_minus_C4_mean": ma["native_advantage_Bagg_minus_C4_mean"],
                    "C0_minus_Bagg_mean": ma["C0_minus_Bagg_mean"],
                },
            }
        adv = np.asarray(_collect(key, "native_advantage_Bagg_minus_C4_mean"))
        e_lit = np.asarray(_collect(key, "E_MR_literal_C4_minus_Bagg_mean"))
        adv_med = np.asarray([rows[s][key]["heldout_metrics"]["native_advantage_Bagg_minus_C4_median"]
                              for s in SIM_SEEDS])
        c0b = np.asarray(_collect(key, "C0_minus_Bagg_mean"))
        summary_variants[name] = {
            "cell_key": key,
            "per_seed_heldout": per_seed,
            "median_seeds_native_advantage_mean": float(np.median(adv)),
            "mean_seeds_native_advantage_mean": float(np.mean(adv)),
            "median_seeds_native_advantage_median": float(np.median(adv_med)),
            "median_seeds_E_MR_literal_mean": float(np.median(e_lit)),
            "median_seeds_C0_minus_Bagg_mean": float(np.median(c0b)),
            "aggregation_loss_floor_nats_per_bin_abs": float(np.median(np.abs(adv))),
        }
    doc = {
        "schema": "magi_hg.wave1.matched_resolution.sim_calibration.v1",
        "protocol_sha256": WAVE1_PROTOCOL_SHA256,
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "truth": SIM_TRUTH,
        "seeds": list(SIM_SEEDS),
        "variants": summary_variants,
        "primary_floor_reference": "p2_panel_split50",
        "cell_files": files,
    }
    _write_json(contract.ROOT / CELL_DIR / "sim_calibration_summary.json", doc)
    return doc


# ---------------------------------------------------------------------------
# aggregate real cells -> wave1_matched_resolution_score.json
# ---------------------------------------------------------------------------

def _classify_cohort(per_animal: dict) -> dict:
    vals_mean = np.asarray([
        per_animal[a]["E_MR_C4_minus_Bagg_full_mean"] for a in ANIMALS
    ], dtype=np.float64)
    vals_med = np.asarray([
        per_animal[a]["E_MR_C4_minus_Bagg_full_median"] for a in ANIMALS
    ], dtype=np.float64)
    c0_mean = np.asarray([
        per_animal[a]["C0_minus_Bagg_full_mean"] for a in ANIMALS
    ], dtype=np.float64)
    c0_med = np.asarray([
        per_animal[a]["C0_minus_Bagg_full_median"] for a in ANIMALS
    ], dtype=np.float64)
    native_adv_mean = -vals_mean
    native_adv_med = -vals_med

    primary_med = float(np.median(vals_mean))
    secondary_med = float(np.median(vals_med))
    native_adv_primary_med = float(np.median(native_adv_mean))
    native_adv_secondary_med = float(np.median(native_adv_med))
    c0_primary_med = float(np.median(c0_mean))
    c0_secondary_med = float(np.median(c0_med))

    def _branch(native_adv_med_val, e_lit_med_val, c0_adv_med_val):
        # semantic protocol branches with NLL risk (lower is better):
        # B_aggregate not better than C0 -> no_coarse_info
        # B_aggregate materially worse than native C4 -> bin250_native_better
        # otherwise within +/- ceiling (or Bagg better) -> information_equivalent
        if c0_adv_med_val <= 0.0:
            return "no_coarse_info"
        if native_adv_med_val >= CEILING:
            return "bin250_native_better"
        if abs(e_lit_med_val) <= CEILING:
            return "information_equivalent"
        if native_adv_med_val <= -CEILING:
            return "information_equivalent"
        return "information_equivalent"

    branch_primary = _branch(native_adv_primary_med, primary_med, c0_primary_med)
    branch_secondary = _branch(native_adv_secondary_med, secondary_med, c0_secondary_med)
    return {
        "primary_stat": "per animal E_MR = mean over 12 heldout units; cohort = median (and mean) over 7 animals",
        "secondary_stat": "per animal E_MR = median over 12 heldout units; cohort = median (and mean) over 7 animals",
        "per_animal_E_MR_mean_vector": {a: float(v) for a, v in zip(ANIMALS, vals_mean)},
        "per_animal_E_MR_median_vector": {a: float(v) for a, v in zip(ANIMALS, vals_med)},
        "per_animal_C0_minus_Bagg_mean_vector": {a: float(v) for a, v in zip(ANIMALS, c0_mean)},
        "per_animal_C0_minus_Bagg_median_vector": {a: float(v) for a, v in zip(ANIMALS, c0_med)},
        "primary_cohort": {
            "E_MR_literal_mean": float(np.mean(vals_mean)),
            "E_MR_literal_median": primary_med,
            "native_advantage_mean": float(np.mean(native_adv_mean)),
            "native_advantage_median": native_adv_primary_med,
            "C0_minus_Bagg_mean": float(np.mean(c0_mean)),
            "C0_minus_Bagg_median": c0_primary_med,
            "n_positive_E_MR_literal": int(np.sum(vals_mean > 0.0)),
            "n_negative_E_MR_literal": int(np.sum(vals_mean < 0.0)),
            "wilcoxon_native_adv_greater": _wilcoxon_one_sided_greater(native_adv_mean),
            "wilcoxon_C0_minus_Bagg_greater": _wilcoxon_one_sided_greater(c0_mean),
            "branch": branch_primary,
        },
        "secondary_cohort": {
            "E_MR_literal_mean": float(np.mean(vals_med)),
            "E_MR_literal_median": secondary_med,
            "native_advantage_mean": float(np.mean(native_adv_med)),
            "native_advantage_median": native_adv_secondary_med,
            "C0_minus_Bagg_mean": float(np.mean(c0_med)),
            "C0_minus_Bagg_median": c0_secondary_med,
            "n_positive_E_MR_literal": int(np.sum(vals_med > 0.0)),
            "n_negative_E_MR_literal": int(np.sum(vals_med < 0.0)),
            "wilcoxon_native_adv_greater": _wilcoxon_one_sided_greater(native_adv_med),
            "wilcoxon_C0_minus_Bagg_greater": _wilcoxon_one_sided_greater(c0_med),
            "branch": branch_secondary,
        },
        "branch_primary": branch_primary,
        "branch_secondary": branch_secondary,
        "branch_agreement": bool(branch_primary == branch_secondary),
        "ceiling": CEILING,
    }


def real_aggregate() -> dict:
    proto = load_wave1_protocol()
    p2.load_protocol()
    files = {}
    per_animal = {}
    cells = {}
    all_gates = {"G-DATA": [], "G-CAUSAL": [], "G-FIN": [], "G-CROSSCHECK": []}
    for animal in ANIMALS:
        p = contract.ROOT / CELL_DIR / f"{animal}_matched_resolution_cell.json"
        npzp = contract.ROOT / CELL_DIR / f"{animal}_matched_resolution_scores.npz"
        _require(p.exists() and npzp.exists(), f"missing real cell {p}")
        c = json.loads(p.read_text())
        _require(c.get("protocol_sha256") == WAVE1_PROTOCOL_SHA256,
                 f"real cell protocol sha mismatch {p}")
        _require(c.get("animal") == animal, f"real cell identity mismatch {p}")
        _require(c.get("finite_all") is True, f"real cell nonfinite {p}")
        cells[animal] = c
        files[animal] = {
            "json": str(p.relative_to(contract.ROOT)), "json_sha256": _sha_file(p),
            "npz": str(npzp.relative_to(contract.ROOT)), "npz_sha256": _sha_file(npzp),
        }
        ro = c["readout"]
        per_animal[animal] = {
            "E_MR_C4_minus_Bagg_full_mean": float(ro["E_MR_C4_minus_Bagg_full_mean"]),
            "E_MR_C4_minus_Bagg_full_median": float(ro["E_MR_C4_minus_Bagg_full_median"]),
            "E_MR_C4_minus_Bagg_full_mean_heldout": float(ro["E_MR_C4_minus_Bagg_full_mean"]),
            "E_MR_C4_minus_Bagg_full_median_heldout": float(ro["E_MR_C4_minus_Bagg_full_median"]),
            "native_advantage_Bagg_minus_C4_mean": float(ro["native_advantage_Bagg_minus_C4"]["mean"]),
            "native_advantage_Bagg_minus_C4_median": float(ro["native_advantage_Bagg_minus_C4"]["median"]),
            "C0_minus_Bagg_full_mean": float(ro["C0_minus_Bagg_full_mean"]),
            "C0_minus_Bagg_full_median": float(ro["C0_minus_Bagg_full_median"]),
            "E_MR_C3_minus_Bagg_masked_mean": float(ro["heldout_masked_secondary"]["E_MR_C3_minus_Bagg_masked"]["mean"]),
            "E_MR_C3_minus_Bagg_masked_median": float(ro["heldout_masked_secondary"]["E_MR_C3_minus_Bagg_masked"]["median"]),
            "risk_1s_mean_ref_C0": float(c["reference_arms"]["C0"]["risk_1s_mean"]),
            "risk_1s_mean_ref_C1": float(c["reference_arms"]["C1"]["risk_1s_mean"]),
            "risk_1s_mean_ref_C2": float(c["reference_arms"]["C2"]["risk_1s_mean"]),
            "risk_1s_mean_ref_C3": float(c["reference_arms"]["C3"]["risk_1s_mean"]),
            "risk_1s_mean_ref_C4": float(c["reference_arms"]["C4"]["risk_1s_mean"]),
            "risk_1s_mean_Bagg_full": float(c["arms"]["B_aggregate_full_primary"]["risk_1s_mean"]),
            "risk_1s_median_Bagg_full": float(c["arms"]["B_aggregate_full_primary"]["risk_1s_median"]),
            "risk_1s_mean_Bagg_masked": float(c["arms"]["B_aggregate_masked_secondary"]["risk_1s_mean"]),
            "n_units": int(len(c["readout"]["E_MR_C4_minus_Bagg_full_per_unit"])),
            "heldout_indices": c["heldout_indices"],
            "origins_r0_abs": c["geometry"]["origins_r0_abs"],
        }
        for gate in all_gates:
            all_gates[gate].append(bool(c["gates"][gate]["pass"]))

    cohort = _classify_cohort(per_animal)
    sim_doc = sim_aggregate()
    floor = sim_doc["variants"]["p2_panel_split50"]
    floor_ref = sim_doc["variants"]["time_consistent_refinement"]
    real_adv_median = cohort["primary_cohort"]["native_advantage_median"]
    real_adv_mean = cohort["primary_cohort"]["native_advantage_mean"]
    sim_floor_primary = floor["median_seeds_native_advantage_mean"]
    sim_floor_refine = floor_ref["median_seeds_native_advantage_mean"]
    exceed_primary = bool(real_adv_median > sim_floor_primary + CEILING)
    exceed_refine = bool(real_adv_median > sim_floor_refine + CEILING)

    gate_doc = {
        "G-DATA": {
            "per_animal": {a: cells[a]["gates"]["G-DATA"]["pass"] for a in ANIMALS},
            "all": bool(all(all_gates["G-DATA"])),
            "details": {a: {
                "protocol_sha_verified": cells[a]["gates"]["G-DATA"]["protocol_sha_verified"],
                "plds_fit_sha_verified": cells[a]["gates"]["G-DATA"]["bin50_artifacts"]["plds_fit_sha_verified"],
                "plds_fit_sha256": cells[a]["gates"]["G-DATA"]["bin50_artifacts"]["plds_fit_sha256"],
                "bin250_equals_sum5_bin50": cells[a]["gates"]["G-DATA"]["bin250_equals_sum5_bin50"],
                "reference_json_sha256": cells[a]["gates"]["G-DATA"]["reference_json_sha256"],
                "reference_npz_sha256": cells[a]["gates"]["G-DATA"]["reference_npz_sha256"],
            } for a in ANIMALS},
            "pass": bool(all(all_gates["G-DATA"])),
        },
        "G-CAUSAL": {
            "per_animal": {a: cells[a]["gates"]["G-CAUSAL"]["pass"] for a in ANIMALS},
            "all": bool(all(all_gates["G-CAUSAL"])),
            "mask_synthetic_pass": bool(
                all(cells[a]["gates"]["G-MASK_synthetic"]["pass"] for a in ANIMALS)),
            "details": {a: {
                "post_origin_bitwise_all": cells[a]["gates"]["G-CAUSAL"]["post_origin_bitwise_all"],
                "post_origin_max_abs_diff": cells[a]["gates"]["G-CAUSAL"]["post_origin_max_abs_diff"],
                "heldout_all_bitwise": cells[a]["gates"]["G-CAUSAL"]["heldout_all_bitwise"],
                "unmasked_control_changed": cells[a]["gates"]["G-CAUSAL"]["unmasked_control_changed"],
            } for a in ANIMALS},
            "pass": bool(all(all_gates["G-CAUSAL"])),
        },
        "G-FIN": {
            "per_animal": {a: cells[a]["gates"]["G-FIN"]["pass"] for a in ANIMALS},
            "all": bool(all(all_gates["G-FIN"])),
            "pass": bool(all(all_gates["G-FIN"])),
        },
        "G-CROSSCHECK": {
            "per_animal": {a: cells[a]["gates"]["G-CROSSCHECK"]["pass"] for a in ANIMALS},
            "all": bool(all(all_gates["G-CROSSCHECK"])),
            "details": {a: {
                "reference_arms_bitwise_all": cells[a]["gates"]["G-CROSSCHECK"]["bitwise_all"],
                "nll_reduction_max_abs_diff": cells[a]["gates"]["G-CROSSCHECK"]["nll_reduction_max_abs_diff"],
            } for a in ANIMALS},
            "sim_p2_native_reproduction_all": bool(
                all(c["p2_native_reproduction"]["bitwise_all"]
                    for c in [json.loads((contract.ROOT / CELL_DIR / f"sim_{SIM_TRUTH}_s{s}_matched_resolution_cell.json").read_text()) for s in SIM_SEEDS])),
            "pass": bool(all(all_gates["G-CROSSCHECK"])),
        },
    }
    interpretation = {
        "branch": cohort["branch_primary"],
        "branch_secondary": cohort["branch_secondary"],
        "sign_note": cells[ANIMALS[0]]["readout"]["sign_convention"],
        "sim_aggregation_loss_floor": {
            "p2_panel_split50_median_seeds_native_advantage": sim_floor_primary,
            "time_consistent_refinement_median_seeds_native_advantage": sim_floor_refine,
            "real_primary_median_native_advantage": real_adv_median,
            "real_primary_mean_native_advantage": real_adv_mean,
            "real_exceeds_split50_floor_by_ceiling": exceed_primary,
            "real_exceeds_refinement_floor_by_ceiling": exceed_refine,
            "split50_floor_abs": floor["aggregation_loss_floor_nats_per_bin_abs"],
            "refinement_floor_abs": floor_ref["aggregation_loss_floor_nats_per_bin_abs"],
        },
    }
    if cohort["branch_primary"] == "bin250_native_better":
        if exceed_primary and exceed_refine:
            interpretation["text"] = (
                "Pre-frozen branch bin250_native_better: B-Aggregate is "
                "materially worse than native bin250 C4 (native advantage "
                f"cohort median {real_adv_median:+.6e}, mean {real_adv_mean:+.6e} "
                "nats/bin) and materially better than C0 on the cohort median. "
                "The real native advantage exceeds the S_PLDS simulation "
                "aggregation-loss floors, so pure aggregation loss does not "
                "explain it: the 250ms fit captures structure the 50ms fit misses."
            )
        else:
            interpretation["text"] = (
                "Pre-frozen branch bin250_native_better: B-Aggregate is "
                "materially worse than native bin250 C4, but the gap is within "
                "or near the S_PLDS simulation aggregation-loss floor, so "
                "aggregation loss is a non-negligible explanation."
            )
    elif cohort["branch_primary"] == "information_equivalent":
        interpretation["text"] = (
            "Pre-frozen branch information_equivalent: E_MR is within the "
            "pre-frozen +/-2e-4 band (or B-Aggregate numerically better); "
            "the 50ms model internally contains the 250ms shared information "
            "at the examined resolution."
        )
    elif cohort["branch_primary"] == "no_coarse_info":
        interpretation["text"] = (
            "Pre-frozen branch no_coarse_info: B-Aggregate is not better than "
            "C0; the 50ms latent carries no coarse-scale information."
        )
    else:
        interpretation["text"] = "Unclassified branch; report magnitude."

    doc = {
        "schema": "magi_hg.wave1.matched_resolution.score.v1",
        "protocol_sha256": WAVE1_PROTOCOL_SHA256,
        "protocol_recalculated_sha256": _sha_file(contract.ROOT / WAVE1_PROTOCOL_PATH),
        "p2_protocol_sha256": p2.PROTOCOL_SHA256,
        "p2_protocol_recalculated_sha256": _sha_file(contract.ROOT / p2.PROTOCOL_PATH),
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "animals": ANIMALS,
        "execution_revisions": proto.get("execution_revisions", []),
        "cell_files": files,
        "per_animal": per_animal,
        "cohort": cohort,
        "classification": cohort["branch_primary"],
        "interpretation": interpretation,
        "sim_calibration": sim_doc,
        "gates": gate_doc,
        "all_gates_pass": bool(
            gate_doc["G-DATA"]["pass"] and gate_doc["G-CAUSAL"]["pass"]
            and gate_doc["G-FIN"]["pass"] and gate_doc["G-CROSSCHECK"]["pass"]
        ),
    }
    _write_json(contract.ROOT / SCORE_PATH, doc)
    print(
        f"[aggregate] branch={doc['classification']} "
        f"E_MR median={cohort['primary_cohort']['E_MR_literal_median']:+.6e} "
        f"native_adv median={real_adv_median:+.6e} "
        f"C0-Bagg median={cohort['primary_cohort']['C0_minus_Bagg_median']:+.6e} "
        f"gates(data={gate_doc['G-DATA']['pass']},causal={gate_doc['G-CAUSAL']['pass']},"
        f"fin={gate_doc['G-FIN']['pass']},cross={gate_doc['G-CROSSCHECK']['pass']})",
        flush=True)
    return doc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "real-cell", "sim-cell",
                                      "sim-aggregate", "real-aggregate"])
    ap.add_argument("args", nargs="*")
    ns = ap.parse_args()
    if ns.stage == "check":
        print(json.dumps(check_protocol(), indent=1))
    elif ns.stage == "real-cell":
        if len(ns.args) != 1:
            raise SystemExit("usage: real-cell <animal>")
        run_real_cell(ns.args[0])
    elif ns.stage == "sim-cell":
        if len(ns.args) != 1:
            raise SystemExit("usage: sim-cell <seed>")
        run_sim_cell(int(ns.args[0]))
    elif ns.stage == "sim-aggregate":
        sim_aggregate()
    elif ns.stage == "real-aggregate":
        real_aggregate()
    else:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
