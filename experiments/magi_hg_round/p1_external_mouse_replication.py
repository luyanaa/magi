"""MAGI-HG P1 External Mouse Replication runner.

Frozen protocol: results/magi_hg/p1_external_mouse_replication_protocol.json.
Commands: check | animal-cell <animal> | aggregate | validate.
Only new files are written; frozen archives and frozen code are read-only.
scored=false, promotion=none.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.spatial.distance import pdist

from . import launch_contract as contract
from . import m0_ibl as m0
from . import m0_ibl_ranges as ranges
from . import m0_ibl_sources as src
from . import m1_ibl_temporal as temporal
from . import m2_ibl_v3_replay as replay
from . import m3_ibl_short_assay as assay
from . import m3_ibl_short_replication as m3
from . import m6_1a_machinery_v3 as mach
from . import m6_count_lds_v3 as v3
from . import m6_plds
from . import p2_cosmoothing as p2
from . import p2_obs_scaling as po

PROTOCOL_PATH = "results/magi_hg/p1_external_mouse_replication_protocol.json"
PROTOCOL_SHA256 = "d00094db6258491e9ff31af6d2b7678409faa9a968780ba1a120fa22b48e8941"

DESIGN_DOC = "docs/MAGI_HG_P1_EXTERNAL_MOUSE_REPLICATION_DESIGN.zh-CN.md"
CELL_DIR = "results/magi_hg/p1_external_mouse_replication_cells"
SCORE_PATH = "results/magi_hg/p1_external_mouse_replication_score.json"
VALIDATION_PATH = "results/magi_hg/p1_external_mouse_replication_validation.json"

CELL_SCHEMA = "magi_hg.p1_external_mouse_replication.cell.v1"
SCORE_SCHEMA = "magi_hg.p1_external_mouse_replication.score.v1"
VALIDATION_SCHEMA = "magi_hg.p1_external_mouse_replication.validation.v1"

ANIMALS = ("ZM_2240", "ZFM-02373", "UCLA034", "ZM_2241", "CSH_ZAD_029", "KS094")
WINDOWS = {
    "ZM_2240": [30, 210],
    "ZFM-02373": [60, 240],
    "UCLA034": [30, 210],
    "ZM_2241": [30, 210],
    "CSH_ZAD_029": [90, 270],
    "KS094": [180, 360],
}
PANEL_7 = (
    "CSH_ZAD_025",
    "DY_009",
    "DY_016",
    "KS043",
    "PL033",
    "PL050",
    "UCLA048",
)
M3_PROTOCOL = "results/magi_hg/m3_ibl_short_replication_v1_protocol.json"
M3_SPLIT = "results/magi_hg/m3_ibl_short_replication_v1_split.json"
M3_RESULTS = "results/magi_hg/m3_ibl_short_replication_v1_results.json"
M0_PROTOCOL = "results/magi_hg/m0_ibl_v1_protocol.json"
M3_CACHE = Path.home() / "Library/Caches/magi-hg/ibl-m3-short-replication-v1"
EVENT_CACHE = Path.home() / "Library/Caches/magi-hg/p1-external-mouse-replication-v1"

BIN_MS = 250
DT = 0.25
FIT_BINS = 440
EVAL_BINS = 280
TOTAL_BINS = 720
LAGS = 4
HORIZON = 8
H1S = 4
H2S = 8
ORIGINS = tuple(480 + 4 * i for i in range(48))
N_ORIGINS = 48
N_GRID = 200
MC_DRAWS = 256
MC_SEED_BASE = 90601
MC_SEED_STRIDE = 7919
HELDOUT_SEED = 4242
HELDOUT_N = 12
DECODER_RIDGE = 1e-6
K_LAT = 4
EMCFG = {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995}
PROBES = (12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8)
POOL = tuple(i for i in range(40) if i not in PROBES)
K_GRID = (8, 16, 28)
RANDOM_REPS = 2
CAUSAL_ORIGINS = (480, 576, 668)
JOINT_H = 4
S_PRED_DRAWS = 2048
S_ENERGY_DRAWS = 256
FREEGEN_PATHS = 128
FREEGEN_LEN = 280
REQUIRED_POSITIVE = 5
SPECTRAL_TOL = 1e-9
N_REFS = 21
GATE_NAMES = ("G-PROTO", "G-DATA", "G-FIN", "G-CAUSAL", "G-NLB")


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _seed_stream(*parts) -> int:
    payload = "magi_hg.p1_external_mouse_replication.v1|" + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2**31)


def load_protocol() -> tuple[dict, dict]:
    path = contract.ROOT / PROTOCOL_PATH
    _require(path.is_file(), f"protocol missing: {PROTOCOL_PATH}")
    raw = path.read_bytes()
    recalc = _sha_bytes(raw)
    proto = json.loads(raw.decode("utf-8"))
    design_path = contract.ROOT / DESIGN_DOC
    _require(design_path.is_file(), f"design doc missing: {DESIGN_DOC}")
    design_sha = _sha_file(design_path)
    geom = proto.get("geometry", {})
    model = proto.get("model", {})
    transport = proto.get("transport", {})
    ep = proto.get("endpoints", {})
    indep = proto.get("independence", {})
    checks = {
        "protocol_sha_constant": bool(recalc == PROTOCOL_SHA256),
        "schema_ok": proto.get("schema") == "magi_hg.p1_external_mouse_replication.protocol.v1",
        "design_doc_path_ok": proto.get("design_doc") == DESIGN_DOC,
        "design_doc_sha_ok": proto.get("design_doc_sha256") == design_sha,
        "animals_order_ok": tuple(proto.get("animals_order", [])) == ANIMALS,
        "animals_windows_ok": bool(
            all(
                proto.get("animals", {}).get(a, {}).get("window_s_half_open") == WINDOWS[a]
                for a in ANIMALS
            )
        ),
        "independence_ok": bool(
            indep.get("overlap_with_7_panel") == []
            and indep.get("overlap_with_m3_excluded") == []
            and indep.get("same_public_release") is True
            and indep.get("new_laboratory_or_external_cohort_claim") is False
            and indep.get("source_side_isolation_partition_claim") is False
            and tuple(indep.get("seven_panel_animals", [])) == PANEL_7
        ),
        "m3_scope_ok": "No new laboratory or external-cohort claim" in str(
            proto.get("m3_source_caveat_verbatim", "")
        ),
        "geometry_ok": bool(
            int(geom.get("bin_ms", -1)) == BIN_MS
            and float(geom.get("dt", -1)) == DT
            and int(geom.get("fit_bins", -1)) == FIT_BINS
            and int(geom.get("eval_bins", -1)) == EVAL_BINS
            and int(geom.get("total_bins", -1)) == TOTAL_BINS
            and int(geom.get("lags", -1)) == LAGS
            and int(geom.get("horizon_bins", -1)) == HORIZON
            and int(geom.get("h1s_bins", -1)) == H1S
            and int(geom.get("h2s_bins", -1)) == H2S
            and tuple(geom.get("origins_r0", [])) == ORIGINS
            and int(geom.get("n_origins", -1)) == N_ORIGINS
            and int(geom.get("n_grid", -1)) == N_GRID
            and int(geom.get("mc_draws", -1)) == MC_DRAWS
            and int(geom.get("mc_seed_base", -1)) == MC_SEED_BASE
            and int(geom.get("mc_seed_stride", -1)) == MC_SEED_STRIDE
            and int(geom.get("heldout_seed", -1)) == HELDOUT_SEED
            and int(geom.get("heldout_n", -1)) == HELDOUT_N
            and tuple(geom.get("probes", [])) == PROBES
            and tuple(geom.get("pool", [])) == POOL
            and float(geom.get("decoder_ridge", -1)) == DECODER_RIDGE
        ),
        "model_ok": bool(
            model.get("kind") == "poisson_plds"
            and int(model.get("latent_dim", -1)) == K_LAT
            and int(model.get("em_config", {}).get("max_iterations", -1)) == EMCFG["max_iterations"]
            and float(model.get("em_config", {}).get("rel_tol", -1)) == EMCFG["rel_tol"]
            and float(model.get("em_config", {}).get("spectral_cap", -1)) == EMCFG["spectral_cap"]
            and bool(model.get("fit_window_only", False))
            and bool(model.get("eval_window_never_used_for_estimation", False))
            and bool(model.get("probes_never_enter_plds_fit", False))
        ),
        "transport_ok": bool(
            transport.get("sidecar_offline_GETs_required") == 0
            and int(transport.get("max_total_GETs", -1)) == 42
            and int(transport.get("max_total_bytes", -1)) == 113434412
            and all(
                int(transport.get("per_animal_max_GETs", {}).get(a, -1))
                == int(proto["animals"][a]["n_allowed_requests"])
                for a in ANIMALS
            )
            and all(
                int(transport.get("per_animal_exact_bytes", {}).get(a, -1))
                == int(proto["animals"][a]["projected_bytes"])
                for a in ANIMALS
            )
        ),
        "endpoints_t1_ok": bool(
            ep.get("T1", {}).get("metric") == "delta_cross_1s"
            and ep.get("T1", {}).get("branch_rule") == "n_positive >= 5 of 6 and cohort mean > 0"
            and ep.get("T1", {}).get("labels", {}).get("supported") == "cross_unit_supported"
            and ep.get("T1", {}).get("labels", {}).get("otherwise") == "cross_unit_not_supported"
        ),
        "endpoints_t2_ok": bool(
            ep.get("T2", {}).get("metric") == "delta_dyn_ewma_1s"
            and ep.get("T2", {}).get("branch_rule") == "n_positive >= 5 of 6 and cohort mean > 0"
            and ep.get("T2", {}).get("labels", {}).get("supported") == "dynamic_vs_ewma_supported"
            and ep.get("T2", {}).get("labels", {}).get("otherwise") == "dynamic_vs_ewma_not_supported"
        ),
        "endpoints_t3_ok": bool(
            tuple(ep.get("T3", {}).get("k_grid", [])) == K_GRID
            and int(ep.get("T3", {}).get("random_reps", -1)) == RANDOM_REPS
            and ep.get("T3", {}).get("metric") == "delta_task_vs_random_1s"
            and ep.get("T3", {}).get("branch_rule") == "n_positive >= 5 of 6 and cohort mean > 0"
            and ep.get("T3", {}).get("labels", {}).get("supported") == "task_selection_supported"
            and ep.get("T3", {}).get("labels", {}).get("otherwise") == "task_selection_not_supported"
            and float(ep.get("T3", {}).get("saturation", {}).get("abs_rel_gain_16_28_max", -1)) == 0.01
            and float(ep.get("T3", {}).get("saturation", {}).get("frac_of_prev_rel_gain_max", -1)) == 0.5
        ),
        "endpoints_t4_ok": bool(
            ep.get("T4", {}).get("descriptive_only") is True
            and int(ep.get("T4", {}).get("joint_horizon_bins", -1)) == JOINT_H
            and int(ep.get("T4", {}).get("S_pred_draws", -1)) == S_PRED_DRAWS
            and int(ep.get("T4", {}).get("S_energy_draws", -1)) == S_ENERGY_DRAWS
            and int(ep.get("T4", {}).get("freegen_paths", -1)) == FREEGEN_PATHS
            and int(ep.get("T4", {}).get("freegen_len_bins", -1)) == FREEGEN_LEN
            and ep.get("T4", {}).get("success_gate") is None
        ),
        "gates_constants_ok": bool(
            tuple(proto.get("gates", {}).get("causal_check_origins", [])) == CAUSAL_ORIGINS
        ),
        "refs_count_ok": bool(len(proto.get("reference_artifacts", {})) == N_REFS),
        "scored_false": proto.get("scored") is False,
        "promotion_none": proto.get("promotion") == "none",
    }
    info = {
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256_constant": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": recalc,
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": design_sha,
        "checks": checks,
        "pass": bool(all(checks.values())),
    }
    _require(info["pass"], f"G-PROTO failed: {checks}")
    return proto, info


def verify_reference_artifacts(proto: dict) -> dict:
    refs = proto.get("reference_artifacts", {})
    _require(isinstance(refs, dict) and len(refs) == N_REFS, f"reference_artifacts must contain {N_REFS} entries")
    checked = {}
    mismatches = []
    for rel in sorted(refs):
        expected = str(refs[rel])
        path = contract.ROOT / rel
        if not path.exists():
            mismatches.append({"path": rel, "expected": expected, "actual": None, "exists": False})
            continue
        actual = _sha_file(path)
        checked[rel] = actual
        if actual != expected:
            mismatches.append({"path": rel, "expected": expected, "actual": actual, "exists": True})
    out = {
        "n_checked": len(refs),
        "checked_sha256": checked,
        "mismatches": mismatches,
        "pass": bool(len(mismatches) == 0 and len(checked) == len(refs)),
    }
    _require(out["pass"], f"reference artifact SHA mismatch: {mismatches[:3]}")
    return out


def _refit(Yfit: np.ndarray, subset: tuple[int, ...] | list[int], seed: int):
    fit = m6_plds.fit_plds(
        np.asarray(Yfit[:, list(subset)], dtype=np.float64),
        K_LAT,
        DT,
        "poisson",
        dict(EMCFG),
        np.random.default_rng(int(seed)),
    )
    _require(fit is not None and "params" in fit, "fit_plds failed")
    return fit


def _fit_summary(fit) -> dict:
    params = fit["params"]
    finite = True
    for key in ("A", "Q", "C", "b", "mu0", "V0"):
        finite = finite and bool(np.isfinite(np.asarray(params[key], dtype=np.float64)).all())
    rho = float(np.max(np.abs(np.linalg.eigvals(np.asarray(params["A"], dtype=np.float64)))))
    return {
        "em_iterations": int(fit["em_iterations"]),
        "converged": bool(fit["converged"]),
        "fit_loglik_laplace": float(fit["fit_loglik_laplace"]),
        "spectral_radius_A": rho,
        "params_finite": bool(finite),
    }


def _risk_summary(score: dict) -> dict:
    nll = np.asarray(score["nll"], dtype=np.float64)
    ent = np.asarray(score["ent"], dtype=np.float64)
    r1 = nll[:, :H1S, :].mean(axis=(0, 1))
    r2 = nll[:, :H2S, :].mean(axis=(0, 1))
    e1 = ent[:, :H1S, :].mean(axis=(0, 1))
    return {
        "risk1_per_probe": [float(x) for x in r1],
        "risk2_per_probe": [float(x) for x in r2],
        "entropy1_per_probe": [float(x) for x in e1],
        "risk1_mean": float(r1.mean()),
        "risk2_mean": float(r2.mean()),
        "entropy1_mean": float(e1.mean()),
        "nll_finite": bool(np.isfinite(nll).all()),
        "entropy_finite": bool(np.isfinite(ent).all()),
    }


def _score_subset(hist_full: np.ndarray, subset, fit) -> dict:
    return po.score_cell_e_real(
        hist_full,
        list(subset),
        fit,
        list(PROBES),
        list(ORIGINS),
        DT,
        HORIZON,
        N_GRID,
        MC_DRAWS,
    )


def score_self_baselines(hist_full: np.ndarray, Yfit: np.ndarray) -> dict:
    """Frozen matched historical baselines C0/C1/C2 for the 12 probe cells."""
    probes = list(PROBES)
    dt = DT
    n = len(probes)
    obs = np.stack([hist_full[r0 : r0 + HORIZON][:, probes] for r0 in ORIGINS], axis=0)
    capped = np.minimum(obs, N_GRID)

    # C0: homogeneous Poisson per probe, fit-window mean rate only.
    rates = Yfit[:, probes].astype(np.float64).mean(axis=0) / dt
    nll0 = np.empty((len(ORIGINS), HORIZON, n), dtype=np.float64)
    h0_pmf = v3.poisson_homogeneous_pmf(rates, dt, N_GRID)
    capped_idx = capped.astype(np.int64)
    for oi in range(len(ORIGINS)):
        for h in range(HORIZON):
            nll0[oi, h, :] = -np.log(np.maximum(h0_pmf[np.arange(n), capped_idx[oi, h, :]], 1e-300))

    # C1: per-probe EWMA, halflife selected on fit window only.
    c1 = mach.ewma_select_halflife(Yfit[:, probes].astype(np.float64), dt)
    alpha = np.asarray(c1["alpha"], dtype=np.float64)
    mubar = np.asarray(c1["mubar"], dtype=np.float64)
    S = mach.ewma_states(hist_full[:, probes].astype(np.float64), alpha, mubar)
    nll1 = np.empty((len(ORIGINS), HORIZON, n), dtype=np.float64)
    for oi, r0 in enumerate(ORIGINS):
        nll1[oi] = p2._ewma_predict_nll_safe(
            S[int(r0) - 1], alpha, mubar, obs[oi].astype(np.float64), dt, N_GRID
        )
    # C2: per-probe direct multi-step log1p count GLM, fit-window only.
    c2 = mach.fit_direct_multistep(Yfit[:, probes].astype(np.float64), dt, LAGS, HORIZON)
    Xfull = mach.build_history_features(hist_full[:, probes].astype(np.float64), LAGS)
    nll2 = np.empty((len(ORIGINS), HORIZON, n), dtype=np.float64)
    for oi, r0 in enumerate(ORIGINS):
        nll2[oi] = mach.direct_multistep_nll(
            c2["a"], c2["W"], Xfull[int(r0)], obs[oi].astype(np.float64), dt, N_GRID
        )
    out = {}
    for name, nll in (("C0", nll0), ("C1", nll1), ("C2", nll2)):
        r1 = nll[:, :H1S, :].mean(axis=(0, 1))
        r2 = nll[:, :H2S, :].mean(axis=(0, 1))
        out[name] = {
            "risk1_per_probe": [float(x) for x in r1],
            "risk2_per_probe": [float(x) for x in r2],
            "risk1_mean": float(r1.mean()),
            "risk2_mean": float(r2.mean()),
            "nll_finite": bool(np.isfinite(nll).all()),
        }
    out["C1"]["halflife_s"] = [float(x) for x in c1["halflife_s"]]
    out["C1"]["alpha"] = [float(x) for x in c1["alpha"]]
    out["C2"]["converged_all"] = bool(np.asarray(c2["converged"]).all())
    return out


def _safe_chol(M: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    M = 0.5 * (np.asarray(M, dtype=np.float64) + np.asarray(M, dtype=np.float64).T)
    try:
        return np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(M)
        vals = np.maximum(vals, floor)
        return np.linalg.cholesky(0.5 * ((vecs * vals) @ vecs.T + ((vecs * vals) @ vecs.T).T))


def _corr_from_cov(M: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.maximum(np.diag(M), 1e-12))
    return M / np.outer(d, d)


def joint_prediction_metrics(
    hist_full: np.ndarray,
    decoder: dict,
    params: dict,
    ms: np.ndarray,
    Ps: np.ndarray,
    seed: int,
) -> dict:
    """Predictive covariance/correlation and energy scores at 1 s."""
    probes = list(PROBES)
    m = len(probes)
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6_plds._sym_floor(params["Q"], 1e-12)
    C = np.asarray(decoder["W"], dtype=np.float64)
    b = np.asarray(decoder["a"], dtype=np.float64)
    k = A.shape[0]
    LQ = np.linalg.cholesky(Q)
    rng = np.random.default_rng(int(seed))
    emp_vectors = np.stack(
        [hist_full[int(r0) : int(r0) + JOINT_H, probes].sum(axis=0) for r0 in ORIGINS],
        axis=0,
    ).astype(np.float64)
    cov_pred_sum = np.zeros((m, m), dtype=np.float64)
    energy_joint = []
    energy_ind = []
    for oi, r0 in enumerate(ORIGINS):
        r0 = int(r0)
        P0 = 0.5 * (np.asarray(Ps[r0 - 1], dtype=np.float64) + np.asarray(Ps[r0 - 1], dtype=np.float64).T)
        LP = _safe_chol(P0)
        z = np.asarray(ms[r0 - 1], dtype=np.float64)[None, :] + rng.standard_normal((S_PRED_DRAWS, k)) @ LP.T
        cum = np.zeros((S_PRED_DRAWS, m), dtype=np.float64)
        for _ in range(JOINT_H):
            z = z @ A.T + rng.standard_normal((S_PRED_DRAWS, k)) @ LQ.T
            eta = z @ C.T + b[None, :]
            mu = DT * np.exp(np.clip(eta, -30.0, 30.0))
            cum += rng.poisson(mu).astype(np.float64)
        cov_pred_sum += np.cov(cum, rowvar=False, ddof=0)
        draws = cum[:S_ENERGY_DRAWS]
        y = emp_vectors[oi]
        es_joint = float(
            np.linalg.norm(draws - y[None, :], axis=1).mean()
            - 0.5 * pdist(draws, metric="euclidean").mean()
        )
        ind = np.empty_like(draws)
        for j in range(m):
            ind[:, j] = draws[rng.permutation(S_ENERGY_DRAWS), j]
        es_ind = float(
            np.linalg.norm(ind - y[None, :], axis=1).mean()
            - 0.5 * pdist(ind, metric="euclidean").mean()
        )
        energy_joint.append(es_joint)
        energy_ind.append(es_ind)
    cov_pred = cov_pred_sum / len(ORIGINS)
    cov_emp = np.cov(emp_vectors, rowvar=False, ddof=0)
    corr_pred = _corr_from_cov(cov_pred)
    corr_emp = _corr_from_cov(cov_emp)
    fro_norm = float(np.linalg.norm(cov_emp, ord="fro"))
    corr_fro_norm = float(np.linalg.norm(corr_emp, ord="fro"))
    _require(fro_norm > 0.0 and corr_fro_norm > 0.0, "degenerate empirical covariance")
    off = ~np.eye(m, dtype=bool)
    metrics = {
        "cov_rel_frob": float(np.linalg.norm(cov_pred - cov_emp, ord="fro") / fro_norm),
        "corr_rel_frob": float(np.linalg.norm(corr_pred - corr_emp, ord="fro") / corr_fro_norm),
        "trace_ratio": float(np.trace(cov_pred) / np.trace(cov_emp)),
        "offdiag_abs_mean_pred": float(np.abs(corr_pred[off]).mean()),
        "offdiag_abs_mean_emp": float(np.abs(corr_emp[off]).mean()),
        "energy_score_1s": float(np.mean(energy_joint)),
        "energy_score_ind_1s": float(np.mean(energy_ind)),
        "energy_dependence_skill": float(np.mean(energy_ind) - np.mean(energy_joint)),
    }
    _require(all(math.isfinite(float(v)) for v in metrics.values()), "nonfinite joint metrics")
    return {
        "metrics": metrics,
        "cov_pred": cov_pred.tolist(),
        "cov_emp": cov_emp.tolist(),
        "corr_pred": corr_pred.tolist(),
        "corr_emp": corr_emp.tolist(),
    }


def _lag1_per_probe(x_prev: np.ndarray, x_next: np.ndarray) -> np.ndarray:
    m = x_prev.shape[1]
    out = np.zeros(m, dtype=np.float64)
    for j in range(m):
        a = x_prev[:, j]
        b = x_next[:, j]
        da = a - a.mean()
        db = b - b.mean()
        denom = math.sqrt(float(da @ da) * float(db @ db))
        out[j] = float(da @ db) / denom if denom > 1e-18 else 0.0
    return out


def free_generation_metrics(
    Yev: np.ndarray, decoder: dict, params: dict, seed: int
) -> dict:
    """Stationary free generation of 12 probe count paths (280 bins x 128 paths)."""
    probes = list(PROBES)
    m = len(probes)
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6_plds._sym_floor(params["Q"], 1e-12)
    C = np.asarray(decoder["W"], dtype=np.float64)
    b = np.asarray(decoder["a"], dtype=np.float64)
    Pstat = solve_discrete_lyapunov(A, Q)
    Pstat = m6_plds._sym_floor(0.5 * (Pstat + Pstat.T), 1e-12)
    gen_params = {
        "A": A,
        "Q": Q,
        "mu0": np.zeros(A.shape[0], dtype=np.float64),
        "V0": Pstat,
        "C": C,
        "b": b,
    }
    rng = np.random.default_rng(int(seed))
    gen = np.empty((FREEGEN_PATHS, FREEGEN_LEN, m), dtype=np.int64)
    for r in range(FREEGEN_PATHS):
        Y, _ = m6_plds._simulate_counts(gen_params, FREEGEN_LEN, DT, rng, arm="poisson")
        gen[r] = Y
    emp = np.asarray(Yev[:, probes], dtype=np.float64)
    gen_f = gen.astype(np.float64)
    gen_mean = gen_f.mean(axis=(0, 1))
    emp_mean = emp.mean(axis=0)
    gen_var = gen_f.var(axis=(0, 1))
    emp_var = emp.var(axis=0)
    gen_fano = gen_var / np.maximum(gen_mean, 1e-12)
    emp_fano = emp_var / np.maximum(emp_mean, 1e-12)
    gen_lag1 = _lag1_per_probe(
        gen_f[:, :-1, :].reshape(-1, m), gen_f[:, 1:, :].reshape(-1, m)
    )
    emp_lag1 = _lag1_per_probe(emp[:-1], emp[1:])
    gen_flat = gen_f.reshape(-1, m)
    emp_flat = emp.reshape(-1, m)
    corr_gen = np.corrcoef(gen_flat, rowvar=False)
    corr_emp = np.corrcoef(emp_flat, rowvar=False)
    corr_norm = float(np.linalg.norm(corr_emp, ord="fro"))
    _require(corr_norm > 0.0, "degenerate empirical correlation")
    metrics = {
        "freegen_mean_rel_mae": float(
            np.mean(np.abs(gen_mean - emp_mean) / np.maximum(emp_mean, 1e-12))
        ),
        "freegen_fano_mae": float(np.mean(np.abs(gen_fano - emp_fano))),
        "freegen_lag1_mae": float(np.mean(np.abs(gen_lag1 - emp_lag1))),
        "freegen_corr_rel_frob": float(
            np.linalg.norm(corr_gen - corr_emp, ord="fro") / corr_norm
        ),
    }
    _require(all(math.isfinite(float(v)) for v in metrics.values()), "nonfinite freegen metrics")
    return {
        "metrics": metrics,
        "gen_mean": [float(x) for x in gen_mean],
        "emp_mean": [float(x) for x in emp_mean],
        "gen_fano": [float(x) for x in gen_fano],
        "emp_fano": [float(x) for x in emp_fano],
        "gen_lag1": [float(x) for x in gen_lag1],
        "emp_lag1": [float(x) for x in emp_lag1],
        "corr_gen": corr_gen.tolist(),
        "corr_emp": corr_emp.tolist(),
    }


def load_animal_counts(proto: dict, animal: str) -> dict:
    """Load exact M3 sidecars + whitelisted event ranges for the first phase window."""
    refs = proto["reference_artifacts"]
    split = contract.pinned_json({"path": M3_SPLIT, "sha256": refs[M3_SPLIT]})
    results = contract.pinned_json({"path": M3_RESULTS, "sha256": refs[M3_RESULTS]})
    m3cfg = contract.pinned_json({"path": M3_PROTOCOL, "sha256": refs[M3_PROTOCOL]})
    _require(split.get("subjects") == list(ANIMALS), "M3 split subjects mismatch")
    _require(split.get("admission_complete") is True, "M3 split incomplete")
    _require(split.get("event_rows_opened") == 0, "M3 split opened event rows")
    _require([a["subject"] for a in results["animals"]] == list(ANIMALS), "M3 results subjects mismatch")
    _require(not (set(ANIMALS) & set(PANEL_7)), "cohort overlaps 7-panel")
    row = next((r for r in split["screened"] if r["subject"] == animal), None)
    _require(row is not None, f"M3 split row missing: {animal}")
    mrow = next((a for a in results["animals"] if a["subject"] == animal), None)
    _require(mrow is not None, f"M3 results row missing: {animal}")
    target, meta = row["selected"], row["footer"]
    _require(row["disposition"] == "eligible" and target.get("eligible") is True, "M3 row not eligible")
    _require(mrow.get("engineering_pass") is True, "M3 mouse engineering_pass is false")
    windows_all = [[int(w[0]), int(w[1])] for w in target["windows_s_half_open"]]
    _require(len(windows_all) == 3, "M3 expected 3 phase windows")
    _require(windows_all[0] == WINDOWS[animal], f"window mismatch for {animal}")
    _require(int(target["projected_bytes"]) == int(proto["animals"][animal]["projected_bytes"]), "projected bytes mismatch")
    _require(int(len(target["planned_ranges"])) == int(proto["animals"][animal]["n_planned_ranges"]), "planned ranges mismatch")
    proto_panel = proto["animals"][animal]["panel"]
    proto_support = proto["animals"][animal]["fit_support"]
    _require(mrow["panel"] == proto_panel, "M3 results panel differs from frozen protocol")
    _require(mrow["fit_support"] == proto_support, "M3 results fit_support differs from frozen protocol")

    base, exposure = m3.materials(m3cfg)
    _require(split.get("excluded_identities") == exposure, "M3 exposure ledger mismatch")
    metadata = m3.metadata_receipts(split)
    old, allowed = m3.range_plan(row, m3cfg, base["sources"]["bucket"], metadata)
    _require(len(allowed) == int(proto["animals"][animal]["n_allowed_requests"]), "allowed request count mismatch")
    _require(M3_CACHE.is_dir() and not M3_CACHE.is_symlink(), "M3 sidecar cache missing or symlink")
    _require(not EVENT_CACHE.is_symlink(), "event cache must not be a symlink")
    EVENT_CACHE.mkdir(mode=0o700, exist_ok=True)
    offline = src.PublicSources(
        M3_CACHE,
        base["sources"]["bucket"],
        {"max_http_gets": 0, "max_total_bytes": 0, "http_timeout_s": 1},
    )
    client = m3.IBLClient(
        EVENT_CACHE,
        base,
        m3cfg["transport"],
        len(allowed),
        int(target["projected_bytes"]),
        allowed=allowed,
    )
    files = replay._sidecar_files(row, offline)
    bpod = replay._clock_recheck(row, m3cfg, base, files)
    fs = m0._sample_rate(files["ap_meta"].read_text(encoding="utf-8"))
    knots = np.load(files["sync"], allow_pickle=False)
    asset = src.Asset(**row["asset"])
    gate = base["clock_gate"]
    caps, enroll = m3cfg["transport"], m3cfg["enrollment"]
    followup = {
        "row_groups_per_window": target["row_groups_per_window"],
        "sorted_projected_bytes": target["projected_bytes"],
        "max_sorted_projected_bytes": caps["max_projected_bytes_per_target"],
    }
    policy = {
        "max_sorted_range_bytes": caps["max_sort_logical_object_bytes"],
        "max_footer_bytes": caps["max_footer_bytes"],
    }
    with TemporaryFile(dir=EVENT_CACHE) as spool:
        view = ranges.SpikeProjection(client, asset, spool, policy, meta["sha256"], meta["upper_bytes"])
        m3.require(
            [r["purpose"] for r in client.ledger] == list(m3.META)
            and all(r == old[r["purpose"]] for r in client.ledger),
            "Versioned Parquet metadata changed from screening",
        )
        groups = temporal._plan_groups(view, windows_all, followup)
        expected = replay._check_ranges(view, meta, groups, target, caps, asset)
        replay._fetch_ranges(view, client, expected, asset)
        m3.require(
            client.bytes_received == target["projected_bytes"]
            and len(client.ledger) == len(allowed),
            "Signal transport did not reconcile with exact projected bytes",
        )
        loaded = replay._load_events(view, groups)
    phases = []
    for window, g in zip(windows_all, groups, strict=True):
        t, _, c, ap = replay._clip_phase(loaded, g, window, gate, fs, knots, row["ap_anchor_span_s"])
        phases.append({"span": window, "times": t, "clusters": c, "ap": ap})
    panel_replay, support_replay = replay.fit_panel(
        phases[0]["clusters"],
        row["qualified_units"],
        enroll["regions"],
        enroll["units_per_region"],
        enroll["fit_min_spikes_per_unit"],
    )
    _require(panel_replay == proto_panel, "replayed panel differs from frozen protocol")
    _require(support_replay == proto_support, "replayed fit_support differs from frozen protocol")
    _require(panel_replay == mrow["panel"] and support_replay == mrow["fit_support"], "replayed panel/support differs from M3 results")
    flat_panel = [int(u) for u in panel_replay[0]] + [int(u) for u in panel_replay[1]]
    _require(len(flat_panel) == 40 and len(set(flat_panel)) == 40, "panel must contain 40 unique units")
    bins = assay.bin_panel(phases[0]["times"], phases[0]["clusters"], flat_panel, phases[0]["span"])
    quarter = np.asarray(bins.quarter, dtype=np.int64)
    coarse = np.asarray(bins.coarse, dtype=np.int64)
    _require(quarter.shape == (TOTAL_BINS, 40), f"quarter shape mismatch: {quarter.shape}")
    _require(coarse.shape == (180, 40), f"coarse shape mismatch: {coarse.shape}")
    recon = np.abs(quarter.reshape(180, 4, 40).sum(axis=1) - coarse)
    coarse_ok = bool(int(recon.max()) == 0)
    _require(coarse_ok, "250ms -> 1000ms conservation failed")
    region_sums = []
    for ri, reg in enumerate(("Isocortex", "TH")):
        fs_reg = support_replay[reg]
        block = quarter[:, ri * 20 : (ri + 1) * 20]
        qsum = [int(x) for x in block.sum(axis=0)]
        _require(qsum == [int(x) for x in fs_reg["selected_fit_events"]], f"selected per-unit counts differ: {animal} {reg}")
        _require(int(block.sum()) == int(fs_reg["fit_events"]), f"region fit_events differ: {animal} {reg}")
        region_sums.append({"region": reg, "total_counts": int(block.sum()), "fit_events": int(fs_reg["fit_events"])})
    transport = {
        "GETs": int(client.request_count),
        "bytes": int(client.bytes_received),
        "offline_GETs": int(offline.request_count),
        "n_ledger": int(len(client.ledger)),
        "n_allowed": int(len(allowed)),
        "n_opens": int(len(client.opens)),
        "ledger": client.ledger,
    }
    transport_ok = bool(
        transport["GETs"] <= int(proto["animals"][animal]["n_allowed_requests"])
        and transport["bytes"] == int(target["projected_bytes"])
        and transport["offline_GETs"] == 0
        and transport["n_ledger"] == len(allowed)
    )
    _require(transport_ok, "transport budget/ledger reconciliation failed")
    gdata_checks = {
        "m3_pins_ok": True,
        "engineering_pass": bool(mrow.get("engineering_pass") is True),
        "cohort_subject_order_ok": split.get("subjects") == list(ANIMALS),
        "disjoint_7_panel": not (set(ANIMALS) & set(PANEL_7)),
        "windows_match": windows_all[0] == WINDOWS[animal],
        "sidecar_offline_ok": bool(
            transport["offline_GETs"] == 0
            and bpod is not None
            and all(str(k) in files for k in ("ap_meta", "sync", "trial", "bpod", "wheel_t", "wheel_x"))
        ),
        "transport_reconciled": transport_ok,
        "panel_matches_protocol": panel_replay == proto_panel,
        "fit_support_matches_protocol": support_replay == proto_support,
        "panel_matches_m3_results": panel_replay == mrow["panel"],
        "fit_support_matches_m3_results": support_replay == mrow["fit_support"],
        "quarter_shape_ok": quarter.shape == (TOTAL_BINS, 40),
        "coarse_conservation_ok": coarse_ok,
        "counts_conserved": bool(
            all(r["total_counts"] == r["fit_events"] for r in region_sums)
        ),
    }
    y_sha = _sha_bytes(np.ascontiguousarray(quarter.astype("<i8")).tobytes())
    return {
        "Y": quarter,
        "panel": panel_replay,
        "support": support_replay,
        "source": {
            "subject": animal,
            "eid": row["eid"],
            "pid": row["pid"],
            "lab": row["lab"],
            "window_s_half_open": windows_all[0],
            "all_m3_windows_s_half_open": windows_all,
            "projected_bytes": int(target["projected_bytes"]),
            "n_planned_ranges": int(len(target["planned_ranges"])),
            "panel": panel_replay,
            "probe_indices": list(PROBES),
            "pool_indices": list(POOL),
            "counts_sha256": y_sha,
            "counts_shape": [int(TOTAL_BINS), int(40)],
            "region_event_totals": region_sums,
            "bpod": bpod,
        },
        "transport": transport,
        "gdata_checks": gdata_checks,
    }


def run_animal_cell(animal: str) -> dict:
    _require(animal in ANIMALS, f"unknown animal: {animal}")
    t_all = time.time()
    proto, proto_info = load_protocol()
    art = verify_reference_artifacts(proto)
    loaded = load_animal_counts(proto, animal)
    Y = loaded["Y"]
    hist_full = Y.astype(np.float64)
    Yfit = hist_full[:FIT_BINS]
    Yev = hist_full[FIT_BINS:]

    # Full-pool PLDS + probe scoring.
    t0 = time.time()
    full_seed = _seed_stream("fit", "full", animal)
    full_fit = _refit(Yfit, POOL, full_seed)
    full_score = _score_subset(Y, POOL, full_fit)
    full_fit_summary = _fit_summary(full_fit)
    full_risk = _risk_summary(full_score)
    full_seconds = time.time() - t0

    # Matched historical baselines.
    t0 = time.time()
    self_risk = score_self_baselines(hist_full, Yfit)
    self_seconds = time.time() - t0

    # Small-budget observation saturation / task selection.
    t0 = time.time()
    full_params = full_fit["params"]
    decoder_arr = {
        "a": np.asarray(full_score["decoder"]["a"], dtype=np.float64),
        "W": np.asarray(full_score["decoder"]["W"], dtype=np.float64),
    }
    noise = po.effective_noise(Yfit, list(POOL), DT)
    w_task = po.build_w_task(np.asarray(full_params["A"], dtype=np.float64), decoder_arr["W"], H1S)
    ric_order = po.riccati_greedy_order(full_params, list(POOL), noise, w_task, max_steps=16)
    _require(
        len(ric_order) == 16
        and len(set(ric_order)) == 16
        and set(ric_order).issubset(set(POOL)),
        "Riccati order truncated or invalid",
    )
    small_rows = [
        {
            "strategy": "full",
            "rep": 0,
            "k": 28,
            "subset": list(POOL),
            "seed": int(full_seed),
            **full_fit_summary,
            "risk1_per_probe": full_risk["risk1_per_probe"],
            "risk2_per_probe": full_risk["risk2_per_probe"],
            "entropy1_per_probe": full_risk["entropy1_per_probe"],
            "risk1_mean": full_risk["risk1_mean"],
            "risk2_mean": full_risk["risk2_mean"],
            "entropy1_mean": full_risk["entropy1_mean"],
            "nll_finite": full_risk["nll_finite"],
            "entropy_finite": full_risk["entropy_finite"],
        }
    ]
    task_subsets = {}
    for k in (8, 16):
        subset = tuple(sorted(int(u) for u in ric_order[:k]))
        task_subsets[str(k)] = list(subset)
        seed = _seed_stream("fit", animal, "task", 0, k)
        fit = _refit(Yfit, subset, seed)
        sc = _score_subset(Y, subset, fit)
        rs = _risk_summary(sc)
        small_rows.append(
            {
                "strategy": "task",
                "rep": 0,
                "k": int(k),
                "subset": list(subset),
                "seed": int(seed),
                **_fit_summary(fit),
                **rs,
            }
        )
    for rep in range(RANDOM_REPS):
        rseed = _seed_stream("rand", animal, rep)
        order = po.random_nested_order(list(POOL), rseed)
        for k in (8, 16):
            subset = tuple(sorted(int(u) for u in order[:k]))
            seed = _seed_stream("fit", animal, "random", rep, k)
            fit = _refit(Yfit, subset, seed)
            sc = _score_subset(Y, subset, fit)
            rs = _risk_summary(sc)
            small_rows.append(
                {
                    "strategy": "random",
                    "rep": int(rep),
                    "k": int(k),
                    "subset": list(subset),
                    "seed": int(seed),
                    "random_order_seed": int(rseed),
                    **_fit_summary(fit),
                    **rs,
                }
            )
    small_seconds = time.time() - t0

    # T4 joint predictive covariance/energy and free generation.
    t0 = time.time()
    joint = joint_prediction_metrics(
        hist_full,
        decoder_arr,
        full_params,
        np.asarray(full_score["ms"], dtype=np.float64),
        np.asarray(full_score["Ps"], dtype=np.float64),
        _seed_stream("joint", animal),
    )
    t_joint = time.time() - t0
    t0 = time.time()
    freegen = free_generation_metrics(
        Yev, decoder_arr, full_params, _seed_stream("gen", animal)
    )
    t_gen = time.time() - t0

    # G-CAUSAL and G-NLB.
    t0 = time.time()
    causal_worst = po.causality_check(
        Y,
        list(POOL),
        full_fit,
        list(PROBES),
        list(CAUSAL_ORIGINS),
        DT,
        HORIZON,
        N_GRID,
        MC_DRAWS,
    )
    causal_pass = bool(causal_worst == 0.0)
    t_causal = time.time() - t0

    Yperm = Yfit.copy()
    perm_rng = np.random.default_rng(991)
    for j in PROBES:
        Yperm[:, j] = perm_rng.permutation(Yfit[:, j])
    perm_fit = _refit(Yperm, POOL, full_seed)
    nlb_maxdiff = 0.0
    for key in ("A", "Q", "C", "b", "mu0", "V0"):
        nlb_maxdiff = max(
            nlb_maxdiff,
            float(
                np.abs(
                    np.asarray(full_fit["params"][key], dtype=np.float64)
                    - np.asarray(perm_fit["params"][key], dtype=np.float64)
                ).max()
            ),
        )
    nlb_pass = bool(nlb_maxdiff == 0.0)

    # G-FIN.
    all_risks = [full_risk, *[r for r in self_risk.values()]]
    small_fits = small_rows
    fin_finite = bool(
        all(rr["nll_finite"] for rr in all_risks)
        and all(r.get("nll_finite", False) and r.get("entropy_finite", False) for r in small_rows)
        and all(math.isfinite(float(v)) for v in joint["metrics"].values())
        and all(math.isfinite(float(v)) for v in freegen["metrics"].values())
        and all(r["params_finite"] for r in small_rows)
        and full_fit_summary["params_finite"]
    )
    max_rho = max([float(r["spectral_radius_A"]) for r in small_rows] + [full_fit_summary["spectral_radius_A"]])
    fin_spectral = bool(max_rho <= EMCFG["spectral_cap"] + SPECTRAL_TOL)
    g_fin_pass = bool(fin_finite and fin_spectral)
    gdata_pass = bool(all(loaded["gdata_checks"].values()))

    gates = {
        "G-PROTO": bool(proto_info["pass"] and art["pass"]),
        "G-DATA": gdata_pass,
        "G-FIN": g_fin_pass,
        "G-CAUSAL": causal_pass,
        "G-NLB": nlb_pass,
    }
    cell = {
        "schema": CELL_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "animal": animal,
        "scored": False,
        "promotion": "none",
        "source": loaded["source"],
        "transport": loaded["transport"],
        "gdata_checks": loaded["gdata_checks"],
        "model_full": {
            "seed": int(full_seed),
            **full_fit_summary,
            "fit_seconds": float(full_seconds),
        },
        "risk": {
            "full": full_risk,
            "self": self_risk,
            "endpoints": {
                "delta_cross_1s": float(
                    np.mean(
                        np.asarray(self_risk["C2"]["risk1_per_probe"])
                        - np.asarray(full_risk["risk1_per_probe"])
                    )
                ),
                "delta_dyn_ewma_1s": float(
                    np.mean(
                        np.asarray(self_risk["C1"]["risk1_per_probe"])
                        - np.asarray(full_risk["risk1_per_probe"])
                    )
                ),
                "delta_dyn_cbest_1s": float(
                    np.mean(
                        np.minimum(
                            np.asarray(self_risk["C1"]["risk1_per_probe"]),
                            np.asarray(self_risk["C2"]["risk1_per_probe"]),
                        )
                        - np.asarray(full_risk["risk1_per_probe"])
                    )
                ),
                "delta_cross_2s": float(
                    np.mean(
                        np.asarray(self_risk["C2"]["risk2_per_probe"])
                        - np.asarray(full_risk["risk2_per_probe"])
                    )
                ),
                "delta_dyn_ewma_2s": float(
                    np.mean(
                        np.asarray(self_risk["C1"]["risk2_per_probe"])
                        - np.asarray(full_risk["risk2_per_probe"])
                    )
                ),
                "delta_c0_1s": float(
                    np.mean(
                        np.asarray(self_risk["C0"]["risk1_per_probe"])
                        - np.asarray(full_risk["risk1_per_probe"])
                    )
                ),
            },
        },
        "small_budget": {
            "k_grid": list(K_GRID),
            "random_reps": int(RANDOM_REPS),
            "riccati_order": [int(u) for u in ric_order],
            "task_subsets": task_subsets,
            "rows": small_rows,
            "seconds": float(small_seconds),
        },
        "joint_prediction": joint,
        "free_generation": freegen,
        "gates": gates,
        "gate_details": {
            "causal_worst_abs_diff": float(causal_worst),
            "nlb_max_abs_diff": float(nlb_maxdiff),
            "max_spectral_radius_A": float(max_rho),
            "spectral_tol": float(SPECTRAL_TOL),
            "all_scalars_finite": bool(fin_finite),
        },
        "seconds": {
            "full_fit_and_score": float(full_seconds),
            "self_baselines": float(self_seconds),
            "small_budget": float(small_seconds),
            "joint": float(t_joint),
            "free_generation": float(t_gen),
            "causal": float(t_causal),
            "total": float(time.time() - t_all),
        },
    }
    _require(all(gates.values()), f"animal gates failed for {animal}: {gates}")
    out_path = contract.ROOT / CELL_DIR / f"{animal}_external_mouse_replication_cell.json"
    _write_json(out_path, cell)
    print(
        json.dumps(
            {
                "animal": animal,
                "cell_path": str(out_path.relative_to(contract.ROOT)),
                "delta_cross_1s": cell["risk"]["endpoints"]["delta_cross_1s"],
                "delta_dyn_ewma_1s": cell["risk"]["endpoints"]["delta_dyn_ewma_1s"],
                "gates": gates,
                "seconds": cell["seconds"]["total"],
            },
            indent=1,
            sort_keys=True,
        )
    )
    return cell


def _stat_summary(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    k = int((a > 0).sum())
    n = int(a.size)
    p = float(sum(math.comb(n, i) for i in range(k, n + 1)) / (2**n)) if n else None
    return {
        "n": n,
        "values": [float(x) for x in a],
        "mean": float(a.mean()) if n else None,
        "median": float(np.median(a)) if n else None,
        "min": float(a.min()) if n else None,
        "max": float(a.max()) if n else None,
        "n_positive": k,
        "n_negative": int((a < 0).sum()),
        "n_zero": int((a == 0).sum()),
        "sign_test_one_sided_p_positive": p,
    }


def _load_cells(proto: dict) -> dict[str, dict]:
    cells = {}
    for animal in ANIMALS:
        rel = f"{CELL_DIR}/{animal}_external_mouse_replication_cell.json"
        path = contract.ROOT / rel
        _require(path.is_file(), f"cell missing: {rel}")
        cell = json.loads(path.read_text(encoding="utf-8"))
        _require(cell.get("schema") == CELL_SCHEMA, f"cell schema mismatch: {rel}")
        _require(cell.get("animal") == animal, f"cell animal mismatch: {rel}")
        _require(cell.get("protocol_sha256") == PROTOCOL_SHA256, f"cell protocol SHA mismatch: {rel}")
        _require(cell.get("scored") is False and cell.get("promotion") == "none", f"cell flags mismatch: {rel}")
        cells[animal] = cell
    return cells


def _analyze_cell(cell: dict) -> dict:
    animal = cell["animal"]
    full = cell["risk"]["full"]
    self_risk = cell["risk"]["self"]
    ep = cell["risk"]["endpoints"]
    rows = cell["small_budget"]["rows"]
    task_by_k = {}
    random_by_k = {}
    for k in (8, 16):
        trow = next(r for r in rows if r["strategy"] == "task" and int(r["k"]) == k)
        task_by_k[str(k)] = {
            "risk1_per_probe": [float(x) for x in trow["risk1_per_probe"]],
            "risk1_mean": float(trow["risk1_mean"]),
        }
        rrows = [r for r in rows if r["strategy"] == "random" and int(r["k"]) == k]
        mat = np.mean(np.stack([np.asarray(r["risk1_per_probe"], dtype=np.float64) for r in rrows], axis=0), axis=0)
        random_by_k[str(k)] = {
            "risk1_per_probe": [float(x) for x in mat],
            "risk1_mean": float(mat.mean()),
            "n_reps": len(rrows),
        }
    full_row = next(r for r in rows if r["strategy"] == "full")
    risk_full_mean = float(full_row["risk1_mean"])
    delta_task_by_k = {
        str(k): float(
            np.mean(
                np.asarray(random_by_k[str(k)]["risk1_per_probe"])
                - np.asarray(task_by_k[str(k)]["risk1_per_probe"])
            )
        )
        for k in (8, 16)
    }
    delta_task = float(np.mean([delta_task_by_k["8"], delta_task_by_k["16"]]))
    risk8 = float(task_by_k["8"]["risk1_mean"])
    risk16 = float(task_by_k["16"]["risk1_mean"])
    risk28 = risk_full_mean
    rel_gain_8_16 = float((risk8 - risk16) / risk8) if risk8 > 0 else 0.0
    rel_gain_16_28 = float((risk16 - risk28) / risk16) if risk16 > 0 else 0.0
    if (
        rel_gain_8_16 > 0
        and rel_gain_16_28 < 0.5 * rel_gain_8_16
        and rel_gain_16_28 < 0.01
    ):
        sat_label = "saturated_at_16"
    elif rel_gain_16_28 <= 0:
        sat_label = "no_gain_16_to_full"
    else:
        sat_label = "not_saturated_at_16"
    r8 = float(random_by_k["8"]["risk1_mean"])
    r16 = float(random_by_k["16"]["risk1_mean"])
    random_rel_gain_8_16 = float((r8 - r16) / r8) if r8 > 0 else 0.0
    random_rel_gain_16_28 = float((r16 - risk28) / r16) if r16 > 0 else 0.0
    if (
        random_rel_gain_8_16 > 0
        and random_rel_gain_16_28 < 0.5 * random_rel_gain_8_16
        and random_rel_gain_16_28 < 0.01
    ):
        random_sat_label = "saturated_at_16"
    elif random_rel_gain_16_28 <= 0:
        random_sat_label = "no_gain_16_to_full"
    else:
        random_sat_label = "not_saturated_at_16"
    return {
        "animal": animal,
        "full_model": {
            "seed": int(cell["model_full"]["seed"]),
            "em_iterations": int(cell["model_full"]["em_iterations"]),
            "converged": bool(cell["model_full"]["converged"]),
            "fit_loglik_laplace": float(cell["model_full"]["fit_loglik_laplace"]),
            "spectral_radius_A": float(cell["model_full"]["spectral_radius_A"]),
        },
        "endpoints": {k: float(ep[k]) for k in (
            "delta_cross_1s",
            "delta_dyn_ewma_1s",
            "delta_dyn_cbest_1s",
            "delta_cross_2s",
            "delta_dyn_ewma_2s",
            "delta_c0_1s",
        )},
        "full_risk": {
            "risk1_mean": float(full["risk1_mean"]),
            "risk2_mean": float(full["risk2_mean"]),
            "entropy1_mean": float(full["entropy1_mean"]),
            "risk1_per_probe": [float(x) for x in full["risk1_per_probe"]],
        },
        "self_risk": {
            arm: {
                "risk1_mean": float(self_risk[arm]["risk1_mean"]),
                "risk2_mean": float(self_risk[arm]["risk2_mean"]),
                "risk1_per_probe": [float(x) for x in self_risk[arm]["risk1_per_probe"]],
            }
            for arm in ("C0", "C1", "C2")
        },
        "small_budget": {
            "task_by_k": task_by_k,
            "random_by_k": random_by_k,
            "delta_task_by_k": delta_task_by_k,
            "delta_task_vs_random_1s": delta_task,
            "risk_curve": {"8": risk8, "16": risk16, "28": risk28},
            "rel_gain_8_16": rel_gain_8_16,
            "rel_gain_16_28": rel_gain_16_28,
            "saturation_label": sat_label,
            "random_curve": {"8": r8, "16": r16, "28": risk28},
            "random_rel_gain_8_16": random_rel_gain_8_16,
            "random_rel_gain_16_28": random_rel_gain_16_28,
            "random_saturation_label": random_sat_label,
            "n_subset_fits": int(sum(1 for r in rows if r["strategy"] != "full")),
            "converged_false_count": int(sum(1 for r in rows if not r["converged"])),
            "max_spectral_radius_A": float(max(float(r["spectral_radius_A"]) for r in rows)),
        },
        "joint_prediction": {k: float(v) for k, v in cell["joint_prediction"]["metrics"].items()},
        "free_generation": {k: float(v) for k, v in cell["free_generation"]["metrics"].items()},
        "counts": {
            "counts_sha256": cell["source"]["counts_sha256"],
            "counts_shape": cell["source"]["counts_shape"],
            "region_event_totals": cell["source"]["region_event_totals"],
        },
        "transport": {
            "GETs": int(cell["transport"]["GETs"]),
            "bytes": int(cell["transport"]["bytes"]),
            "offline_GETs": int(cell["transport"]["offline_GETs"]),
            "n_ledger": int(cell["transport"]["n_ledger"]),
            "n_allowed": int(cell["transport"]["n_allowed"]),
        },
    }


def _branch_label(values: list[float], positive: str, otherwise: str) -> tuple[str, dict]:
    s = _stat_summary(values)
    ok = bool(s["n_positive"] >= REQUIRED_POSITIVE and float(s["mean"]) > 0.0)
    return (positive if ok else otherwise), s


def build_score(
    cells: dict[str, dict],
    proto: dict,
    proto_info: dict,
    art: dict,
    *,
    include_timing: bool,
) -> dict:
    _require(tuple(ANIMALS) == tuple(proto.get("animals_order", [])), "protocol animals mismatch")
    per_animal = {a: _analyze_cell(cells[a]) for a in ANIMALS}

    t1_vals = [per_animal[a]["endpoints"]["delta_cross_1s"] for a in ANIMALS]
    t2_vals = [per_animal[a]["endpoints"]["delta_dyn_ewma_1s"] for a in ANIMALS]
    t2_cbest_vals = [per_animal[a]["endpoints"]["delta_dyn_cbest_1s"] for a in ANIMALS]
    t3_vals = [per_animal[a]["small_budget"]["delta_task_vs_random_1s"] for a in ANIMALS]
    t1_label, t1_summary = _branch_label(t1_vals, "cross_unit_supported", "cross_unit_not_supported")
    t2_label, t2_summary = _branch_label(t2_vals, "dynamic_vs_ewma_supported", "dynamic_vs_ewma_not_supported")
    t3_label, t3_summary = _branch_label(t3_vals, "task_selection_supported", "task_selection_not_supported")

    # Cohort summaries.
    endpoint_summaries = {
        key: _stat_summary([per_animal[a]["endpoints"][key] for a in ANIMALS])
        for key in per_animal[ANIMALS[0]]["endpoints"]
    }
    small_by_k = {}
    for k in (8, 16, 28):
        key = str(k)
        small_by_k[key] = {
            "task_risk1_mean": _stat_summary(
                [per_animal[a]["small_budget"]["task_by_k"][key]["risk1_mean"] for a in ANIMALS]
                if key in ("8", "16")
                else [per_animal[a]["small_budget"]["risk_curve"]["28"] for a in ANIMALS]
            ),
            "random_risk1_mean": _stat_summary(
                [per_animal[a]["small_budget"]["random_by_k"][key]["risk1_mean"] for a in ANIMALS]
                if key in ("8", "16")
                else [per_animal[a]["small_budget"]["random_curve"]["28"] for a in ANIMALS]
            ),
            "delta_task_vs_random": _stat_summary(
                [per_animal[a]["small_budget"]["delta_task_by_k"][key] for a in ANIMALS]
                if key in ("8", "16")
                else [0.0 for _ in ANIMALS]
            ),
        }
    sat_field = "saturation_label"
    cohort = {
        "n_animals": int(len(ANIMALS)),
        "endpoint_summaries": endpoint_summaries,
        "small_budget_by_k": small_by_k,
        "saturation_labels_task": {
            a: per_animal[a]["small_budget"][sat_field] for a in ANIMALS
        },
        "saturation_labels_random": {
            a: per_animal[a]["small_budget"]["random_saturation_label"] for a in ANIMALS
        },
        "rel_gain_8_16_task": _stat_summary(
            [per_animal[a]["small_budget"]["rel_gain_8_16"] for a in ANIMALS]
        ),
        "rel_gain_16_28_task": _stat_summary(
            [per_animal[a]["small_budget"]["rel_gain_16_28"] for a in ANIMALS]
        ),
        "rel_gain_8_16_random": _stat_summary(
            [per_animal[a]["small_budget"]["random_rel_gain_8_16"] for a in ANIMALS]
        ),
        "rel_gain_16_28_random": _stat_summary(
            [per_animal[a]["small_budget"]["random_rel_gain_16_28"] for a in ANIMALS]
        ),
        "joint_prediction": {
            key: _stat_summary([per_animal[a]["joint_prediction"][key] for a in ANIMALS])
            for key in per_animal[ANIMALS[0]]["joint_prediction"]
        },
        "free_generation": {
            key: _stat_summary([per_animal[a]["free_generation"][key] for a in ANIMALS])
            for key in per_animal[ANIMALS[0]]["free_generation"]
        },
        "transport_totals": {
            "GETs": int(sum(per_animal[a]["transport"]["GETs"] for a in ANIMALS)),
            "bytes": int(sum(per_animal[a]["transport"]["bytes"] for a in ANIMALS)),
            "offline_GETs": int(sum(per_animal[a]["transport"]["offline_GETs"] for a in ANIMALS)),
            "n_ledger": int(sum(per_animal[a]["transport"]["n_ledger"] for a in ANIMALS)),
        },
        "converged_false_counts": {
            a: int(per_animal[a]["small_budget"]["converged_false_count"]) for a in ANIMALS
        },
        "max_spectral_radius_A": float(
            max(per_animal[a]["small_budget"]["max_spectral_radius_A"] for a in ANIMALS)
        ),
    }
    branch_readout = {
        "T1_cross_unit_prediction": {
            "metric": "delta_cross_1s",
            "label": t1_label,
            "summary": t1_summary,
            "rule": "n_positive >= 5 of 6 and cohort mean > 0",
        },
        "T2_dynamic_vs_ewma": {
            "metric": "delta_dyn_ewma_1s",
            "label": t2_label,
            "summary": t2_summary,
            "sensitivity_cbest": _stat_summary(t2_cbest_vals),
            "rule": "n_positive >= 5 of 6 and cohort mean > 0",
        },
        "T3_small_budget": {
            "metric": "delta_task_vs_random_1s",
            "label": t3_label,
            "summary": t3_summary,
            "rule": "n_positive >= 5 of 6 and cohort mean > 0",
            "saturation_task_labels": cohort["saturation_labels_task"],
            "saturation_random_labels": cohort["saturation_labels_random"],
        },
        "T4_joint_generation": {
            "descriptive_only": True,
            "joint_prediction": cohort["joint_prediction"],
            "free_generation": cohort["free_generation"],
        },
    }
    gates = {
        "G-PROTO": bool(
            proto_info["pass"]
            and proto_info["protocol_recalculated_sha256"] == PROTOCOL_SHA256
            and art["pass"]
        ),
        "G-DATA": bool(
            all(bool(cells[a]["gates"]["G-DATA"]) for a in ANIMALS)
            and all(bool(cells[a]["gdata_checks"]) for a in ANIMALS)
        ),
        "G-FIN": bool(all(bool(cells[a]["gates"]["G-FIN"]) for a in ANIMALS)),
        "G-CAUSAL": bool(all(bool(cells[a]["gates"]["G-CAUSAL"]) for a in ANIMALS)),
        "G-NLB": bool(all(bool(cells[a]["gates"]["G-NLB"]) for a in ANIMALS)),
    }
    score = {
        "schema": SCORE_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "scored": False,
        "promotion": "none",
        "disclosures": proto.get("disclosures", []),
        "non_goals": proto.get("non_goals", []),
        "reference_artifacts": art,
        "per_animal": per_animal,
        "cohort": cohort,
        "branch_readout": branch_readout,
        "gates": gates,
        "all_gates_pass": bool(all(gates.values())),
        "aggregate_seconds": 0.0,
    }
    if include_timing:
        score["created_utc"] = _utc_now()
    else:
        score["created_utc"] = None
        score["aggregate_seconds"] = 0.0
    return score


def run_aggregate() -> dict:
    t0 = time.time()
    proto, proto_info = load_protocol()
    art = verify_reference_artifacts(proto)
    cells = _load_cells(proto)
    score = build_score(cells, proto, proto_info, art, include_timing=True)
    score["aggregate_seconds"] = float(time.time() - t0)
    _require(score["all_gates_pass"], f"aggregate gates failed: {score['gates']}")
    path = contract.ROOT / SCORE_PATH
    _write_json(path, score)
    print(
        json.dumps(
            {
                "score_path": SCORE_PATH,
                "branch_labels": {
                    k: v.get("label") for k, v in score["branch_readout"].items() if "label" in v
                },
                "gates": score["gates"],
                "all_gates_pass": score["all_gates_pass"],
                "aggregate_seconds": score["aggregate_seconds"],
            },
            indent=1,
            sort_keys=True,
        )
    )
    return score


def _numeric_diff(x: Any, y: Any, path: str = "root", diffs: list | None = None) -> tuple[float, list]:
    if diffs is None:
        diffs = []
    if isinstance(x, dict) and isinstance(y, dict):
        keys = sorted(set(x) | set(y))
        max_d = 0.0
        for k in keys:
            if k not in x or k not in y:
                diffs.append(f"{path}.{k}: missing on one side")
                continue
            d, _ = _numeric_diff(x[k], y[k], f"{path}.{k}", diffs)
            max_d = max(max_d, d)
        return max_d, diffs
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            diffs.append(f"{path}: list len {len(x)} != {len(y)}")
            return float("inf"), diffs
        max_d = 0.0
        for i, (a, b) in enumerate(zip(x, y)):
            d, _ = _numeric_diff(a, b, f"{path}[{i}]", diffs)
            max_d = max(max_d, d)
        return max_d, diffs
    if isinstance(x, bool) or isinstance(y, bool):
        if x != y:
            diffs.append(f"{path}: {x} != {y}")
            return float("inf"), diffs
        return 0.0, diffs
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        if not (math.isfinite(float(x)) and math.isfinite(float(y))):
            if x == y:
                return 0.0, diffs
            diffs.append(f"{path}: nonfinite {x} != {y}")
            return float("inf"), diffs
        d = float(abs(float(x) - float(y)))
        if d != 0.0:
            diffs.append(f"{path}: {x} != {y}")
        return d, diffs
    if x != y:
        diffs.append(f"{path}: {x!r} != {y!r}")
        return float("inf"), diffs
    return 0.0, diffs


def run_validate() -> dict:
    proto, proto_info = load_protocol()
    art = verify_reference_artifacts(proto)
    cells = _load_cells(proto)
    score_path = contract.ROOT / SCORE_PATH
    _require(score_path.exists(), f"score missing: {SCORE_PATH}")
    stored = json.loads(score_path.read_text())
    recomputed = build_score(cells, proto, proto_info, art, include_timing=False)
    agg_max_diff = 0.0
    agg_diffs: list = []
    for a in ANIMALS:
        fresh = _analyze_cell(cells[a])
        d, ds = _numeric_diff(fresh, stored["per_animal"][a], f"per_animal.{a}")
        agg_max_diff = max(agg_max_diff, float(d))
        agg_diffs.extend(ds)
    stored_cmp = dict(stored)
    stored_cmp.pop("created_utc", None)
    stored_cmp.pop("aggregate_seconds", None)
    rec_cmp = dict(recomputed)
    rec_cmp.pop("created_utc", None)
    rec_cmp.pop("aggregate_seconds", None)
    delta_max_diff, delta_diffs = _numeric_diff(rec_cmp, stored_cmp, "score")
    cell_gates = {
        g: bool(
            all(bool(cells[a]["gates"][g]) for a in ANIMALS)
            if g != "G-PROTO"
            else bool(proto_info["pass"] and art["pass"])
        )
        for g in GATE_NAMES
    }
    score_gates = {g: bool(stored.get("gates", {}).get(g, False)) for g in GATE_NAMES}
    gates_match = bool(cell_gates == score_gates)
    branch_ok = bool(
        stored.get("branch_readout") == recomputed.get("branch_readout")
        and stored.get("cohort") == recomputed.get("cohort")
    )
    flags_ok = bool(stored.get("scored") is False and stored.get("promotion") == "none")
    all_gates_pass = bool(
        all(cell_gates.values())
        and all(score_gates.values())
        and gates_match
        and bool(stored.get("all_gates_pass", False))
        and bool(recomputed.get("all_gates_pass", False))
    )
    all_pass = bool(
        all_gates_pass
        and agg_max_diff == 0.0
        and len(agg_diffs) == 0
        and delta_max_diff == 0.0
        and len(delta_diffs) == 0
        and branch_ok
        and flags_ok
        and art["pass"]
    )
    validation = {
        "schema": VALIDATION_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "score_path": SCORE_PATH,
        "score_sha256": _sha_file(score_path),
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "reference_artifacts": {
            "n_checked": int(art["n_checked"]),
            "pass": bool(art["pass"]),
            "mismatches": art["mismatches"],
            "checked_sha256": art["checked_sha256"],
        },
        "aggregate_recompute_max_abs_diff": float(agg_max_diff),
        "aggregate_recompute_mismatches": agg_diffs,
        "delta_max_diff": float(delta_max_diff),
        "score_recompute_max_abs_diff": float(delta_max_diff),
        "score_recompute_mismatches": delta_diffs,
        "cell_gates": cell_gates,
        "score_gates": score_gates,
        "gates_match": gates_match,
        "branch_ok": branch_ok,
        "flags_ok": flags_ok,
        "all_gates_pass": all_gates_pass,
        "all_pass": all_pass,
    }
    path = contract.ROOT / VALIDATION_PATH
    _write_json(path, validation)
    print(
        json.dumps(
            {
                "validation_path": VALIDATION_PATH,
                "all_pass": all_pass,
                "all_gates_pass": all_gates_pass,
                "aggregate_recompute_max_abs_diff": agg_max_diff,
                "delta_max_diff": delta_max_diff,
                "cell_gates": cell_gates,
                "reference_artifacts_mismatches": len(art["mismatches"]),
            },
            indent=1,
            sort_keys=True,
        )
    )
    _require(all_pass, f"validation failed: {validation}")
    return validation


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "animal-cell", "aggregate", "validate"])
    ap.add_argument("animal", nargs="?")
    args = ap.parse_args(argv)
    if args.cmd == "check":
        proto, info = load_protocol()
        art = verify_reference_artifacts(proto)
        print(
            json.dumps(
                {
                    "G-PROTO": info,
                    "reference_artifacts": {
                        "n_checked": art["n_checked"],
                        "pass": art["pass"],
                        "mismatches": art["mismatches"],
                    },
                },
                indent=1,
                sort_keys=True,
            )
        )
        _require(art["pass"], "reference artifact SHA mismatch")
    elif args.cmd == "animal-cell":
        _require(args.animal in ANIMALS, f"animal required; one of {ANIMALS}")
        run_animal_cell(args.animal)
    elif args.cmd == "aggregate":
        run_aggregate()
    elif args.cmd == "validate":
        run_validate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
