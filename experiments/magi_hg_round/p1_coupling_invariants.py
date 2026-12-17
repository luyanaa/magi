"""MAGI-HG P1 coupling invariants: frozen protocol runner.

Read-only use of queued data, PLDS fit, filtering, probe decoders, and archived
P1/P2 artifacts. All newly written outputs are this task's dedicated files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_plds
from experiments.magi_hg_round import p2_cosmoothing as p2
from experiments.magi_hg_round import p2_fixed_model as pf

PROTOCOL_PATH = "results/magi_hg/p1_coupling_invariants_protocol.json"
PROTOCOL_SHA256 = "1fc4a6add29562aa818ae80946a16305db1d7b34f3b83480c38befa60537b488"
DESIGN_DOC = "docs/MAGI_HG_P1_COUPLING_INVARIANTS_DESIGN.zh-CN.md"
CELL_DIR = "results/magi_hg/p1_coupling_invariants_cells"
SCORE_PATH = "results/magi_hg/p1_coupling_invariants_score.json"
VALIDATION_PATH = "results/magi_hg/p1_coupling_invariants_validation.json"

SCHEMA = "magi_hg.p1_coupling_invariants.protocol.v1"
CELL_SCHEMA = "magi_hg.p1_coupling_invariants.cell.v1"
SCORE_SCHEMA = "magi_hg.p1_coupling_invariants.score.v1"
VALIDATION_SCHEMA = "magi_hg.p1_coupling_invariants.validation.v1"

ANIMALS = (
    "CSH_ZAD_025",
    "DY_009",
    "DY_016",
    "KS043",
    "PL033",
    "PL050",
    "UCLA048",
)
POOL_SIZES = {
    "CSH_ZAD_025": 44,
    "DY_009": 58,
    "DY_016": 101,
    "KS043": 31,
    "PL033": 19,
    "PL050": 22,
    "UCLA048": 31,
}
D_GRID = (2, 4, 8)
DT = 0.25
BIN_MS = 250
FIT_BINS = 440
EVAL_BINS = 280
TOTAL_BINS = 720
HORIZON = 8
H1S = 4
H2S = 8
N_ORIGINS = 48
HELDOUT_N = 12
HELDOUT_SEED = 4242
DECODER_RIDGE = 1e-6
N_GRID = 200
MC_DRAWS = 256
MC_SEED_BASE = 90601
MC_SEED_STRIDE = 7919
EMCFG = {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995}
SPEC_CAP = 0.995
GAUGE_DIRECT_TOL = 1e-9
GAUGE_REFILTER_TOL = 1e-6
REPRO_TOL = 1e-12
N_REFS = 21
NLB_SEED = 991
NLB_D = 4

# Frozen endpoint spelling in the protocol's gauge.fields list (19 items).
GAUGE_FIELDS = (
    "shared_variance_fraction",
    "tr_V_shared",
    "sum_raw",
    "shared_fisher_trace",
    "shared_fisher_eff_rank",
    "shared_fisher_max_eig_frac",
    "obs_cov_trace",
    "obs_cov_eff_rank",
    "obs_cov_max_eig_frac",
    "task_cov_bar",
    "task_fisher_bar",
    "task_cov_G4",
    "task_fisher_G4",
    "task_cov_G8",
    "task_fisher_G8",
    "task_fisher_state_mean",
    "task_fisher_state_cv",
    "task_fisher_state_q10",
    "task_fisher_state_q90",
)
PRIMARY_METRIC = "shared_variance_fraction"
METRIC_FIELDS = (
    "shared_variance_fraction",
    "shared_fisher_trace",
    "shared_fisher_eff_rank",
    "shared_fisher_max_eig_frac",
    "task_fisher_bar",
    "task_fisher_G4",
    "task_fisher_G8",
    "task_fisher_state_mean",
)
SECONDARY_METRICS = (
    "shared_fisher_trace",
    "shared_fisher_eff_rank",
    "shared_fisher_max_eig_frac",
    "task_fisher_bar",
    "task_fisher_G4",
    "task_fisher_G8",
    "task_fisher_state_mean",
)
RELATION_METRICS = (
    "shared_variance_fraction",
    "tr_V_shared",
    "sum_raw",
    "shared_fisher_trace",
    "shared_fisher_eff_rank",
    "shared_fisher_max_eig_frac",
    "obs_cov_trace",
    "obs_cov_eff_rank",
    "obs_cov_max_eig_frac",
    "task_fisher_bar",
    "task_fisher_G4",
    "task_fisher_G8",
    "task_fisher_state_mean",
)
GATE_NAMES = ("G-PROTO", "G-DATA", "G-REPRO", "G-FIN", "G-GAUGE", "G-CAUSAL", "G-NLB")


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise SystemExit(f"ERROR: {msg}")


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _expected_origins() -> list[int]:
    return [int(480 + 4 * i) for i in range(N_ORIGINS)]


def _sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


def _orth(rng: np.random.Generator, d: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    diag = np.diag(r)
    signs = np.where(diag < 0.0, -1.0, 1.0)
    return q * signs[None, :]


def load_protocol() -> tuple[dict, dict]:
    path = contract.ROOT / PROTOCOL_PATH
    _require(path.exists(), f"protocol missing: {PROTOCOL_PATH}")
    raw = path.read_bytes()
    recalc = _sha_bytes(raw)
    proto = json.loads(raw.decode())
    geom = proto.get("geometry", {})
    dm = proto.get("dimension_grid", {})
    model = proto.get("model", {})
    pp = proto.get("probe_and_pool", {})
    inv = proto.get("invariants", {})
    gauge = proto.get("gauge", {})
    branches = proto.get("branch_rules", {})
    design_path = contract.ROOT / DESIGN_DOC
    design_sha = _sha_file(design_path) if design_path.exists() else None
    checks = {
        "sha_matches_constant": bool(recalc == PROTOCOL_SHA256),
        "schema_ok": bool(proto.get("schema") == SCHEMA),
        "design_doc_ok": bool(
            design_path.exists()
            and proto.get("design_doc") == DESIGN_DOC
            and proto.get("design_doc_sha256") == design_sha
        ),
        "animals_ok": bool(tuple(proto.get("animals", [])) == ANIMALS),
        "dims_ok": bool(
            tuple(dm.get("latent_dims", [])) == D_GRID
            and bool(dm.get("paired_across_d", False))
        ),
        "geometry_ok": bool(
            int(geom.get("bin_ms", -1)) == BIN_MS
            and float(geom.get("dt", -1)) == DT
            and int(geom.get("fit_bins", -1)) == FIT_BINS
            and int(geom.get("eval_bins", -1)) == EVAL_BINS
            and int(geom.get("total_bins", -1)) == TOTAL_BINS
            and int(geom.get("horizon_bins", -1)) == HORIZON
            and int(geom.get("h1s_bins", -1)) == H1S
            and int(geom.get("h2s_bins", -1)) == H2S
            and int(geom.get("n_origins", -1)) == N_ORIGINS
            and tuple(geom.get("origins_r0_abs", [])) == tuple(_expected_origins())
            and int(geom.get("heldout_n", -1)) == HELDOUT_N
            and int(geom.get("heldout_seed", -1)) == HELDOUT_SEED
            and int(geom.get("n_grid", -1)) == N_GRID
            and int(geom.get("mc_draws", -1)) == MC_DRAWS
            and int(geom.get("mc_seed_base", -1)) == MC_SEED_BASE
            and int(geom.get("mc_seed_stride", -1)) == MC_SEED_STRIDE
            and float(geom.get("decoder_ridge", -1)) == DECODER_RIDGE
        ),
        "em_config_ok": bool(
            int(model.get("em_config", {}).get("max_iterations", -1)) == EMCFG["max_iterations"]
            and float(model.get("em_config", {}).get("rel_tol", -1)) == EMCFG["rel_tol"]
            and float(model.get("em_config", {}).get("spectral_cap", -1)) == EMCFG["spectral_cap"]
        ),
        "probe_pool_ok": bool(
            bool(pp.get("probes_never_enter_plds_fit", False))
            and dict(pp.get("pool_sizes", {})) == POOL_SIZES
        ),
        "invariant_flags_ok": bool(
            bool(inv.get("fit_window_only", False))
            and bool(inv.get("eval_window_never_used_for_estimation", False))
            and tuple(inv.get("local_fisher", {}).get("finite_horizon", {}).get("L_list", [])) == (4, 8)
        ),
        "gauge_fields_ok": bool(
            tuple(gauge.get("fields", [])) == GAUGE_FIELDS
            and len(gauge.get("fields", [])) == 19
            and "trace_Jbar" not in gauge.get("fields", [])
            and float(gauge.get("direct_tol_rel", -1)) == GAUGE_DIRECT_TOL
            and float(gauge.get("refilter_tol_rel", -1)) == GAUGE_REFILTER_TOL
        ),
        "branch_rules_ok": bool(
            branches.get("primary_metric") == PRIMARY_METRIC
            and "shared_variance_increases_with_d" in str(branches.get("increases", ""))
            and "shared_variance_decreases_with_d" in str(branches.get("decreases", ""))
            and branches.get("otherwise") == "shared_variance_mixed_or_flat"
        ),
        "refs_count_ok": bool(len(proto.get("reference_artifacts", {})) == N_REFS),
        "scored_false": bool(proto.get("scored") is False),
        "promotion_none": bool(proto.get("promotion") == "none"),
        "execution_revisions_ok": bool(
            isinstance(proto.get("execution_revisions"), list)
            and len(proto.get("execution_revisions")) == 1
            and proto["execution_revisions"][0].get("revision") == 1
            and proto["execution_revisions"][0].get("field") == "gauge.refilter_tol_rel"
            and float(proto["execution_revisions"][0].get("old", -1)) == 1e-8
            and float(proto["execution_revisions"][0].get("new", -1)) == 1e-6
            and proto["execution_revisions"][0].get("all_other_protocol_fields_unchanged") is True
        ),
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


def _load_archived_cell(animal: str, proto: dict, kind: str) -> tuple[dict, str]:
    refs = proto["reference_artifacts"]
    if kind == "fixed":
        rel = f"results/magi_hg/p2_fixed_model_cells/{animal}_fixed_model_cell.json"
        proto_rel = "results/magi_hg/p2_fixed_model_protocol.json"
    elif kind == "obs":
        rel = f"results/magi_hg/p2_obs_scaling_cells/{animal}_obs_scaling_cell.json"
        proto_rel = "results/magi_hg/p2_obs_scaling_protocol.json"
    else:
        raise ValueError(kind)
    _require(rel in refs, f"archived cell not frozen in references: {rel}")
    path = contract.ROOT / rel
    _require(path.exists(), f"archived cell missing: {rel}")
    raw = path.read_bytes()
    sha = _sha_bytes(raw)
    _require(sha == refs[rel], f"archived cell SHA mismatch: {rel}")
    cell = json.loads(raw.decode())
    _require(cell.get("animal") == animal, f"archived cell animal mismatch: {rel}")
    _require(cell.get("protocol_sha256") == refs[proto_rel], f"archived cell protocol SHA mismatch: {rel}")
    return cell, sha


def _fit_plds(Ypool: np.ndarray, d: int, seed: int):
    fit = m6_plds.fit_plds(
        np.asarray(Ypool, dtype=np.float64),
        int(d),
        DT,
        "poisson",
        dict(EMCFG),
        np.random.default_rng(int(seed)),
    )
    _require(fit is not None and "params" in fit, f"fit_plds failed for d={d}")
    return fit


def _filter_series(Ypool: np.ndarray, params: dict, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    res = p2.filter_history_masked(
        Ypool, params, "poisson", DT, [], return_series=True, n_steps=int(n_steps)
    )
    ms = np.asarray(res[2], dtype=np.float64)
    P = np.asarray(res[3], dtype=np.float64)
    _require(ms.shape[0] >= int(n_steps), f"filter series too short: {ms.shape}")
    return ms[: int(n_steps)].copy(), P[: int(n_steps)].copy()


def _tri_summary(x: np.ndarray) -> dict:
    a = np.asarray(x, dtype=np.float64).ravel()
    return {
        "min": float(np.min(a)),
        "median": float(np.median(a)),
        "max": float(np.max(a)),
    }


def _task_quadratic_trace(W: np.ndarray, J_inv: np.ndarray) -> float:
    return float(np.trace(W @ J_inv @ W.T))


def compute_invariants(params: dict, ms: np.ndarray, W: np.ndarray) -> dict:
    """Compute frozen invariant endpoints from fit-window filtered states only."""
    A = np.asarray(params["A"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64).ravel()
    ms = np.asarray(ms, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    d = int(A.shape[0])
    T = int(ms.shape[0])
    _require(T == FIT_BINS, f"invariants require exactly {FIT_BINS} fit bins, got {T}")
    _require(A.shape == (d, d) and C.shape[1] == d and b.shape[0] == C.shape[0], "shape mismatch")
    _require(W.shape[1] == d, f"W shape {W.shape} incompatible with d={d}")
    m_probes = int(W.shape[0])
    n_units = int(C.shape[0])

    mu = DT * m6_plds._safe_exp(ms @ C.T + b[None, :])
    mu_bar = mu.mean(axis=0)
    sum_raw = float(mu_bar.sum())
    mu_c = mu - mu_bar[None, :]
    V_rate = (mu_c.T @ mu_c) / float(T)
    tr_V = float(np.trace(V_rate))
    svf = float(tr_V / (tr_V + sum_raw)) if (tr_V + sum_raw) > 0.0 else 0.0

    ms_c = ms - ms.mean(axis=0, keepdims=True)
    Sm = (ms_c.T @ ms_c) / float(T)
    V_log = _sym(C @ Sm @ C.T)
    sqrt_mu = np.sqrt(np.maximum(mu_bar, 0.0))
    F = _sym((sqrt_mu[:, None] * V_log) * sqrt_mu[None, :])
    eigF = np.linalg.eigvalsh(F)
    lam_max = float(eigF[-1]) if eigF.size else 0.0
    cutoff = max(1e-12 * lam_max, 0.0)
    pos = eigF[eigF > cutoff]
    traceF = float(pos.sum()) if pos.size else 0.0
    if traceF > 0.0:
        effF = float(traceF * traceF / float(np.sum(pos * pos)))
        maxfracF = float(pos.max() / traceF)
    else:
        effF = 0.0
        maxfracF = 0.0
    per_unit_F = mu_bar * np.diag(V_log)

    J_t = np.einsum("ti,ij,il->tjl", mu, C, C, optimize=True)
    J_t = 0.5 * (J_t + np.transpose(J_t, (0, 2, 1)))
    Jbar = _sym(J_t.mean(axis=0))
    eigJ_t = np.linalg.eigvalsh(J_t)
    J_t_min_eig = float(np.min(eigJ_t))
    eigJ = np.linalg.eigvalsh(Jbar)
    if eigJ[0] > 0.0:
        Jbar_cond = float(eigJ[-1] / eigJ[0])
        Jinv = np.linalg.inv(Jbar)
        obs_cov = _sym(C @ Jinv @ C.T)
        obs_trace = float(np.trace(obs_cov))
        obs_eig = np.linalg.eigvalsh(obs_cov)
        obs_eff = float(obs_trace * obs_trace / float(np.sum(obs_cov * obs_cov))) if obs_trace > 0.0 else 0.0
        obs_max_frac = float(obs_eig[-1] / obs_trace) if obs_trace > 0.0 else 0.0
        trace_bar = _task_quadratic_trace(W, Jinv)
        task_cov_bar = float(trace_bar / float(m_probes))
        task_fisher_bar = float(float(m_probes) / trace_bar) if trace_bar > 0.0 else float("nan")
    else:
        Jbar_cond = float("nan")
        obs_trace = float("nan")
        obs_eff = float("nan")
        obs_max_frac = float("nan")
        task_cov_bar = float("nan")
        task_fisher_bar = float("nan")
        trace_bar = float("nan")

    # Finite-horizon reachability Gramians from Jbar: G_L = sum_{j=0}^{L-1} (A^j)^T Jbar A^j.
    Apow = np.eye(d)
    G_acc = np.zeros((d, d))
    G_L = {}
    for L in range(1, max(H1S, H2S) + 1):
        G_acc = G_acc + Apow.T @ Jbar @ Apow
        Apow = Apow @ A
        if L in (H1S, H2S):
            G_L[L] = _sym(G_acc)
    task_cov = {}
    task_fisher = {}
    for L in (H1S, H2S):
        GL = G_L[L]
        try:
            Ginv = np.linalg.inv(GL)
            tr_GL = _task_quadratic_trace(W, Ginv)
            task_cov[L] = float(tr_GL / float(m_probes))
            task_fisher[L] = float(float(m_probes) / tr_GL) if tr_GL > 0.0 else float("nan")
        except np.linalg.LinAlgError:
            task_cov[L] = float("nan")
            task_fisher[L] = float("nan")

    # State-dependent local Fisher task projection, only over fit bins.
    tf_t = np.empty(T, dtype=np.float64)
    for t in range(T):
        try:
            sol = np.linalg.solve(J_t[t], W.T)
            tr_t = float(np.trace(W @ sol))
            tf_t[t] = float(float(m_probes) / tr_t) if tr_t > 0.0 else float("nan")
        except np.linalg.LinAlgError:
            tf_t[t] = float("nan")
    tf_mean = float(tf_t.mean())
    tf_std = float(tf_t.std(ddof=0))
    tf_cv = float(tf_std / abs(tf_mean)) if tf_mean != 0.0 else float("nan")

    W_task = _sym((W.T @ W) / float(m_probes))
    legacy_g_4 = float(np.trace(W_task @ G_L[H1S]))
    legacy_g_8 = float(np.trace(W_task @ G_L[H2S]))

    invariants = {
        "tr_V_shared": tr_V,
        "sum_raw": sum_raw,
        "shared_variance_fraction": svf,
        "shared_fisher_trace": traceF,
        "shared_fisher_eff_rank": effF,
        "shared_fisher_max_eig_frac": maxfracF,
        "shared_fisher_eigs": [float(x) for x in pos],
        "shared_fisher_per_unit_min": float(np.min(per_unit_F)),
        "shared_fisher_per_unit_median": float(np.median(per_unit_F)),
        "shared_fisher_per_unit_max": float(np.max(per_unit_F)),
        "obs_cov_trace": obs_trace,
        "obs_cov_eff_rank": obs_eff,
        "obs_cov_max_eig_frac": obs_max_frac,
        "task_cov_bar": task_cov_bar,
        "task_fisher_bar": task_fisher_bar,
        "task_cov_G4": float(task_cov.get(H1S, float("nan"))),
        "task_fisher_G4": float(task_fisher.get(H1S, float("nan"))),
        "task_cov_G8": float(task_cov.get(H2S, float("nan"))),
        "task_fisher_G8": float(task_fisher.get(H2S, float("nan"))),
        "task_fisher_state_mean": tf_mean,
        "task_fisher_state_std": tf_std,
        "task_fisher_state_cv": tf_cv,
        "task_fisher_state_q10": float(np.quantile(tf_t, 0.10)),
        "task_fisher_state_q90": float(np.quantile(tf_t, 0.90)),
        "task_fisher_state_min": float(np.min(tf_t)),
        "task_fisher_state_max": float(np.max(tf_t)),
    }
    latent_diagnostics = {
        "trace_Jbar": float(np.trace(Jbar)),
        "Jbar_eigs": [float(x) for x in eigJ],
        "Jbar_cond": float(Jbar_cond),
        "Jbar_min_eig": float(eigJ[0]),
        "J_t_min_eig": float(J_t_min_eig),
        "mu_bar_min": float(np.min(mu_bar)),
        "mu_bar_max": float(np.max(mu_bar)),
    }
    controls = {
        "trace_Jbar_control": float(np.trace(Jbar)),
        "legacy_g_L4": legacy_g_4,
        "legacy_g_L8": legacy_g_8,
    }
    return {
        "invariants": invariants,
        "latent_diagnostics": latent_diagnostics,
        "noninvariant_controls": controls,
    }


def _gauge_rel_diffs(base_inv: dict, new_inv: dict) -> dict:
    diffs = {}
    for field in GAUGE_FIELDS:
        b = base_inv.get(field)
        x = new_inv.get(field)
        if b is None or x is None:
            diffs[field] = None
            continue
        b = float(b)
        x = float(x)
        if not (math.isfinite(b) and math.isfinite(x)):
            diffs[field] = None
            continue
        diffs[field] = float(abs(x - b) / max(abs(b), 1e-12))
    finite_vals = [(f, v) for f, v in diffs.items() if v is not None]
    finite_all = bool(len(finite_vals) == len(GAUGE_FIELDS))
    if finite_all:
        worst_field, max_rel = max(finite_vals, key=lambda kv: kv[1])
        max_rel = float(max_rel)
    else:
        worst_field = None
        max_rel = None
    return {
        "field_rel_diffs": diffs,
        "finite_all": finite_all,
        "max_rel_diff": max_rel,
        "worst_field": worst_field,
    }


def gauge_check(
    params: dict,
    ms: np.ndarray,
    W: np.ndarray,
    base: dict,
    Ypool: np.ndarray,
    animal: str,
    d: int,
) -> dict:
    seed = int(pf._seed_stream("gauge", animal, int(d)))
    rng = np.random.default_rng(seed)
    d = int(d)
    q1 = _orth(rng, d)
    q2 = _orth(rng, d)
    Tmat = q1 @ np.diag(np.geomspace(0.5, 2.0, d)) @ q2
    Tinv = np.linalg.inv(Tmat)
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    mu0 = np.asarray(params["mu0"], dtype=np.float64).ravel()
    V0 = np.asarray(params["V0"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64).ravel()
    pT = {
        "A": Tmat @ A @ Tinv,
        "Q": _sym(Tmat @ Q @ Tmat.T),
        "mu0": Tmat @ mu0,
        "V0": _sym(Tmat @ V0 @ Tmat.T),
        "C": C @ Tinv,
        "b": b.copy(),
    }
    ms_T = np.asarray(ms, dtype=np.float64) @ Tmat.T
    W_T = np.asarray(W, dtype=np.float64) @ Tinv
    base_T = compute_invariants(pT, ms_T, W_T)
    direct_cmp = _gauge_rel_diffs(base["invariants"], base_T["invariants"])
    direct_pass = bool(
        direct_cmp["finite_all"]
        and direct_cmp["max_rel_diff"] is not None
        and direct_cmp["max_rel_diff"] <= GAUGE_DIRECT_TOL
    )
    direct_cmp["pass"] = direct_pass

    ms_ref, _ = _filter_series(Ypool, pT, FIT_BINS)
    ref_T = compute_invariants(pT, ms_ref, W_T)
    ref_cmp = _gauge_rel_diffs(base["invariants"], ref_T["invariants"])
    refilter_pass = bool(
        ref_cmp["finite_all"]
        and ref_cmp["max_rel_diff"] is not None
        and ref_cmp["max_rel_diff"] <= GAUGE_REFILTER_TOL
    )
    ref_cmp["pass"] = refilter_pass

    control_changes = {}
    for k in ("trace_Jbar_control", "legacy_g_L4", "legacy_g_L8"):
        b0 = float(base["noninvariant_controls"][k])
        x0 = float(base_T["noninvariant_controls"][k])
        if math.isfinite(b0) and math.isfinite(x0):
            control_changes[k] = float(abs(x0 - b0) / max(abs(b0), 1e-12))
        else:
            control_changes[k] = None
    return {
        "seed": seed,
        "cond_T": float(np.linalg.cond(Tmat)),
        "direct": direct_cmp,
        "refilter": ref_cmp,
        "ms_refilter_max_abs_diff": float(np.max(np.abs(ms_ref - ms_T))),
        "noninvariant_rel_change": control_changes,
        "pass": bool(direct_pass and refilter_pass),
    }


def _all_finite(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None:
        return True
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return bool(math.isfinite(float(obj)))
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(x) for x in obj)
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    return True


def _row_finite(inv: dict, diag: dict, controls: dict, rho: float, loglik: Any) -> bool:
    if loglik is None or not math.isfinite(float(loglik)):
        return False
    if not (math.isfinite(float(rho)) and float(rho) <= SPEC_CAP + 1e-9):
        return False
    if not (_all_finite(inv) and _all_finite(diag) and _all_finite(controls)):
        return False
    if not (float(diag["Jbar_min_eig"]) > 0.0 and float(diag["J_t_min_eig"]) > 0.0):
        return False
    if not (float(diag["mu_bar_min"]) > 0.0):
        return False
    for key in ("task_fisher_bar", "task_fisher_G4", "task_fisher_G8", "task_fisher_state_min"):
        v = float(inv[key])
        if not (math.isfinite(v) and v > 0.0):
            return False
    for key in (
        "tr_V_shared",
        "sum_raw",
        "shared_fisher_trace",
        "obs_cov_trace",
        "task_cov_bar",
        "task_cov_G4",
        "task_cov_G8",
    ):
        v = float(inv[key])
        if not (math.isfinite(v) and v > 0.0):
            return False
    svf = float(inv["shared_variance_fraction"])
    if not (math.isfinite(svf) and 0.0 <= svf <= 1.0):
        return False
    return True


def _nlb_check(Yfit: np.ndarray, pool: list[int], probes: list[int], seed: int, fit4) -> dict:
    y_perm = np.asarray(Yfit, dtype=np.float64).copy()
    rng = np.random.default_rng(NLB_SEED)
    for j in probes:
        y_perm[:, int(j)] = rng.permutation(y_perm[:, int(j)])
    fit_perm = _fit_plds(y_perm[:, pool], NLB_D, seed)
    p1 = fit4["params"]
    p2_ = fit_perm["params"]
    per_key = {}
    all_bitwise = True
    max_abs = 0.0
    for k in ("A", "Q", "C", "b", "mu0", "V0"):
        x1 = np.asarray(p1[k], dtype=np.float64)
        x2 = np.asarray(p2_[k], dtype=np.float64)
        same = bool(x1.shape == x2.shape and np.array_equal(x1, x2))
        diff = float(np.max(np.abs(x1 - x2))) if x1.shape == x2.shape else None
        per_key[k] = {"bitwise_equal": same, "max_abs_diff": diff}
        all_bitwise = bool(all_bitwise and same)
        if diff is not None:
            max_abs = max(max_abs, diff)
    return {
        "seed": NLB_SEED,
        "n_permuted_probes": int(len(probes)),
        "refit_seed": int(seed),
        "d": NLB_D,
        "permuted_fit_em_iterations": int(fit_perm.get("em_iterations", -1)),
        "permuted_fit_converged": bool(fit_perm.get("converged", False)),
        "per_key": per_key,
        "all_bitwise_equal": bool(all_bitwise),
        "max_abs_diff": float(max_abs),
        "pass": bool(all_bitwise and max_abs == 0.0),
    }


def run_animal_cell(animal: str) -> dict:
    _require(animal in ANIMALS, f"unknown animal: {animal}")
    t_all = time.time()
    proto, proto_info = load_protocol()
    art = verify_reference_artifacts(proto)
    assets = p2.load_real_assets(animal, "bin250")
    Yfit = np.asarray(assets["fit_counts"], dtype=np.int64)
    Yev = np.asarray(assets["eval_counts"], dtype=np.int64)
    n_units = int(Yfit.shape[1])
    probes = [int(x) for x in p2.heldout_indices(n_units)]
    probe_set = set(probes)
    pool = sorted(u for u in range(n_units) if u not in probe_set)
    pool_size = len(pool)
    geom = assets.get("geom", {})
    prov = assets.get("provenance", {})
    arch_fixed, arch_fixed_sha = _load_archived_cell(animal, proto, "fixed")
    arch_obs, arch_obs_sha = _load_archived_cell(animal, proto, "obs")
    arch_fm = arch_fixed.get("fixed_model", {})
    origins = [int(x) for x in arch_fixed.get("origins_r0_abs", [])]
    data_checks = {
        "animal_ok": bool(assets.get("animal") == animal),
        "resolution_ok": bool(prov.get("resolution") == "bin250" and prov.get("animal") == animal),
        "plds_fit_sha_verified": bool(prov.get("plds_fit_sha_verified") is True),
        "geom_ok": bool(
            int(geom.get("bin_ms", -1)) == BIN_MS
            and float(geom.get("dt", -1)) == DT
            and int(geom.get("fit_bins", -1)) == FIT_BINS
            and int(geom.get("eval_bins", -1)) == EVAL_BINS
            and int(geom.get("horizon_bins", -1)) == HORIZON
            and int(geom.get("n_origins", -1)) == N_ORIGINS
        ),
        "fit_shape_ok": bool(tuple(Yfit.shape) == (FIT_BINS, n_units)),
        "eval_shape_ok": bool(tuple(Yev.shape) == (EVAL_BINS, n_units)),
        "counts_integer_ok": bool(np.issubdtype(Yfit.dtype, np.integer) and np.issubdtype(Yev.dtype, np.integer)),
        "counts_nonnegative_ok": bool(int(Yfit.min()) >= 0 and int(Yev.min()) >= 0),
        "probes_ok": bool(probes == [int(x) for x in p2.heldout_indices(n_units)]),
        "probes_disjoint_pool_ok": bool(len(set(probes) & set(pool)) == 0 and len(pool) + len(probes) == n_units),
        "pool_ok": bool(pool == sorted(u for u in range(n_units) if u not in probe_set)),
        "pool_size_ok": bool(pool_size == POOL_SIZES[animal]),
        "archived_fixed_probes_pool_ok": bool(
            arch_fixed.get("n_units") == n_units
            and arch_fixed.get("pool_size") == pool_size
            and [int(x) for x in arch_fixed.get("probes", [])] == probes
            and [int(x) for x in arch_fixed.get("pool", [])] == pool
        ),
        "archived_obs_probes_pool_ok": bool(
            arch_obs.get("n_units") == n_units
            and arch_obs.get("pool_size") == pool_size
            and [int(x) for x in arch_obs.get("probes", [])] == probes
            and [int(x) for x in arch_obs.get("pool", [])] == pool
        ),
        "origins_ok": bool(origins == _expected_origins()),
        "archived_obs_origins_ok": bool(
            [int(x) for x in arch_obs.get("origins_r0_abs", [])] == _expected_origins()
        ),
        "reference_artifacts_ok": bool(art["pass"] and art["n_checked"] == N_REFS),
    }
    g_data = {
        "pass": bool(all(data_checks.values())),
        "checks": data_checks,
        "n_units": n_units,
        "pool_size": pool_size,
        "n_probes": len(probes),
        "archived_fixed_cell_sha256": arch_fixed_sha,
        "archived_obs_cell_sha256": arch_obs_sha,
        "plds_fit_sha_verified": bool(prov.get("plds_fit_sha_verified") is True),
        "reference_artifacts_checked": int(art["n_checked"]),
    }
    _require(g_data["pass"], f"G-DATA failed for {animal}: {data_checks}")

    fit_seed = int(pf._seed_stream("p2fix", "pool", animal))
    hist_full = np.vstack([Yfit, Yev]).astype(np.int64)
    rows = []
    fits = {}

    for d in D_GRID:
        t_d = time.time()
        fit = _fit_plds(Yfit[:, pool], d, fit_seed)
        params = fit["params"]
        fits[int(d)] = fit
        em_iterations = int(fit.get("em_iterations", -1))
        em_converged = bool(fit.get("converged", False))
        loglik = getattr(fit, "fit_loglik_laplace", None)
        loglik = None if loglik is None else float(loglik)
        A = np.asarray(params["A"], dtype=np.float64)
        rho = float(np.max(np.abs(np.linalg.eigvals(A))))
        model_sha = pf._hash_arrays(
            "model",
            {k: np.asarray(params[k], dtype=np.float64) for k in ("A", "Q", "mu0", "V0", "C", "b")},
        )
        ms, Pfit = _filter_series(Yfit[:, pool], params, FIT_BINS)
        dec = pf.fit_fixed_probe_decoders(ms, Yfit, probes, DT)
        W = np.asarray(dec["W"], dtype=np.float64)
        decoder_sha = pf._hash_arrays(
            "decoder", {"a": np.asarray(dec["a"], dtype=np.float64), "W": W}
        )
        base = compute_invariants(params, ms, W)
        gauge = gauge_check(params, ms, W, base, Yfit[:, pool], animal, d)
        controls = dict(base["noninvariant_controls"])
        for k in ("trace_Jbar_control", "legacy_g_L4", "legacy_g_L8"):
            controls[f"gauge_rel_change_{k}"] = gauge["noninvariant_rel_change"].get(k)

        ms_full, Pfull = _filter_series(hist_full[:, pool], params, TOTAL_BINS)
        ms_window = ms_full[:FIT_BINS]
        P_window = Pfull[:FIT_BINS]
        max_ms_diff = float(np.max(np.abs(ms_window - ms)))
        ms_bitwise = bool(np.array_equal(ms_window, ms))
        max_P_diff = float(np.max(np.abs(P_window - Pfit)))
        P_bitwise = bool(np.array_equal(P_window, Pfit))
        causal = {
            "pass": bool(ms_bitwise and max_ms_diff == 0.0),
            "frozen_prefix_bins": FIT_BINS,
            "total_bins": TOTAL_BINS,
            "ms_bitwise_equal": ms_bitwise,
            "max_abs_diff_ms": max_ms_diff,
            "P_bitwise_equal": P_bitwise,
            "max_abs_diff_P": max_P_diff,
        }
        finite = _row_finite(base["invariants"], base["latent_diagnostics"], controls, rho, loglik)
        row = {
            "d": int(d),
            "fit_seed": fit_seed,
            "em_iterations": em_iterations,
            "em_converged": em_converged,
            "fit_loglik_laplace": loglik,
            "spectral_radius_A": rho,
            "model_params_sha256": model_sha,
            "decoder_sha256": decoder_sha,
            "decoder_all_converged": bool(np.all(dec["converged"])),
            "finite": bool(finite),
            "invariants": base["invariants"],
            "latent_diagnostics": base["latent_diagnostics"],
            "noninvariant_controls": controls,
            "gauge": gauge,
            "causal": causal,
            "seconds": float(time.time() - t_d),
        }
        rows.append(row)

    row4 = next(r for r in rows if int(r["d"]) == 4)
    repro_checks = {
        "fit_seed_match": bool(int(fit_seed) == int(arch_fm.get("fit_seed", -1))),
        "model_params_sha256_match": bool(
            row4["model_params_sha256"] == arch_fm.get("model_params_sha256")
        ),
        "decoder_sha256_match": bool(row4["decoder_sha256"] == arch_fm.get("decoder_sha256")),
        "em_iterations_match": bool(int(row4["em_iterations"]) == int(arch_fm.get("em_iterations", -1))),
        "loglik_abs_diff": float(abs(float(row4["fit_loglik_laplace"]) - float(arch_fm.get("fit_loglik_laplace")))),
        "spectral_radius_abs_diff": float(
            abs(float(row4["spectral_radius_A"]) - float(arch_fm.get("spectral_radius_A")))
        ),
    }
    repro_checks["loglik_ok"] = bool(repro_checks["loglik_abs_diff"] <= REPRO_TOL)
    repro_checks["spectral_radius_ok"] = bool(repro_checks["spectral_radius_abs_diff"] <= REPRO_TOL)
    g_repro = {
        "pass": bool(
            all(
                repro_checks[k]
                for k in (
                    "fit_seed_match",
                    "model_params_sha256_match",
                    "decoder_sha256_match",
                    "em_iterations_match",
                    "loglik_ok",
                    "spectral_radius_ok",
                )
            )
        ),
        "checks": repro_checks,
        "archived_fixed_cell_sha256": arch_fixed_sha,
        "tolerance": REPRO_TOL,
    }

    g_fin = {
        "pass": bool(all(r["finite"] for r in rows)),
        "rows_finite": {str(r["d"]): bool(r["finite"]) for r in rows},
        "converged_false_count": int(sum(1 for r in rows if not r["em_converged"])),
        "spectral_radius_max": float(max(float(r["spectral_radius_A"]) for r in rows)),
        "Jbar_cond_max": float(max(float(r["latent_diagnostics"]["Jbar_cond"]) for r in rows)),
        "J_t_min_eig_min": float(min(float(r["latent_diagnostics"]["J_t_min_eig"]) for r in rows)),
    }

    g_gauge = {
        "pass": bool(all(r["gauge"]["pass"] for r in rows)),
        "direct_max_rel_diff": float(max(float(r["gauge"]["direct"]["max_rel_diff"]) for r in rows)),
        "refilter_max_rel_diff": float(max(float(r["gauge"]["refilter"]["max_rel_diff"]) for r in rows)),
        "direct_tol_rel": GAUGE_DIRECT_TOL,
        "refilter_tol_rel": GAUGE_REFILTER_TOL,
        "per_d": {
            str(r["d"]): {
                "pass": bool(r["gauge"]["pass"]),
                "direct_max_rel_diff": float(r["gauge"]["direct"]["max_rel_diff"]),
                "direct_worst_field": r["gauge"]["direct"]["worst_field"],
                "refilter_max_rel_diff": float(r["gauge"]["refilter"]["max_rel_diff"]),
                "refilter_worst_field": r["gauge"]["refilter"]["worst_field"],
                "cond_T": float(r["gauge"]["cond_T"]),
            }
            for r in rows
        },
    }
    g_causal = {
        "pass": bool(all(r["causal"]["pass"] for r in rows)),
        "per_d": {
            str(r["d"]): {
                "pass": bool(r["causal"]["pass"]),
                "ms_bitwise_equal": bool(r["causal"]["ms_bitwise_equal"]),
                "max_abs_diff_ms": float(r["causal"]["max_abs_diff_ms"]),
                "P_bitwise_equal": bool(r["causal"]["P_bitwise_equal"]),
                "max_abs_diff_P": float(r["causal"]["max_abs_diff_P"]),
            }
            for r in rows
        },
    }
    g_nlb = _nlb_check(Yfit, pool, probes, fit_seed, fits[NLB_D])
    g_proto = {
        "pass": bool(proto_info["pass"]),
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256_constant": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "design_doc_sha256": proto_info["design_doc_sha256"],
        "checks": proto_info["checks"],
    }
    gates = {
        "G-PROTO": g_proto,
        "G-DATA": g_data,
        "G-REPRO": g_repro,
        "G-FIN": g_fin,
        "G-GAUGE": g_gauge,
        "G-CAUSAL": g_causal,
        "G-NLB": g_nlb,
    }
    out = {
        "schema": CELL_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "animal": animal,
        "disclosures": proto.get("disclosures", []),
        "non_goals": proto.get("non_goals", []),
        "n_units": n_units,
        "pool_size": pool_size,
        "probes": probes,
        "pool": pool,
        "origins_r0_abs": origins,
        "fit_seed": fit_seed,
        "rows": rows,
        "converged_false_count": int(sum(1 for r in rows if not r["em_converged"])),
        "em_iterations_min": int(min(int(r["em_iterations"]) for r in rows)),
        "em_iterations_max": int(max(int(r["em_iterations"]) for r in rows)),
        "gates": gates,
        "all_gates_pass": bool(all(bool(g["pass"]) for g in gates.values())),
        "seconds": float(time.time() - t_all),
    }
    path = contract.ROOT / CELL_DIR / f"{animal}_coupling_cell.json"
    _write_json(path, out)
    print(
        json.dumps(
            {
                "animal": animal,
                "rows": [
                    {
                        "d": r["d"],
                        "em_iterations": r["em_iterations"],
                        "em_converged": r["em_converged"],
                        "loglik": r["fit_loglik_laplace"],
                        "svf": r["invariants"]["shared_variance_fraction"],
                        "gauge_pass": r["gauge"]["pass"],
                        "causal_pass": r["causal"]["pass"],
                    }
                    for r in rows
                ],
                "gates": {k: bool(v["pass"]) for k, v in gates.items()},
                "all_gates_pass": out["all_gates_pass"],
                "seconds": out["seconds"],
            },
            indent=1,
            sort_keys=True,
        )
    )
    _require(out["all_gates_pass"], f"some gates failed for {animal}")
    return out


def _load_cells(proto: dict) -> dict[str, dict]:
    cells = {}
    for animal in ANIMALS:
        path = contract.ROOT / CELL_DIR / f"{animal}_coupling_cell.json"
        _require(path.exists(), f"missing cell: {path}")
        cell = json.loads(path.read_text())
        _require(cell.get("schema") == CELL_SCHEMA, f"bad cell schema: {path}")
        _require(cell.get("protocol_sha256") == PROTOCOL_SHA256, f"bad cell protocol sha: {path}")
        _require(cell.get("animal") == animal, f"bad cell animal: {path}")
        _require(cell.get("scored") is False and cell.get("promotion") == "none", f"bad cell flags: {path}")
        _require(tuple(sorted(int(r["d"]) for r in cell.get("rows", []))) == D_GRID, f"bad cell d rows: {path}")
        for g in GATE_NAMES:
            _require(g in cell.get("gates", {}), f"missing gate {g} in {path}")
            _require(bool(cell["gates"][g].get("pass")), f"cell gate {g} failed in {path}")
        cells[animal] = cell
    return cells


def _stat_summary(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    out = {
        "n": int(a.size),
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "q25": float(np.quantile(a, 0.25)),
        "q75": float(np.quantile(a, 0.75)),
        "n_positive": int(np.sum(a > 0.0)),
        "n_negative": int(np.sum(a < 0.0)),
        "n_zero": int(np.sum(a == 0.0)),
    }
    try:
        out["wilcoxon_one_sided_greater_p"] = float(p2._wilcoxon_one_sided_greater(a.tolist()))
    except Exception:
        out["wilcoxon_one_sided_greater_p"] = None
    return out


def _direction_info(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    med = float(np.median(a))
    pos = int(np.sum(a > 0.0))
    neg = int(np.sum(a < 0.0))
    if pos >= 5 and med > 0.0:
        direction = "increases_with_d"
    elif neg >= 5 and med < 0.0:
        direction = "decreases_with_d"
    else:
        direction = "mixed_or_flat"
    return {
        "direction": direction,
        "n": int(a.size),
        "median": med,
        "mean": float(np.mean(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "n_positive": pos,
        "n_negative": neg,
        "n_zero": int(np.sum(a == 0.0)),
    }


def _row_summary(row: dict) -> dict:
    return {
        "d": int(row["d"]),
        "fit_seed": int(row["fit_seed"]),
        "em_iterations": int(row["em_iterations"]),
        "em_converged": bool(row["em_converged"]),
        "fit_loglik_laplace": None if row["fit_loglik_laplace"] is None else float(row["fit_loglik_laplace"]),
        "spectral_radius_A": float(row["spectral_radius_A"]),
        "model_params_sha256": str(row["model_params_sha256"]),
        "decoder_sha256": str(row["decoder_sha256"]),
        "decoder_all_converged": bool(row["decoder_all_converged"]),
        "finite": bool(row["finite"]),
        "invariants": row["invariants"],
        "latent_diagnostics": row["latent_diagnostics"],
        "noninvariant_controls": row["noninvariant_controls"],
        "gauge_summary": {
            "seed": int(row["gauge"]["seed"]),
            "cond_T": float(row["gauge"]["cond_T"]),
            "direct_max_rel_diff": row["gauge"]["direct"]["max_rel_diff"],
            "direct_worst_field": row["gauge"]["direct"]["worst_field"],
            "direct_pass": bool(row["gauge"]["direct"]["pass"]),
            "refilter_max_rel_diff": row["gauge"]["refilter"]["max_rel_diff"],
            "refilter_worst_field": row["gauge"]["refilter"]["worst_field"],
            "refilter_pass": bool(row["gauge"]["refilter"]["pass"]),
            "ms_refilter_max_abs_diff": float(row["gauge"]["ms_refilter_max_abs_diff"]),
            "noninvariant_rel_change": row["gauge"]["noninvariant_rel_change"],
            "pass": bool(row["gauge"]["pass"]),
        },
        "causal": row["causal"],
    }


def _animal_analysis(cell: dict) -> dict:
    rows = {int(r["d"]): _row_summary(r) for r in cell["rows"]}
    deltas = {}
    for metric in METRIC_FIELDS:
        v2 = float(rows[2]["invariants"][metric])
        v4 = float(rows[4]["invariants"][metric])
        v8 = float(rows[8]["invariants"][metric])
        deltas[metric] = {
            "d4_minus_d2": float(v4 - v2),
            "d8_minus_d2": float(v8 - v2),
            "d8_minus_d4": float(v8 - v4),
        }
    gates = {g: bool(cell["gates"][g]["pass"]) for g in GATE_NAMES}
    return {
        "animal": str(cell["animal"]),
        "n_units": int(cell["n_units"]),
        "pool_size": int(cell["pool_size"]),
        "probes": [int(x) for x in cell["probes"]],
        "pool": [int(x) for x in cell["pool"]],
        "origins_r0_abs": [int(x) for x in cell["origins_r0_abs"]],
        "fit_seed": int(cell["fit_seed"]),
        "converged_false_count": int(cell["converged_false_count"]),
        "em_iterations_min": int(cell["em_iterations_min"]),
        "em_iterations_max": int(cell["em_iterations_max"]),
        "rows": {str(d): rows[d] for d in D_GRID},
        "deltas": deltas,
        "gates": gates,
        "all_gates_pass": bool(all(gates.values())),
    }


def _spearman(x: list[float], y: list[float]) -> dict:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.size != b.size or a.size < 3:
        return {"n": int(a.size), "defined": False, "rho": None, "p": None}
    if np.all(a == a[0]) or np.all(b == b[0]):
        return {"n": int(a.size), "defined": False, "rho": None, "p": None}
    res = spearmanr(a, b)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    if not (math.isfinite(rho) and math.isfinite(pval)):
        return {"n": int(a.size), "defined": False, "rho": None, "p": None}
    return {"n": int(a.size), "defined": True, "rho": rho, "p": pval}


def _extract_archived_p1(proto: dict, per_animal: dict) -> dict:
    rel = "results/magi_hg/p1_latent_dim_obs_scaling_score.json"
    refs = proto["reference_artifacts"]
    _require(rel in refs, "archived P1 score missing from references")
    path = contract.ROOT / rel
    _require(path.exists(), f"archived P1 score missing: {rel}")
    raw = path.read_bytes()
    sha = _sha_bytes(raw)
    _require(sha == refs[rel], "archived P1 score SHA mismatch")
    archived = json.loads(raw.decode())
    pa = archived.get("per_animal", {})
    points = []
    for animal in ANIMALS:
        _require(animal in pa, f"archived P1 missing animal {animal}")
        entry = pa[animal]
        full_k = int(entry["shifts"]["task_riccati_probe"]["full_k"])
        for d in D_GRID:
            curves = entry["curves"]["task_riccati_probe"][str(d)]
            key = str(full_k) if str(full_k) in curves else str(int(entry["pool_size"]))
            _require(key in curves, f"archived P1 curve missing d={d} full_k={full_k} for {animal}")
            e_real = float(curves[key]["E_REAL"])
            sat = entry["saturation"]["task_riccati_probe"][str(d)]["saturation_rank"]
            inv = per_animal[animal]["rows"][str(d)]["invariants"]
            points.append(
                {
                    "animal": animal,
                    "d": int(d),
                    "full_k": int(full_k),
                    "E_REAL": e_real,
                    "saturation_rank": int(sat),
                    "invariants": {m: float(inv[m]) for m in RELATION_METRICS},
                }
            )
    # 21-point descriptive Spearman correlations.
    e_real_all = [float(p["E_REAL"]) for p in points]
    sat_all = [float(p["saturation_rank"]) for p in points]
    spearman_21 = {}
    spearman_21_sat = {}
    for m in RELATION_METRICS:
        vals = [float(p["invariants"][m]) for p in points]
        spearman_21[m] = _spearman(vals, e_real_all)
        spearman_21_sat[m] = _spearman(vals, sat_all)

    # Within-animal d8-d4 contrasts (7 values), paired by animal.
    delta_e = []
    delta_sat = []
    delta_inv = {m: [] for m in RELATION_METRICS}
    for animal in ANIMALS:
        by_d = {int(p["d"]): p for p in points if p["animal"] == animal}
        delta_e.append(float(by_d[8]["E_REAL"] - by_d[4]["E_REAL"]))
        delta_sat.append(float(by_d[8]["saturation_rank"] - by_d[4]["saturation_rank"]))
        for m in RELATION_METRICS:
            delta_inv[m].append(
                float(by_d[8]["invariants"][m] - by_d[4]["invariants"][m])
            )
    spearman_delta_e = {}
    spearman_delta_sat = {}
    for m in RELATION_METRICS:
        spearman_delta_e[m] = _spearman(delta_inv[m], delta_e)
        spearman_delta_sat[m] = _spearman(delta_inv[m], delta_sat)
    return {
        "archived_score_path": rel,
        "archived_score_sha256": sha,
        "full_k_rule": "per_animal.shifts.task_riccati_probe.full_k",
        "n_points": int(len(points)),
        "points": points,
        "delta_E_REAL_d8_minus_d4": delta_e,
        "delta_saturation_rank_d8_minus_d4": delta_sat,
        "delta_invariants_d8_minus_d4": delta_inv,
        "spearman_21_E_REAL": spearman_21,
        "spearman_21_saturation_rank": spearman_21_sat,
        "spearman_delta_7_E_REAL": spearman_delta_e,
        "spearman_delta_7_saturation_rank": spearman_delta_sat,
        "disclosure": (
            "Descriptive only; 21 points are 7 animals x 3 paired d fits on the same panel, "
            "and 7-point deltas are within-animal repeated readings, not independent replication."
        ),
    }


def build_score(
    cells: dict[str, dict],
    proto: dict,
    proto_info: dict,
    art: dict,
    *,
    include_timing: bool,
) -> dict:
    _require(tuple(ANIMALS) == tuple(proto.get("animals", [])), "protocol animals mismatch")
    per_animal = {a: _animal_analysis(cells[a]) for a in ANIMALS}
    # Cohort summaries at each d and paired within-animal deltas.
    d_values = {}
    for d in D_GRID:
        d_values[str(d)] = {
            "n_animals": int(len(ANIMALS)),
            "metrics": {
                m: _stat_summary(
                    [float(per_animal[a]["rows"][str(d)]["invariants"][m]) for a in ANIMALS]
                )
                for m in METRIC_FIELDS
            },
        }
    deltas = {}
    for m in METRIC_FIELDS:
        for pair in ("d4_minus_d2", "d8_minus_d2", "d8_minus_d4"):
            deltas.setdefault(m, {})[pair] = _stat_summary(
                [float(per_animal[a]["deltas"][m][pair]) for a in ANIMALS]
            )
    primary_delta_vals = [float(per_animal[a]["deltas"][PRIMARY_METRIC]["d8_minus_d4"]) for a in ANIMALS]
    primary_info = _direction_info(primary_delta_vals)
    primary_branch = f"shared_variance_{primary_info['direction']}"
    secondary = {}
    for m in SECONDARY_METRICS:
        vals = [float(per_animal[a]["deltas"][m]["d8_minus_d4"]) for a in ANIMALS]
        secondary[m] = _direction_info(vals)
    cohort = {
        "d_values": d_values,
        "deltas": deltas,
        "direction_labels": {
            m: _direction_info(
                [float(per_animal[a]["deltas"][m]["d8_minus_d4"]) for a in ANIMALS]
            )
            for m in METRIC_FIELDS
        },
        "converged_false_counts": {
            a: int(per_animal[a]["converged_false_count"]) for a in ANIMALS
        },
        "em_iterations_min": int(min(per_animal[a]["em_iterations_min"] for a in ANIMALS)),
        "em_iterations_max": int(max(per_animal[a]["em_iterations_max"] for a in ANIMALS)),
    }
    branch_readout = {
        "primary_metric": PRIMARY_METRIC,
        "branch_label": primary_branch,
        "rule": "sign of d8-d4 paired within-animal contrast; >=5/7 same sign and median same sign",
        "d8_minus_d4": _stat_summary(primary_delta_vals),
        "direction_info": primary_info,
        "secondary": secondary,
    }
    relation = _extract_archived_p1(proto, per_animal)
    gates = {
        "G-PROTO": bool(proto_info["pass"] and proto_info["protocol_recalculated_sha256"] == PROTOCOL_SHA256),
        "G-DATA": bool(all(bool(cells[a]["gates"]["G-DATA"]["pass"]) for a in ANIMALS)),
        "G-REPRO": bool(all(bool(cells[a]["gates"]["G-REPRO"]["pass"]) for a in ANIMALS)),
        "G-FIN": bool(all(bool(cells[a]["gates"]["G-FIN"]["pass"]) for a in ANIMALS)),
        "G-GAUGE": bool(all(bool(cells[a]["gates"]["G-GAUGE"]["pass"]) for a in ANIMALS)),
        "G-CAUSAL": bool(all(bool(cells[a]["gates"]["G-CAUSAL"]["pass"]) for a in ANIMALS)),
        "G-NLB": bool(all(bool(cells[a]["gates"]["G-NLB"]["pass"]) for a in ANIMALS)),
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
        "primary_branch": primary_branch,
        "branch_readout": branch_readout,
        "relation_to_archived_p1": relation,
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
                "primary_branch": score["primary_branch"],
                "d8_minus_d4": score["branch_readout"]["d8_minus_d4"],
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

    # Per-animal recomputation from cells.
    agg_max_diff = 0.0
    agg_diffs: list = []
    for a in ANIMALS:
        fresh = _animal_analysis(cells[a])
        d, ds = _numeric_diff(fresh, stored["per_animal"][a], f"per_animal.{a}")
        agg_max_diff = max(agg_max_diff, float(d))
        agg_diffs.extend(ds)

    # Full score recomputation, excluding timestamps.
    stored_cmp = dict(stored)
    stored_cmp.pop("created_utc", None)
    stored_cmp.pop("aggregate_seconds", None)
    rec_cmp = dict(recomputed)
    rec_cmp.pop("created_utc", None)
    rec_cmp.pop("aggregate_seconds", None)
    delta_max_diff, delta_diffs = _numeric_diff(rec_cmp, stored_cmp, "score")

    # Explicit gate checks from cells and score.
    cell_gates = {
        g: bool(all(bool(cells[a]["gates"][g]["pass"]) for a in ANIMALS)) for g in GATE_NAMES
    }
    score_gates = {g: bool(stored.get("gates", {}).get(g, False)) for g in GATE_NAMES}
    gates_match = bool(cell_gates == score_gates)
    branch_ok = bool(
        stored.get("primary_branch") == recomputed.get("primary_branch")
        and stored.get("branch_readout", {}).get("branch_label") == recomputed.get("branch_readout", {}).get("branch_label")
        and bool(stored.get("branch_readout", {}).get("d8_minus_d4", {}).get("n_positive", -1) == recomputed.get("branch_readout", {}).get("d8_minus_d4", {}).get("n_positive", -2))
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
