"""MAGI-HG P1-Latent-Dim x Observation-Scaling runner (frozen protocol).

CLI:
  python -m experiments.magi_hg_round.p1_latent_dim_obs_scaling check
  python -m experiments.magi_hg_round.p1_latent_dim_obs_scaling animal-cell <animal>
  python -m experiments.magi_hg_round.p1_latent_dim_obs_scaling aggregate
  python -m experiments.magi_hg_round.p1_latent_dim_obs_scaling validate

Read-only imports of frozen machinery.  New fits are paired by archived
P2-Observation-Scaling subset/fit_seed across d in {2,4,8}.  No .npz files
are written; no frozen files are modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_plds
from experiments.magi_hg_round import p2_cosmoothing as p2
from experiments.magi_hg_round import p2_obs_scaling as po

PROTOCOL_PATH = "results/magi_hg/p1_latent_dim_obs_scaling_protocol.json"
PROTOCOL_SHA256 = "0be64e10b47b9ef5609ea1c43b88ec5fe68fcdce6c0bdb381931ac4a8af07f8c"
CELL_DIR = "results/magi_hg/p1_latent_dim_obs_scaling_cells"
SCORE_PATH = "results/magi_hg/p1_latent_dim_obs_scaling_score.json"
VALIDATION_PATH = "results/magi_hg/p1_latent_dim_obs_scaling_validation.json"
SCHEMA = "magi_hg.p1_latent_dim_obs_scaling.protocol.v1"
CELL_SCHEMA = "magi_hg.p1_latent_dim_obs_scaling.cell.v1"
SCORE_SCHEMA = "magi_hg.p1_latent_dim_obs_scaling.score.v1"
VALIDATION_SCHEMA = "magi_hg.p1_latent_dim_obs_scaling.validation.v1"

ANIMALS = ("CSH_ZAD_025", "DY_009", "DY_016", "KS043", "PL033", "PL050", "UCLA048")
D_GRID = (2, 4, 8)
K_BASE = (8, 16)
STRATEGIES = ("random_nested", "task_riccati_probe", "loading_norm_desc")
REPS = {"random_nested": (0, 1, 2, 3, 4), "task_riccati_probe": (0,), "loading_norm_desc": (0,)}
DT = 0.25
FIT_BINS = 440
EVAL_BINS = 280
TOTAL_BINS = 720
HORIZON = 8
H1S = 4
H2S = 8
N_GRID = 200
N_ORIGINS = 48
HELDOUT_N = 12
HELDOUT_SEED = 4242
MC_DRAWS = 256
MC_SEED_BASE = 90601
MC_SEED_STRIDE = 7919
DECODER_RIDGE = 1e-6
EMCFG = {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995}
EMCFG_ARCHIVE = {"max_iterations": 50, "rel_tol": 1e-5, "spectral_cap": 0.995}
N_BOOT = 2000
SPEC_CAP = 0.995
CAL_ROWS = (
    ("task_riccati_probe", 0, 16, 4),
    ("random_nested", 0, 16, 4),
)
CAUSAL_ORIGIN_IDX = (0, 24, 47)
GRAM_TOL_REL = 1e-8
GRAM_TRACE_TOL = 1e-9
REPRO_TOL = 1e-12
CAUSAL_ORIGIN_DESC = "task d in {2,4,8} k=16; random rep0 d=4 k=16; loading d=4 k=16"


def _require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def _utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def _cell_path(animal: str) -> Path:
    return contract.ROOT / CELL_DIR / f"{animal}_latent_dim_cell.json"


def _seed_stream(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16) % (2 ** 31)


def _expected_k_grid(pool_size: int) -> list[int]:
    ks = set(K_BASE)
    if pool_size >= 32:
        ks.add(32)
    ks.add(int(pool_size))
    return sorted(int(k) for k in ks)


def _expected_origins() -> list[int]:
    return list(range(480, 480 + 4 * N_ORIGINS, 4))


# ---------------------------------------------------------------------------
# protocol / artifact validation
# ---------------------------------------------------------------------------

def load_protocol() -> tuple[dict, dict]:
    path = contract.ROOT / PROTOCOL_PATH
    _require(path.exists(), f"protocol missing: {PROTOCOL_PATH}")
    raw = path.read_bytes()
    recalc = _sha_bytes(raw)
    proto = json.loads(raw.decode())
    geom = proto.get("geometry", {})
    dm = proto.get("dimension_grid", {})
    kg = proto.get("k_grid", {})
    model = proto.get("model", {})
    checks = {
        "sha_matches_constant": bool(recalc == PROTOCOL_SHA256),
        "schema_ok": bool(proto.get("schema") == SCHEMA),
        "animals_ok": bool(tuple(proto.get("animals", [])) == ANIMALS),
        "dims_ok": bool(tuple(dm.get("latent_dims", [])) == D_GRID),
        "kgrid_rule_ok": bool(
            tuple(kg.get("base", [])) == K_BASE
            and int(kg.get("extra_32_min_pool", -1)) == 32
            and bool(kg.get("include_full_pool", False))
            and tuple(kg.get("excluded_k", [])) == (4,)
        ),
        "geometry_ok": bool(
            float(geom.get("dt", -1)) == DT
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
            int(model.get("em_config", {}).get("max_iterations", -1)) == 150
            and float(model.get("em_config", {}).get("rel_tol", -1)) == 1e-5
            and float(model.get("em_config", {}).get("spectral_cap", -1)) == 0.995
            and int(model.get("calibration_replay", {}).get("em_config", {}).get("max_iterations", -1)) == 50
        ),
        "strategies_ok": bool(
            tuple(proto.get("subsets_and_strategies", {}).get("strategies", [])) == STRATEGIES
            and int(proto.get("subsets_and_strategies", {}).get("random_reps", -1)) == 5
        ),
        "refs_nonempty": bool(len(proto.get("reference_artifacts", {})) == 20),
        "scored_false": bool(proto.get("scored") is False),
        "promotion_none": bool(proto.get("promotion") == "none"),
        "execution_revisions_empty": bool(proto.get("execution_revisions") == []),
    }
    info = {
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256_constant": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": recalc,
        "checks": checks,
        "pass": bool(all(checks.values())),
    }
    _require(info["pass"], f"G-PROTO failed: {checks}")
    return proto, info


def verify_reference_artifacts(proto: dict) -> dict:
    refs = proto.get("reference_artifacts", {})
    mismatches = []
    checked = {}
    for rel, expected in sorted(refs.items()):
        path = contract.ROOT / rel
        if not path.exists():
            mismatches.append({"path": rel, "error": "missing"})
            continue
        actual = _sha_file(path)
        checked[rel] = actual
        if actual != expected:
            mismatches.append({"path": rel, "expected": expected, "actual": actual})
    return {"n_checked": len(checked), "mismatches": mismatches,
            "checked_sha256": checked, "pass": len(mismatches) == 0}


def _load_archived_p2(animal: str, proto: dict) -> tuple[dict, str]:
    rel = f"results/magi_hg/p2_obs_scaling_cells/{animal}_obs_scaling_cell.json"
    refs = proto["reference_artifacts"]
    _require(rel in refs, f"archive ref missing in protocol: {rel}")
    path = contract.ROOT / rel
    _require(path.exists(), f"missing archived P2 cell {rel}")
    sha = _sha_file(path)
    _require(sha == refs[rel], f"archived P2 cell SHA mismatch {animal}")
    cell = json.loads(path.read_text())
    p2_proto_sha = refs["results/magi_hg/p2_obs_scaling_protocol.json"]
    _require(cell.get("protocol_sha256") == p2_proto_sha,
             f"archived P2 embedded protocol SHA mismatch {animal}")
    _require(cell.get("animal") == animal, f"archived P2 animal mismatch {animal}")
    return cell, sha


# ---------------------------------------------------------------------------
# fitting / scoring / Gramian
# ---------------------------------------------------------------------------

def fit_subset_config(Yfit: np.ndarray, subset: list[int], d: int, seed: int,
                      cfg: dict) -> object:
    Ysub = Yfit[:, subset].astype(np.float64)
    return m6_plds.fit_plds(Ysub, int(d), DT, "poisson", dict(cfg),
                            np.random.default_rng(int(seed)))


def fit_subset(Yfit: np.ndarray, subset: list[int], d: int, seed: int):
    return fit_subset_config(Yfit, subset, d, seed, EMCFG)


def _spectral_radius(A) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, dtype=np.float64)))))


def _sym(M):
    M = np.asarray(M, dtype=np.float64)
    return 0.5 * (M + M.T)


def _psd_ok(M, rel_tol=GRAM_TOL_REL) -> tuple[bool, float]:
    Ms = _sym(M)
    ev = np.linalg.eigvalsh(Ms)
    scale = max(1.0, float(np.max(np.abs(ev))))
    return bool(float(ev.min()) >= -rel_tol * scale), float(ev.min())


def _effective_rank(M) -> float:
    M = np.asarray(M, dtype=np.float64)
    tr = float(np.trace(M))
    tr2 = float(np.trace(M @ M))
    if tr2 <= 1e-300 or tr <= 0.0:
        return 0.0
    return float((tr * tr) / tr2)


def _gram_terms(A, J, L):
    Ap = np.eye(A.shape[0])
    G = np.zeros_like(J)
    for _ in range(int(L)):
        G = G + Ap.T @ J @ Ap
        Ap = Ap @ A
    return _sym(G)


def gramian_diagnostics(params: dict, ms_fit: np.ndarray, W_probe: np.ndarray,
                        subset: list[int], Yfit: np.ndarray, dt: float) -> dict:
    A = np.asarray(params["A"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    ms_fit = np.asarray(ms_fit, dtype=np.float64)
    W_probe = np.asarray(W_probe, dtype=np.float64)
    m = W_probe.shape[0]
    W_task = _sym((W_probe.T @ W_probe) / float(m))

    mu = dt * m6_plds._safe_exp(ms_fit @ C.T + b[None, :])
    J_t = np.einsum("ti,ij,il->tjl", mu, C, C, optimize=True)
    J_t = 0.5 * (J_t + np.transpose(J_t, (0, 2, 1)))
    J_avg = _sym(J_t.mean(axis=0))

    ybar = np.asarray(Yfit[:, subset], dtype=np.float64).mean(axis=0)
    J_gauss = _sym(C.T @ (np.maximum(ybar, 1e-6)[:, None] * C))

    j_t = np.einsum("tij,ij->t", J_t, W_task)
    lf_mean = float(j_t.mean())
    lf_std = float(j_t.std(ddof=0))
    lf_cv = float(lf_std / max(abs(lf_mean), 1e-12))
    dJ = J_t - J_avg[None, :, :]
    rel_frob = float(
        np.linalg.norm(dJ, axis=(1, 2)).mean()
        / max(float(np.linalg.norm(J_avg)), 1e-12))

    out = {
        "trace_J": float(np.trace(J_avg)),
        "mean_mu_sum": float(mu.mean(axis=0).sum()),
        "local_fisher_mean": lf_mean,
        "local_fisher_std": lf_std,
        "local_fisher_cv": lf_cv,
        "local_fisher_q10": float(np.quantile(j_t, 0.10)),
        "local_fisher_q90": float(np.quantile(j_t, 0.90)),
        "local_fisher_rel_frob": rel_frob,
    }
    for L in (4, 8):
        G = _gram_terms(A, J_avg, L)
        Gg = _gram_terms(A, J_gauss, L)
        g = float(np.trace(W_task @ G))
        gg = float(np.trace(W_task @ Gg))
        M_task = _sym((W_probe @ G @ W_probe.T) / float(m))
        tr_M = float(np.trace(M_task))
        ev = np.linalg.eigvalsh(G)
        max_ev = max(1.0, float(np.max(np.abs(ev))))
        out.update({
            f"g_L{L}": g,
            f"g_gauss_L{L}": gg,
            f"gauss_fisher_ratio{L}": float(g / max(gg, 1e-300)),
            f"task_eff_rank{L}": _effective_rank(M_task),
            f"gram_eff_rank{L}": _effective_rank(G),
            f"gram_min_eig{L}": float(ev.min()),
            f"gram_max_eig{L}": float(ev.max()),
            f"gram_psd_ok{L}": bool(float(ev.min()) >= -GRAM_TOL_REL * max_ev),
            f"gram_sym_diff{L}": float(np.max(np.abs(G - G.T))),
            f"trace_identity_diff{L}": float(abs(g - tr_M)),
            f"G_L{L}": G.tolist(),
            f"M_task{L}": M_task.tolist(),
        })
    G4 = np.asarray(out["G_L4"], dtype=np.float64)
    G8 = np.asarray(out["G_L8"], dtype=np.float64)
    ok_delta, min_delta = _psd_ok(G8 - G4)
    out["gram_delta_min_eig"] = min_delta
    out["gram_delta_psd_ok"] = bool(ok_delta)
    return out


def _gram_gate_row(gram: dict) -> dict:
    sym_worst = max(float(gram["gram_sym_diff4"]), float(gram["gram_sym_diff8"]))
    tr_worst = max(float(gram["trace_identity_diff4"]),
                   float(gram["trace_identity_diff8"]))
    trace_scale = max(1.0, abs(float(gram["g_L4"])), abs(float(gram["g_L8"])))
    trace_rel = float(tr_worst / trace_scale)
    psd_ok = bool(
        bool(gram["gram_psd_ok4"]) and bool(gram["gram_psd_ok8"])
        and bool(gram["gram_delta_psd_ok"]))
    trace_ok = bool(trace_rel <= GRAM_TRACE_TOL)
    sym_ok = bool(sym_worst <= 1e-10)
    pass_row = bool(psd_ok and trace_ok and sym_ok)
    return {
        "pass": pass_row,
        "sym_worst": sym_worst,
        "trace_worst": tr_worst,
        "trace_rel": trace_rel,
        "psd_ok": psd_ok,
        "trace_ok": trace_ok,
        "sym_ok": sym_ok,
    }


def _row_finite(row: dict) -> bool:
    arrays = [
        np.asarray(row["risk1_per_probe"], dtype=np.float64),
        np.asarray(row["ent1_per_probe"], dtype=np.float64),
        np.asarray(row["risk2_per_probe"], dtype=np.float64),
        np.asarray(row["ent2_per_probe"], dtype=np.float64),
        np.asarray(row["gramian"]["G_L4"], dtype=np.float64),
        np.asarray(row["gramian"]["G_L8"], dtype=np.float64),
    ]
    ok = all(np.isfinite(a).all() for a in arrays)
    for key in ("E_REAL", "E_REAL_2s", "E_BAYES_H", "E_BAYES_H_2s",
                "E_MISMATCH_H", "fit_loglik_laplace", "spectral_radius_A"):
        ok = bool(ok and np.isfinite(float(row[key])))
    for key, val in row["gramian"].items():
        if isinstance(val, (list, tuple)):
            continue
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            ok = bool(ok and np.isfinite(float(val)))
    return bool(ok)


# ---------------------------------------------------------------------------
# animal cell
# ---------------------------------------------------------------------------

def run_animal_cell(animal: str) -> dict:
    proto, proto_detail = load_protocol()
    art = verify_reference_artifacts(proto)
    _require(art["pass"], f"reference artifact SHA mismatch: {art['mismatches']}")
    out_path = _cell_path(animal)
    if out_path.exists():
        old = json.loads(out_path.read_text())
        if old.get("protocol_sha256") == PROTOCOL_SHA256:
            print(f"[p1] skip existing {out_path}", flush=True)
            return old

    t_all = time.time()
    arch_cell, arch_sha = _load_archived_p2(animal, proto)
    assets = p2.load_real_assets(animal, "bin250")
    Yfit = np.asarray(assets["fit_counts"], dtype=np.int64)
    Yev = np.asarray(assets["eval_counts"], dtype=np.int64)
    hist_full = np.vstack([Yfit, Yev]).astype(np.int64)
    n_units = int(Yfit.shape[1])
    probes = [int(x) for x in p2.heldout_indices(n_units)]
    probe_set = set(probes)
    pool = sorted(u for u in range(n_units) if u not in probe_set)
    pool_size = len(pool)
    kgrid = _expected_k_grid(pool_size)
    origins = _expected_origins()

    arch_probes = [int(x) for x in arch_cell["probes"]]
    arch_pool = [int(x) for x in arch_cell["pool"]]
    arch_origins = [int(x) for x in arch_cell["origins_r0_abs"]]
    arch_map = {}
    for strat, rows in arch_cell["results"].items():
        for row in rows:
            arch_map[(strat, int(row["rep"]), int(row["k"]))] = row

    # G-DATA
    data_checks = {
        "assets_heldout_equal": bool([int(x) for x in assets["heldout"]] == probes),
        "probes_equal_heldout": bool(probes == [int(x) for x in np.random.default_rng(HELDOUT_SEED).permutation(n_units)[:HELDOUT_N]]),
        "probes_equal_arch": bool(probes == arch_probes),
        "pool_equal_arch": bool(pool == arch_pool),
        "probes_pool_disjoint": bool(len(probe_set & set(pool)) == 0 and len(pool) == pool_size),
        "origins_equal_expected": bool(origins == arch_origins and len(origins) == N_ORIGINS),
        "shapes_ok": bool(Yfit.shape == (FIT_BINS, n_units) and Yev.shape == (EVAL_BINS, n_units)),
        "nonnegative": bool((Yfit >= 0).all() and (Yev >= 0).all()),
        "arch_loaded_ok": bool(arch_sha == proto["reference_artifacts"][
            f"results/magi_hg/p2_obs_scaling_cells/{animal}_obs_scaling_cell.json"]),
        "reference_artifacts_ok": bool(art["pass"] and art["n_checked"] == 20),
        "arch_k_grid_contains_ours": bool(all(
            k in [int(x) for x in arch_cell["k_grid"]] for k in kgrid)),
    }
    prov = assets.get("provenance", {})
    data_checks.update({
        "provenance_animal_ok": bool(prov.get("animal") == animal),
        "provenance_plds_fit_sha_verified": bool(
            prov.get("plds_fit_sha_verified") is True),
        "provenance_sha_fields_present": bool(all(
            isinstance(prov.get(k), str) and len(prov.get(k, "")) == 64
            for k in ("fitmeta_sha256", "plds_fit_sha256", "fits_sha256",
                      "fit_counts_sha256", "eval_counts_sha256"))),
    })
    data_pass = bool(all(data_checks.values()))

    # G-PAIR design checks (archived subset geometry / deterministic seeds)
    pair_checks = {
        "design_rows_present": True,
        "subset_len_eq_k": True,
        "subset_sorted": True,
        "subset_in_pool": True,
        "subset_disjoint_probes": True,
        "subset_nested_per_strategy_rep": True,
        "full_subset_eq_pool": True,
        "arch_row_k_rep_match": True,
        "arch_fit_seed_recomputed": True,
        "selected_k_grid_matches_rule": bool(kgrid == _expected_k_grid(pool_size)),
    }
    pair_pre_mismatches = []
    for strat in STRATEGIES:
        for rep in REPS[strat]:
            prev_subset = None
            for k in kgrid:
                arch_row = arch_map.get((strat, int(rep), int(k)))
                if arch_row is None:
                    pair_checks["design_rows_present"] = False
                    pair_pre_mismatches.append({
                        "animal": animal, "strategy": strat, "rep": int(rep),
                        "k": int(k), "error": "missing_arch_row"})
                    continue
                sub = [int(x) for x in arch_row["subset"]]
                sub_set = set(sub)
                if len(sub) != int(k) or len(sub) != int(arch_row.get("k", -1)):
                    pair_checks["subset_len_eq_k"] = False
                if sub != sorted(sub):
                    pair_checks["subset_sorted"] = False
                if not sub_set.issubset(set(pool)):
                    pair_checks["subset_in_pool"] = False
                if sub_set & probe_set:
                    pair_checks["subset_disjoint_probes"] = False
                if (int(arch_row.get("k", -1)) != int(k)
                        or int(arch_row.get("rep", -1)) != int(rep)):
                    pair_checks["arch_row_k_rep_match"] = False
                exp_seed = _seed_stream("fit", animal, strat, rep, k)
                if int(arch_row.get("fit_seed", -1)) != int(exp_seed):
                    pair_checks["arch_fit_seed_recomputed"] = False
                if prev_subset is not None:
                    if (not prev_subset.issubset(sub_set)
                            or len(sub_set) <= len(prev_subset)):
                        pair_checks["subset_nested_per_strategy_rep"] = False
                if int(k) == int(pool_size) and sub_set != set(pool):
                    pair_checks["full_subset_eq_pool"] = False
                prev_subset = sub_set
    if not all(pair_checks.values()):
        pair_pre_mismatches.append({
            "animal": animal, "strategy": "ALL", "rep": -1, "k": -1,
            "error": "pair_design_check_failed",
            "pair_checks": pair_checks})

    results = {strat: [] for strat in STRATEGIES}
    pair_mismatches = list(pair_pre_mismatches)
    gram_worst = {"sym_worst": 0.0, "trace_worst": 0.0,
                  "trace_rel_worst": 0.0, "min_rel_eig": 0.0, "rows_bad": 0}

    finite_bad = []
    spec_bad = []
    causal_worst = 0.0
    causal_checks = 0
    origins_sample = [origins[CAUSAL_ORIGIN_IDX[0]], origins[CAUSAL_ORIGIN_IDX[1]],
                      origins[CAUSAL_ORIGIN_IDX[2]]]
    nlb_detail = None
    em_all_iter = []
    converged_false = 0
    n_rows = 0

    for strat in STRATEGIES:
        for rep in REPS[strat]:
            for k in kgrid:
                arch_row = arch_map.get((strat, int(rep), int(k)))
                _require(arch_row is not None,
                         f"missing archived row {animal} {strat} rep{rep} k{k}")
                subset = [int(x) for x in arch_row["subset"]]
                seed_fit = int(arch_row["fit_seed"])
                if subset != [int(x) for x in arch_row["subset"]]:
                    pair_mismatches.append({"animal": animal, "strategy": strat,
                                            "rep": int(rep), "k": int(k),
                                            "error": "subset_copy"})
                for d in D_GRID:
                    fit = fit_subset(Yfit, subset, d, seed_fit)
                    params = fit["params"]
                    res = po.score_cell_e_real(
                        hist_full, subset, fit, probes, origins, DT, HORIZON,
                        N_GRID, MC_DRAWS)
                    nll, ent = res["nll"], res["ent"]
                    risk1 = nll[:, :H1S, :].mean(axis=(0, 1))
                    ent1 = ent[:, :H1S, :].mean(axis=(0, 1))
                    risk2 = nll[:, :H2S, :].mean(axis=(0, 1))
                    ent2 = ent[:, :H2S, :].mean(axis=(0, 1))
                    W_probe = np.asarray(res["decoder"]["W"], dtype=np.float64)
                    ms_fit = np.asarray(res["ms"], dtype=np.float64)[:FIT_BINS]
                    gram = gramian_diagnostics(params, ms_fit, W_probe, subset,
                                               Yfit, DT)
                    A = np.asarray(params["A"], dtype=np.float64)
                    rho = _spectral_radius(A)
                    row = {
                        "strategy": strat,
                        "rep": int(rep),
                        "k": int(k),
                        "d": int(d),
                        "subset": subset,
                        "fit_seed": int(seed_fit),
                        "em_iterations": int(fit.get("em_iterations", -1)),
                        "em_converged": bool(fit.get("converged", False)),
                        "fit_loglik_laplace": float(fit.get("fit_loglik_laplace", float("nan"))),
                        "spectral_radius_A": float(rho),
                        "risk1_per_probe": [float(x) for x in risk1],
                        "ent1_per_probe": [float(x) for x in ent1],
                        "risk2_per_probe": [float(x) for x in risk2],
                        "ent2_per_probe": [float(x) for x in ent2],
                        "E_REAL": float(risk1.mean()),
                        "E_REAL_2s": float(risk2.mean()),
                        "E_BAYES_H": float(ent1.mean()),
                        "E_BAYES_H_2s": float(ent2.mean()),
                        "E_MISMATCH_H": float(risk1.mean() - ent1.mean()),
                        "gramian": gram,
                    }
                    finite_ok = _row_finite(row)
                    row["finite"] = bool(finite_ok)
                    if not finite_ok:
                        finite_bad.append({"strategy": strat, "rep": int(rep),
                                           "k": int(k), "d": int(d)})
                    if rho > SPEC_CAP + 1e-9:
                        spec_bad.append({"strategy": strat, "rep": int(rep),
                                         "k": int(k), "d": int(d), "rho": rho})
                    gg = _gram_gate_row(gram)
                    gram_worst["sym_worst"] = max(gram_worst["sym_worst"],
                                                  float(gg["sym_worst"]))
                    gram_worst["trace_worst"] = max(gram_worst["trace_worst"],
                                                    float(gg["trace_worst"]))
                    gram_worst["trace_rel_worst"] = max(
                        gram_worst["trace_rel_worst"], float(gg["trace_rel"]))
                    for key in ("gram_min_eig4", "gram_min_eig8"):
                        ev = float(gram[key])
                        scale = max(1.0, abs(float(gram[key.replace("gram_min_eig", "gram_max_eig")])))
                        gram_worst["min_rel_eig"] = min(
                            gram_worst["min_rel_eig"], ev / scale)
                    if not gg["pass"]:
                        gram_worst["rows_bad"] += 1
                    # G-PAIR: per-row equality against archived row
                    if (subset != [int(x) for x in arch_row["subset"]]
                            or int(seed_fit) != int(arch_row["fit_seed"])
                            or int(arch_row["k"]) != int(k)
                            or int(arch_row["rep"]) != int(rep)):
                        pair_mismatches.append({
                            "animal": animal, "strategy": strat, "rep": int(rep),
                            "k": int(k), "d": int(d), "error": "archived_row_mismatch"})
                    # G-CAUSAL frozen sampled rows
                    is_causal = bool(
                        (strat == "task_riccati_probe" and int(k) == 16)
                        or (strat == "random_nested" and int(rep) == 0
                            and int(k) == 16 and int(d) == 4)
                        or (strat == "loading_norm_desc" and int(k) == 16
                            and int(d) == 4)
                    )
                    if is_causal:
                        cw = po.causality_check(
                            hist_full, subset, fit, probes, origins_sample,
                            DT, HORIZON, N_GRID, MC_DRAWS)
                        causal_worst = max(causal_worst, float(cw))
                        causal_checks += 1
                    em_all_iter.append(int(row["em_iterations"]))
                    if not row["em_converged"]:
                        converged_false += 1
                    n_rows += 1
                    results[strat].append(row)

    # G-REPRO: archived-config replay rows
    cal_rows = []
    cal_max_diff = 0.0
    cal_ok = True
    for strat, rep, k, d in CAL_ROWS:
        arch_row = arch_map[(strat, rep, k)]
        subset = [int(x) for x in arch_row["subset"]]
        seed_fit = int(arch_row["fit_seed"])
        fit = fit_subset_config(Yfit, subset, d, seed_fit, EMCFG_ARCHIVE)
        res = po.score_cell_e_real(hist_full, subset, fit, probes, origins,
                                   DT, HORIZON, N_GRID, MC_DRAWS)
        risk1 = res["nll"][:, :H1S, :].mean(axis=(0, 1))
        ent1 = res["ent"][:, :H1S, :].mean(axis=(0, 1))
        e_real = float(risk1.mean())
        e_bayes = float(ent1.mean())
        diffs = {
            "risk1_per_probe": float(np.max(np.abs(
                risk1 - np.asarray(arch_row["risk1_per_probe"], dtype=np.float64)))),
            "E_REAL": abs(e_real - float(arch_row["E_REAL"])),
            "E_BAYES_H": abs(e_bayes - float(arch_row["E_BAYES_H"])),
        }
        md = float(max(diffs.values()))
        cal_max_diff = max(cal_max_diff, md)
        row_ok = bool(md <= REPRO_TOL)
        cal_ok = bool(cal_ok and row_ok)
        cal_rows.append({
            "strategy": strat, "rep": int(rep), "k": int(k), "d": int(d),
            "subset": subset, "fit_seed": seed_fit,
            "em_config": EMCFG_ARCHIVE,
            "E_REAL": e_real, "E_BAYES_H": e_bayes,
            "archived_E_REAL": float(arch_row["E_REAL"]),
            "archived_E_BAYES_H": float(arch_row["E_BAYES_H"]),
            "diffs": diffs, "max_abs_diff": md, "pass": row_ok,
        })

    # G-NLB: permute probe fit-window counts, refit task k=16 d=4
    task16 = arch_map[("task_riccati_probe", 0, 16)]
    subset_nlb = [int(x) for x in task16["subset"]]
    seed_nlb = int(task16["fit_seed"])
    Yperm = Yfit.copy()
    rng_perm = np.random.default_rng(991)
    for j in probes:
        Yperm[:, j] = rng_perm.permutation(Yfit[:, j])
    f1 = fit_subset(Yfit, subset_nlb, 4, seed_nlb)
    f2 = fit_subset(Yperm, subset_nlb, 4, seed_nlb)
    nlb_max = 0.0
    for key in ("A", "Q", "C", "b", "mu0", "V0"):
        nlb_max = max(nlb_max, float(np.max(np.abs(
            np.asarray(f1["params"][key], dtype=np.float64)
            - np.asarray(f2["params"][key], dtype=np.float64)))))
    nlb_detail = {
        "strategy": "task_riccati_probe", "rep": 0, "k": 16, "d": 4,
        "subset": subset_nlb, "fit_seed": seed_nlb,
        "em_config": EMCFG,
        "max_abs_diff": float(nlb_max),
        "pass": bool(nlb_max == 0.0),
    }

    gram_rows = []
    for strat in STRATEGIES:
        for row in results[strat]:
            gg = _gram_gate_row(row["gramian"])
            if not gg["pass"]:
                gram_rows.append({"strategy": strat, "d": row["d"], "k": row["k"],
                                  "rep": row["rep"], "detail": gg})
    gram_pass = bool(len(gram_rows) == 0)

    gates = {
        "G-PROTO": {
            "pass": bool(proto_detail["pass"]),
            "protocol_sha256_constant": PROTOCOL_SHA256,
            "protocol_recalculated_sha256": proto_detail["protocol_recalculated_sha256"],
        },
        "G-DATA": {
            "pass": data_pass,
            "checks": data_checks,
            "reference_artifacts_checked": int(art["n_checked"]),
            "archived_p2_cell_sha256": arch_sha,
        },
        "G-PAIR": {
            "pass": bool(len(pair_mismatches) == 0),
            "checks": pair_checks,
            "n_design_rows": int(sum(len(REPS[s]) * len(kgrid) for s in STRATEGIES)),
            "n_rows_checked": n_rows,
            "mismatches": pair_mismatches,
        },
        "G-REPRO": {
            "pass": bool(cal_ok),
            "rows": cal_rows,
            "max_abs_diff": float(cal_max_diff),
            "tol": REPRO_TOL,
        },
        "G-FIN": {
            "pass": bool(len(finite_bad) == 0 and len(spec_bad) == 0),
            "finite_bad": finite_bad,
            "spectral_bad": spec_bad,
            "spectral_cap": SPEC_CAP,
            "n_rows": n_rows,
        },
        "G-GRAM": {
            "pass": gram_pass,
            "sym_worst": float(gram_worst["sym_worst"]),
            "trace_worst": float(gram_worst["trace_worst"]),
            "trace_rel_worst": float(gram_worst["trace_rel_worst"]),
            "min_rel_eig": float(gram_worst["min_rel_eig"]),
            "bad_rows": gram_rows,
            "tol_rel": GRAM_TOL_REL,
            "trace_tol": GRAM_TRACE_TOL,
        },
        "G-CAUSAL": {
            "pass": bool(causal_worst == 0.0 and causal_checks == 5),
            "max_abs_diff": float(causal_worst),
            "n_checks": int(causal_checks),
            "expected_checks": 5,
            "origin_sample": origins_sample,
            "scope": CAUSAL_ORIGIN_DESC,
        },
        "G-NLB": {
            "pass": bool(nlb_detail["pass"]),
            "max_abs_diff": float(nlb_detail["max_abs_diff"]),
            "detail": nlb_detail,
        },
    }
    all_gates_pass = bool(all(g["pass"] for g in gates.values()))
    out = {
        "schema": CELL_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_detail["protocol_recalculated_sha256"],
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "animal": animal,
        "n_units": int(n_units),
        "pool_size": int(pool_size),
        "probes": probes,
        "pool": pool,
        "k_grid": kgrid,
        "d_grid": list(D_GRID),
        "origins_r0_abs": origins,
        "random_reps": 5,
        "sources": {
            "archived_p2_cell_rel": f"results/magi_hg/p2_obs_scaling_cells/{animal}_obs_scaling_cell.json",
            "archived_p2_cell_sha256": arch_sha,
            "archived_p2_protocol_sha256": proto["reference_artifacts"]["results/magi_hg/p2_obs_scaling_protocol.json"],
            "reference_artifacts_checked": int(art["n_checked"]),
            "em_config": EMCFG,
            "calibration_em_config": EMCFG_ARCHIVE,
        },
        "results": results,
        "calibration": {
            "rows": cal_rows,
            "max_abs_diff": float(cal_max_diff),
            "tol": REPRO_TOL,
            "pass": bool(cal_ok),
        },
        "gates": gates,
        "all_gates_pass": all_gates_pass,
        "n_rows": int(n_rows),
        "em_iterations_min": int(min(em_all_iter)) if em_all_iter else -1,
        "em_iterations_max": int(max(em_all_iter)) if em_all_iter else -1,
        "converged_false_count": int(converged_false),
        "seconds": float(time.time() - t_all),
    }
    _write_json(out_path, out)
    print(f"[p1] wrote {out_path.relative_to(contract.ROOT)} animal={animal} "
          f"rows={n_rows} all_gates_pass={all_gates_pass} seconds={out['seconds']:.1f}",
          flush=True)
    return out


# ---------------------------------------------------------------------------
# aggregation helpers
# ---------------------------------------------------------------------------

def _stat_summary(vals) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "values": [], "median": float("nan"), "mean": float("nan"),
                "min": float("nan"), "max": float("nan"), "n_positive": 0,
                "n_negative": 0, "n_zero": 0,
                "wilcoxon_greater": {"Wplus": 0.0, "p_greater_exact": 1.0,
                                     "n_nonzero": 0},
                "wilcoxon_two_sided": {"p_two_sided_exact": 1.0,
                                       "n_nonzero": 0}}
    nz = a[a != 0.0]
    if nz.size == 0:
        p2s = {"p_two_sided_exact": 1.0, "n_nonzero": 0}
    else:
        p2s = {
            "p_two_sided_exact": float(
                wilcoxon(nz, alternative="two-sided", method="exact").pvalue),
            "n_nonzero": int(nz.size),
        }
    return {
        "n": int(a.size),
        "values": [float(v) for v in a],
        "median": float(np.median(a)),
        "mean": float(a.mean()),
        "min": float(a.min()),
        "max": float(a.max()),
        "n_positive": int(np.sum(a > 0.0)),
        "n_negative": int(np.sum(a < 0.0)),
        "n_zero": int(np.sum(a == 0.0)),
        "wilcoxon_greater": p2._wilcoxon_one_sided_greater(a),
        "wilcoxon_two_sided": p2s,
    }


def _shift_label(vals) -> str:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return "saturation_location_unchanged_or_mixed"
    med = float(np.median(a))
    if int(np.sum(a > 0.0)) >= 5 and med > 0.0:
        return "dimension_shift_right"
    if int(np.sum(a < 0.0)) >= 5 and med < 0.0:
        return "dimension_shift_left"
    return "saturation_location_unchanged_or_mixed"


GRAM_SCALAR_FIELDS = (
    "g_L4", "g_L8", "g_gauss_L4", "g_gauss_L8",
    "gauss_fisher_ratio4", "gauss_fisher_ratio8",
    "task_eff_rank4", "task_eff_rank8", "gram_eff_rank4", "gram_eff_rank8",
    "trace_J", "mean_mu_sum", "local_fisher_mean", "local_fisher_std",
    "local_fisher_cv", "local_fisher_q10", "local_fisher_q90",
    "local_fisher_rel_frob", "gram_delta_min_eig",
)


def _animal_curves(cell: dict) -> dict:
    curves = {}
    for strat in STRATEGIES:
        rows = cell["results"][strat]
        curves[strat] = {}
        for d in D_GRID:
            rows_d = [r for r in rows if int(r["d"]) == int(d)]
            ks = sorted({int(r["k"]) for r in rows_d})
            byk = {}
            for k in ks:
                rk = [r for r in rows_d if int(r["k"]) == int(k)]
                risk1 = np.mean([np.asarray(r["risk1_per_probe"], dtype=np.float64)
                                 for r in rk], axis=0)
                ent1 = np.mean([np.asarray(r["ent1_per_probe"], dtype=np.float64)
                                for r in rk], axis=0)
                risk2 = np.mean([np.asarray(r["risk2_per_probe"], dtype=np.float64)
                                 for r in rk], axis=0)
                ent2 = np.mean([np.asarray(r["ent2_per_probe"], dtype=np.float64)
                                for r in rk], axis=0)
                gram_mean = {}
                for f in GRAM_SCALAR_FIELDS:
                    gram_mean[f] = float(np.mean([
                        float(r["gramian"][f]) for r in rk]))
                byk[str(int(k))] = {
                    "k": int(k),
                    "d": int(d),
                    "n_rows": int(len(rk)),
                    "n_reps": int(len(rk)),
                    "risk1_per_probe": [float(x) for x in risk1],
                    "ent1_per_probe": [float(x) for x in ent1],
                    "risk2_per_probe": [float(x) for x in risk2],
                    "ent2_per_probe": [float(x) for x in ent2],
                    "E_REAL": float(risk1.mean()),
                    "E_REAL_2s": float(risk2.mean()),
                    "E_BAYES_H": float(ent1.mean()),
                    "E_BAYES_H_2s": float(ent2.mean()),
                    "E_MISMATCH_H": float(risk1.mean() - ent1.mean()),
                    "em_iterations_mean": float(np.mean([
                        int(r["em_iterations"]) for r in rk])),
                    "em_converged_count": int(sum(
                        1 for r in rk if bool(r["em_converged"]))),
                    "converged_false_count": int(sum(
                        1 for r in rk if not bool(r["em_converged"]))),
                    "gramian_mean": gram_mean,
                }
            curves[strat][str(d)] = byk
    return curves


def _saturation_for_curve(animal: str, strat: str, d: int, curve_d: dict) -> dict:
    ks = sorted(int(k) for k in curve_d.keys())
    full = ks[-1]
    if 32 in ks:
        transitions = [(8, 16), (16, 32)]
        if full > 32:
            transitions.append((32, full))
    else:
        transitions = [(8, 16)]
        if full > 16:
            transitions.append((16, full))
    tr_out = []
    onset = None
    rank = len(transitions)
    for idx, (a, b) in enumerate(transitions):
        va = np.asarray(curve_d[str(a)]["risk1_per_probe"], dtype=np.float64)
        vb = np.asarray(curve_d[str(b)]["risk1_per_probe"], dtype=np.float64)
        rel = (va - vb) / np.maximum(va, 1e-12)
        rng = np.random.default_rng(_seed_stream("boot", animal, strat, d, a, b))
        idx_boot = rng.integers(0, rel.size, size=(N_BOOT, rel.size))
        boot = rel[idx_boot].mean(axis=1)
        mean_rel = float(rel.mean())
        ci_lo, ci_hi = np.quantile(boot, [0.025, 0.975])
        sat = bool(mean_rel < 0.01 and float(ci_hi) < 0.02)
        worsening = bool(mean_rel < 0.0)
        tr_out.append({
            "from_k": int(a), "to_k": int(b),
            "mean_rel_improvement": mean_rel,
            "ci95_low": float(ci_lo), "ci95_high": float(ci_hi),
            "saturated_criterion": sat,
            "worsening": worsening,
            "saturation_related": bool(sat or worsening),
        })
        if (sat or worsening) and onset is None and rank == len(transitions):
            onset = int(a)
            rank = int(idx)
    vals = [float(curve_d[str(k)]["E_REAL"]) for k in ks]
    min_idx = int(np.argmin(vals))
    rise_after = bool(any(vals[i + 1] > vals[i]
                          for i in range(min_idx, len(vals) - 1)))
    u_shape = bool(rise_after and vals[-1] > vals[min_idx])
    return {
        "transitions": tr_out,
        "onset_k": onset,
        "saturation_rank": int(rank),
        "right_censored": bool(onset is None),
        "n_transitions": int(len(transitions)),
        "k_star": int(ks[min_idx]),
        "u_shape": u_shape,
        "E_REAL_curve": {str(k): float(curve_d[str(k)]["E_REAL"]) for k in ks},
        "E_REAL_2s_curve": {str(k): float(curve_d[str(k)]["E_REAL_2s"]) for k in ks},
    }


def _animal_analysis(cell: dict) -> dict:
    animal = cell["animal"]
    curves = _animal_curves(cell)
    sats = {}
    shifts = {}
    for strat in STRATEGIES:
        sats[strat] = {}
        for d in D_GRID:
            sats[strat][str(d)] = _saturation_for_curve(
                animal, strat, d, curves[strat][str(d)])
        curve_d4 = curves[strat]["4"]
        curve_d8 = curves[strat]["8"]
        curve_d2 = curves[strat]["2"]
        ks_common = sorted(set(int(k) for k in curve_d4.keys())
                           & set(int(k) for k in curve_d8.keys()))
        delta_e_84 = {}
        delta_e_82 = {}
        delta_e_42 = {}
        delta_g_84 = {}
        delta_rank4_84 = {}
        delta_tracej_84 = {}
        delta_cv_84 = {}
        for k in ks_common:
            sk = str(k)
            e4 = float(curve_d4[sk]["E_REAL"])
            e8 = float(curve_d8[sk]["E_REAL"])
            e2 = float(curve_d2[sk]["E_REAL"])
            delta_e_84[sk] = float(e8 - e4)
            delta_e_82[sk] = float(e8 - e2)
            delta_e_42[sk] = float(e4 - e2)
            g4m = curve_d4[sk]["gramian_mean"]
            g8m = curve_d8[sk]["gramian_mean"]
            delta_g_84[sk] = float(g8m["g_L4"] - g4m["g_L4"])
            delta_rank4_84[sk] = float(g8m["task_eff_rank4"] - g4m["task_eff_rank4"])
            delta_tracej_84[sk] = float(g8m["trace_J"] - g4m["trace_J"])
            delta_cv_84[sk] = float(g8m["local_fisher_cv"] - g4m["local_fisher_cv"])
        e8_8, e8_16 = float(curve_d8["8"]["E_REAL"]), float(curve_d8["16"]["E_REAL"])
        e4_8, e4_16 = float(curve_d4["8"]["E_REAL"]), float(curve_d4["16"]["E_REAL"])
        interaction_8_16 = float((e8_8 - e8_16) - (e4_8 - e4_16))
        interaction_16_32 = None
        if "32" in curve_d8 and "32" in curve_d4:
            interaction_16_32 = float(
                (e8_16 - float(curve_d8["32"]["E_REAL"]))
                - (e4_16 - float(curve_d4["32"]["E_REAL"])))
        full_k = sorted(int(k) for k in curve_d8.keys())[-1]
        full_e8 = float(curve_d8[str(full_k)]["E_REAL"])
        full_e4 = float(curve_d4[str(full_k)]["E_REAL"])
        shifts[strat] = {
            "saturation_rank": {str(d): int(sats[strat][str(d)]["saturation_rank"])
                                for d in D_GRID},
            "onset_k": {str(d): sats[strat][str(d)]["onset_k"] for d in D_GRID},
            "shift_rank_d8_minus_d4": int(
                int(sats[strat]["8"]["saturation_rank"])
                - int(sats[strat]["4"]["saturation_rank"])),
            "shift_rank_d8_minus_d2": int(
                int(sats[strat]["8"]["saturation_rank"])
                - int(sats[strat]["2"]["saturation_rank"])),
            "shift_rank_d4_minus_d2": int(
                int(sats[strat]["4"]["saturation_rank"])
                - int(sats[strat]["2"]["saturation_rank"])),
            "onset_shift_8_minus_4": (
                None if sats[strat]["8"]["onset_k"] is None
                or sats[strat]["4"]["onset_k"] is None
                else int(sats[strat]["8"]["onset_k"])
                - int(sats[strat]["4"]["onset_k"])),
            "delta_E_d8_minus_d4": delta_e_84,
            "delta_E_d8_minus_d2": delta_e_82,
            "delta_E_d4_minus_d2": delta_e_42,
            "delta_g_L4_d8_minus_d4": delta_g_84,
            "delta_task_eff_rank4_d8_minus_d4": delta_rank4_84,
            "delta_trace_J_d8_minus_d4": delta_tracej_84,
            "delta_local_fisher_cv_d8_minus_d4": delta_cv_84,
            "interaction_8_16": interaction_8_16,
            "interaction_16_32": interaction_16_32,
            "full_k": int(full_k),
            "full_E_REAL_d8_minus_d4": float(full_e8 - full_e4),
        }
    return {"curves": curves, "saturation": sats, "shifts": shifts}


def _numeric_diff(a, b, path="") -> tuple[float, list[str]]:
    """Recursive max numeric diff; returns (max_diff, structural_mismatches)."""
    max_d = 0.0
    mism = []
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            mism.append(f"{path}:keys")
            return max_d, mism
        for k in a:
            d, m = _numeric_diff(a[k], b[k], f"{path}.{k}")
            max_d = max(max_d, d)
            mism.extend(m)
        return max_d, mism
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            mism.append(f"{path}:len")
            return max_d, mism
        for i, (x, y) in enumerate(zip(a, b)):
            d, m = _numeric_diff(x, y, f"{path}[{i}]")
            max_d = max(max_d, d)
            mism.extend(m)
        return max_d, mism
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            mism.append(f"{path}:{a}!={b}")
        return max_d, mism
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (np.isfinite(a) and np.isfinite(b)):
            if np.isnan(a) and np.isnan(b):
                return max_d, mism
            mism.append(f"{path}:nonfinite")
            return max_d, mism
        return max(max_d, abs(float(a) - float(b))), mism
    if a != b:
        mism.append(f"{path}:{a}!={b}")
    return max_d, mism


def _cohort_from_cells(cells: dict, proto: dict, proto_detail: dict) -> dict:
    per_animal = {}
    for animal in ANIMALS:
        cell = cells[animal]
        an = _animal_analysis(cell)
        per_animal[animal] = {
            "n_units": int(cell["n_units"]),
            "pool_size": int(cell["pool_size"]),
            "probes": [int(x) for x in cell["probes"]],
            "k_grid": [int(x) for x in cell["k_grid"]],
            "curves": an["curves"],
            "saturation": an["saturation"],
            "shifts": an["shifts"],
            "converged_false_count": int(cell.get("converged_false_count", 0)),
            "em_iterations_min": int(cell.get("em_iterations_min", -1)),
            "em_iterations_max": int(cell.get("em_iterations_max", -1)),
        }

    cohort = {}
    for strat in STRATEGIES:
        shift84 = [per_animal[a]["shifts"][strat]["shift_rank_d8_minus_d4"]
                   for a in ANIMALS]
        shift82 = [per_animal[a]["shifts"][strat]["shift_rank_d8_minus_d2"]
                   for a in ANIMALS]
        shift42 = [per_animal[a]["shifts"][strat]["shift_rank_d4_minus_d2"]
                   for a in ANIMALS]
        inter816 = [per_animal[a]["shifts"][strat]["interaction_8_16"]
                    for a in ANIMALS]
        inter1632_vals = [per_animal[a]["shifts"][strat]["interaction_16_32"]
                          for a in ANIMALS
                          if per_animal[a]["shifts"][strat]["interaction_16_32"]
                          is not None]
        inter1632_animals = [a for a in ANIMALS
                             if per_animal[a]["shifts"][strat]["interaction_16_32"]
                             is not None]

        # delta_E and delta_g summaries by fixed k and full-pool
        def by_k_dict(delta_key):
            out = {}
            for k in (8, 16, 32):
                vals = [float(per_animal[a]["shifts"][strat][delta_key][str(k)])
                        for a in ANIMALS
                        if str(k) in per_animal[a]["shifts"][strat][delta_key]]
                if vals:
                    out[str(k)] = _stat_summary(vals)
            full_vals = []
            for a in ANIMALS:
                dct = per_animal[a]["shifts"][strat][delta_key]
                fk = str(per_animal[a]["shifts"][strat]["full_k"])
                if fk in dct:
                    full_vals.append(float(dct[fk]))
            out["full_pool"] = _stat_summary(full_vals)
            return out

        # curve-level cohort stats for E_REAL / gramian by d,k
        curve_stats = {}
        for d in D_GRID:
            dkey = str(d)
            all_ks = sorted(set().union(*[
                set(per_animal[a]["curves"][strat][dkey].keys())
                for a in ANIMALS]))
            byk = {}
            for kstr in all_ks:
                e_vals = [float(per_animal[a]["curves"][strat][dkey][kstr]["E_REAL"])
                          for a in ANIMALS
                          if kstr in per_animal[a]["curves"][strat][dkey]]
                e2_vals = [float(per_animal[a]["curves"][strat][dkey][kstr]["E_REAL_2s"])
                           for a in ANIMALS
                           if kstr in per_animal[a]["curves"][strat][dkey]]
                g_vals = [float(per_animal[a]["curves"][strat][dkey][kstr]["gramian_mean"]["g_L4"])
                          for a in ANIMALS
                          if kstr in per_animal[a]["curves"][strat][dkey]]
                te_vals = [float(per_animal[a]["curves"][strat][dkey][kstr]["gramian_mean"]["task_eff_rank4"])
                           for a in ANIMALS
                           if kstr in per_animal[a]["curves"][strat][dkey]]
                cv_vals = [float(per_animal[a]["curves"][strat][dkey][kstr]["gramian_mean"]["local_fisher_cv"])
                           for a in ANIMALS
                           if kstr in per_animal[a]["curves"][strat][dkey]]
                gr_vals = [float(per_animal[a]["curves"][strat][dkey][kstr]["gramian_mean"]["gauss_fisher_ratio4"])
                           for a in ANIMALS
                           if kstr in per_animal[a]["curves"][strat][dkey]]
                tj_vals = [float(per_animal[a]["curves"][strat][dkey][kstr]["gramian_mean"]["trace_J"])
                           for a in ANIMALS
                           if kstr in per_animal[a]["curves"][strat][dkey]]
                byk[str(kstr)] = {
                    "E_REAL": _stat_summary(e_vals),
                    "E_REAL_2s": _stat_summary(e2_vals),
                    "g_L4": _stat_summary(g_vals),
                    "task_eff_rank4": _stat_summary(te_vals),
                    "local_fisher_cv": _stat_summary(cv_vals),
                    "gauss_fisher_ratio4": _stat_summary(gr_vals),
                    "trace_J": _stat_summary(tj_vals),
                }
            curve_stats[dkey] = byk

        # risk gain 8->16 and g_L4 gain 8->16 per d
        risk_gain = {}
        g_gain = {}
        for d in D_GRID:
            dkey = str(d)
            rg = [float(per_animal[a]["curves"][strat][dkey]["8"]["E_REAL"]
                        - per_animal[a]["curves"][strat][dkey]["16"]["E_REAL"])
                  for a in ANIMALS]
            gg = [float(per_animal[a]["curves"][strat][dkey]["8"]["gramian_mean"]["g_L4"]
                        - per_animal[a]["curves"][strat][dkey]["16"]["gramian_mean"]["g_L4"])
                  for a in ANIMALS]
            risk_gain[dkey] = _stat_summary(rg)
            g_gain[dkey] = _stat_summary(gg)

        # Spearman: 8->16 risk gain vs g_L4 gain across animal x d
        pairs_risk = []
        pairs_g = []
        if strat == "task_riccati_probe":
            for a in ANIMALS:
                for d in D_GRID:
                    dkey = str(d)
                    pairs_risk.append(float(
                        per_animal[a]["curves"][strat][dkey]["8"]["E_REAL"]
                        - per_animal[a]["curves"][strat][dkey]["16"]["E_REAL"]))
                    pairs_g.append(float(
                        per_animal[a]["curves"][strat][dkey]["8"]["gramian_mean"]["g_L4"]
                        - per_animal[a]["curves"][strat][dkey]["16"]["gramian_mean"]["g_L4"]))
            if len(pairs_risk) >= 3:
                rho, pval = spearmanr(pairs_risk, pairs_g)
                spearman = {"n": int(len(pairs_risk)),
                            "rho": float(rho), "p": float(pval)}
            else:
                spearman = {"n": int(len(pairs_risk)), "rho": None, "p": None}
        else:
            spearman = {"n": 0, "rho": None, "p": None,
                        "note": "computed for primary strategy only"}

        cohort[strat] = {
            "shift_rank_d8_vs_d4": _stat_summary(shift84),
            "shift_rank_d8_vs_d2": _stat_summary(shift82),
            "shift_rank_d4_vs_d2": _stat_summary(shift42),
            "shift_label": _shift_label(shift84),
            "shift_label_d8_vs_d2": _shift_label(shift82),
            "shift_label_d4_vs_d2": _shift_label(shift42),
            "interaction_8_16": _stat_summary(inter816),
            "interaction_16_32": {
                "animals": inter1632_animals,
                **_stat_summary(inter1632_vals),
            },
            "delta_E_d8_minus_d4_by_k": by_k_dict("delta_E_d8_minus_d4"),
            "delta_E_d8_minus_d2_by_k": by_k_dict("delta_E_d8_minus_d2"),
            "delta_E_d4_minus_d2_by_k": by_k_dict("delta_E_d4_minus_d2"),
            "delta_g_L4_d8_minus_d4_by_k": by_k_dict("delta_g_L4_d8_minus_d4"),
            "delta_task_eff_rank4_d8_minus_d4_by_k": by_k_dict("delta_task_eff_rank4_d8_minus_d4"),
            "delta_trace_J_d8_minus_d4_by_k": by_k_dict("delta_trace_J_d8_minus_d4"),
            "delta_local_fisher_cv_d8_minus_d4_by_k": by_k_dict("delta_local_fisher_cv_d8_minus_d4"),
            "full_E_REAL_d8_minus_d4": _stat_summary([
                per_animal[a]["shifts"][strat]["full_E_REAL_d8_minus_d4"]
                for a in ANIMALS]),
            "curve_stats_by_d_k": curve_stats,
            "risk_gain_8_16_by_d": risk_gain,
            "g_L4_gain_8_16_by_d": g_gain,
            "gramian_risk_gain_spearman": spearman,
        }

    primary = "task_riccati_probe"
    pstat = cohort[primary]["shift_rank_d8_vs_d4"]
    branch = cohort[primary]["shift_label"]
    branch_readout = {
        "branch": branch,
        "primary_strategy": primary,
        "shift_rank_d8_minus_d4": pstat,
        "onset_k_by_animal": {
            a: per_animal[a]["shifts"][primary]["onset_k"] for a in ANIMALS},
        "saturation_rank_by_animal": {
            a: per_animal[a]["shifts"][primary]["saturation_rank"] for a in ANIMALS},
        "secondary_branches": {strat: cohort[strat]["shift_label"]
                               for strat in ("random_nested", "loading_norm_desc")},
        "interaction_8_16": cohort[primary]["interaction_8_16"],
        "delta_E_d8_minus_d4_k16": cohort[primary]["delta_E_d8_minus_d4_by_k"]["16"],
        "delta_E_d8_minus_d4_k8": cohort[primary]["delta_E_d8_minus_d4_by_k"]["8"],
        "gramian_risk_gain_spearman": cohort[primary]["gramian_risk_gain_spearman"],
    }

    k_false = {}
    for a in ANIMALS:
        cell = cells[a]
        byd = {}
        for strat in STRATEGIES:
            rows = cell["results"][strat]
            total = len(rows)
            nfalse = int(sum(1 for r in rows if not bool(r["em_converged"])))
            byd[strat] = {"total": int(total), "converged_false": nfalse,
                          "by_d": {str(d): int(sum(
                              1 for r in rows if int(r["d"]) == d
                              and not bool(r["em_converged"])))
                              for d in D_GRID}}
        k_false[a] = byd

    return per_animal, cohort, branch, branch_readout, k_false


def build_score(cells: dict, proto: dict, proto_detail: dict,
                include_timing: bool = True) -> dict:
    per_animal, cohort, branch, branch_readout, k_false = _cohort_from_cells(
        cells, proto, proto_detail)
    all_gates_pass = bool(all(cells[a].get("all_gates_pass")
                              for a in ANIMALS))
    gates_summary = {
        a: {g: bool(cells[a]["gates"][g]["pass"])
            for g in sorted(cells[a]["gates"].keys())}
        for a in ANIMALS
    }
    score = {
        "schema": SCORE_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_detail["protocol_recalculated_sha256"],
        "protocol_path": PROTOCOL_PATH,
        "design_doc": proto["design_doc"],
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "animals": list(ANIMALS),
        "d_grid": list(D_GRID),
        "k_rule": "sorted(unique({8,16} + [32 if pool>=32] + [full_pool]))",
        "strategies": list(STRATEGIES),
        "cell_paths": {a: f"{CELL_DIR}/{a}_latent_dim_cell.json" for a in ANIMALS},
        "reference_artifacts": proto["reference_artifacts"],
        "per_animal": per_animal,
        "cohort": cohort,
        "primary_branch": branch,
        "branch_readout": branch_readout,
        "all_gates_pass": all_gates_pass,
        "gates_summary": gates_summary,
        "gate_names": {a: sorted(cells[a]["gates"].keys()) for a in ANIMALS},
        "converged_false_counts": k_false,
        "disclosures": proto["disclosures"],
        "non_goals": proto["non_goals"],
        "aggregate_seconds": 0.0,
    }
    if include_timing:
        score["aggregate_seconds"] = 0.0
    return score


def _load_cells_strict(proto: dict, art: dict) -> dict:
    _require(art["pass"], f"reference artifact SHA mismatch: {art['mismatches']}")
    cells = {}
    for animal in ANIMALS:
        path = _cell_path(animal)
        _require(path.exists(), f"missing cell {path}")
        cell = json.loads(path.read_text())
        _require(cell.get("protocol_sha256") == PROTOCOL_SHA256,
                 f"cell protocol SHA mismatch {animal}")
        _require(cell.get("protocol_recalculated_sha256") == PROTOCOL_SHA256,
                 f"cell recalced protocol SHA mismatch {animal}")
        _require(cell.get("animal") == animal, f"cell animal mismatch {animal}")
        _require(cell.get("schema") == CELL_SCHEMA, f"cell schema mismatch {animal}")
        _require(int(cell.get("n_units", -1)) > 0,
                 f"cell n_units invalid {animal}")
        cells[animal] = cell
    return cells


def run_aggregate() -> dict:
    t0 = time.time()
    proto, proto_detail = load_protocol()
    art = verify_reference_artifacts(proto)
    cells = _load_cells_strict(proto, art)
    score = build_score(cells, proto, proto_detail, include_timing=True)
    score["aggregate_seconds"] = float(time.time() - t0)
    out_path = contract.ROOT / SCORE_PATH
    _write_json(out_path, score)
    print(f"wrote {out_path.relative_to(contract.ROOT)} branch={score['primary_branch']} "
          f"all_gates_pass={score['all_gates_pass']}")
    p = score["cohort"]["task_riccati_probe"]["shift_rank_d8_vs_d4"]
    print("primary shift_rank_d8_minus_d4:", {
        k: p[k] for k in ("median", "mean", "n_positive", "n_negative",
                          "n_zero", "min", "max")})
    print("wilcoxon greater:", p["wilcoxon_greater"])
    for strat in STRATEGIES:
        st = score["cohort"][strat]["shift_rank_d8_vs_d4"]
        print(f"  {strat:20s} med={st['median']} mean={st['mean']:.4f} "
              f"pos={st['n_positive']} neg={st['n_negative']} "
              f"label={score['cohort'][strat]['shift_label']}")
    return score


def run_validate() -> dict:
    proto, proto_detail = load_protocol()
    art = verify_reference_artifacts(proto)
    cells = _load_cells_strict(proto, art)
    score_path = contract.ROOT / SCORE_PATH
    _require(score_path.exists(), f"missing score {SCORE_PATH}")
    score = json.loads(score_path.read_text())
    _require(score.get("protocol_sha256") == PROTOCOL_SHA256,
             "score protocol SHA mismatch")

    # Recompute per-animal curves from cells and compare stored per_animal curves
    agg_max_diff = 0.0
    curve_mismatches = []
    for animal in ANIMALS:
        re_curves = _animal_curves(cells[animal])
        d, m = _numeric_diff(re_curves, score["per_animal"][animal]["curves"],
                             path=f"per_animal.{animal}.curves")
        agg_max_diff = max(agg_max_diff, float(d))
        curve_mismatches.extend(m)

    # Recompute whole score from cells; compare all numeric/structural fields
    re_score = build_score(cells, proto, proto_detail, include_timing=False)
    stored_score = json.loads(json.dumps(score))
    for s in (re_score, stored_score):
        s.pop("created_utc", None)
        s.pop("aggregate_seconds", None)
    delta_max_diff, struct_mismatches = _numeric_diff(
        re_score, stored_score, path="score")
    branch_ok = bool(
        score["primary_branch"] == re_score["primary_branch"]
        and score["branch_readout"]["branch"] == re_score["branch_readout"]["branch"]
        and score["branch_readout"]["shift_rank_d8_minus_d4"]["median"]
        == re_score["branch_readout"]["shift_rank_d8_minus_d4"]["median"]
        and score["branch_readout"]["shift_rank_d8_minus_d4"]["n_positive"]
        == re_score["branch_readout"]["shift_rank_d8_minus_d4"]["n_positive"]
        and score["branch_readout"]["shift_rank_d8_minus_d4"]["n_negative"]
        == re_score["branch_readout"]["shift_rank_d8_minus_d4"]["n_negative"]
        and score["all_gates_pass"] == re_score["all_gates_pass"]
        and score["converged_false_counts"] == re_score["converged_false_counts"]
    )

    all_cells_protocol_sha = True
    all_gates_pass = True
    gate_names = {}
    for animal in ANIMALS:
        cell = cells[animal]
        all_cells_protocol_sha = bool(
            all_cells_protocol_sha
            and cell["protocol_sha256"] == PROTOCOL_SHA256
            and cell["protocol_recalculated_sha256"] == PROTOCOL_SHA256)
        gates_ok = bool(all(g["pass"] for g in cell["gates"].values()))
        all_gates_pass = bool(all_gates_pass and gates_ok)
        gate_names[animal] = sorted(cell["gates"].keys())

    repro_ok = bool(all(cells[a]["gates"]["G-REPRO"]["pass"] for a in ANIMALS))
    causal_ok = bool(all(cells[a]["gates"]["G-CAUSAL"]["pass"] for a in ANIMALS))
    nlb_ok = bool(all(cells[a]["gates"]["G-NLB"]["pass"] for a in ANIMALS))
    fin_ok = bool(all(cells[a]["gates"]["G-FIN"]["pass"] for a in ANIMALS))
    gram_ok = bool(all(cells[a]["gates"]["G-GRAM"]["pass"] for a in ANIMALS))
    pair_ok = bool(all(cells[a]["gates"]["G-PAIR"]["pass"] for a in ANIMALS))
    data_ok = bool(all(cells[a]["gates"]["G-DATA"]["pass"] for a in ANIMALS))
    reference_artifacts_ok = bool(
        art["pass"] and all(c["gates"]["G-DATA"]["pass"] for c in cells.values()))
    agg_ok = bool(agg_max_diff <= 1e-12 and len(curve_mismatches) == 0)
    delta_ok = bool(delta_max_diff <= 1e-12 and len(struct_mismatches) == 0)
    scored_ok = bool(score.get("scored") is False
                     and score.get("promotion") == "none"
                     and all(cells[a].get("scored") is False
                             and cells[a].get("promotion") == "none"
                             for a in ANIMALS))
    all_ok = bool(
        all_cells_protocol_sha and all_gates_pass and branch_ok
        and reference_artifacts_ok and repro_ok and causal_ok and nlb_ok
        and fin_ok and gram_ok and pair_ok and data_ok
        and agg_ok and delta_ok and scored_ok
    )
    validation = {
        "schema": VALIDATION_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_detail["protocol_recalculated_sha256"],
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "reference_artifacts": art,
        "checks": {
            "all_cells_protocol_sha": all_cells_protocol_sha,
            "all_gates_pass": all_gates_pass,
            "gate_names": gate_names,
            "aggregate_recompute_max_abs_diff": agg_max_diff,
            "aggregate_recompute_ok": agg_ok,
            "aggregate_recompute_mismatches": curve_mismatches,
            "score_recompute_max_abs_diff": delta_max_diff,
            "score_recompute_ok": delta_ok,
            "score_recompute_mismatches": struct_mismatches,
            "branch_readout_ok": branch_ok,
            "reference_artifacts_ok": reference_artifacts_ok,
            "repro_ok": repro_ok,
            "causal_ok": causal_ok,
            "nlb_ok": nlb_ok,
            "fin_ok": fin_ok,
            "gram_ok": gram_ok,
            "pair_ok": pair_ok,
            "data_ok": data_ok,
            "scored_ok": scored_ok,
            "all_pass": all_ok,
        },
        "aggregate_recompute_max_abs_diff": agg_max_diff,
        "delta_max_diff": delta_max_diff,
        "all_pass": all_ok,
        "primary_branch": score["primary_branch"],
    }
    out_path = contract.ROOT / VALIDATION_PATH
    _write_json(out_path, validation)
    print(f"wrote {out_path.relative_to(contract.ROOT)} all_pass={all_ok} "
          f"agg_max_diff={agg_max_diff} delta_max_diff={delta_max_diff}")
    return validation


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "animal-cell", "aggregate", "validate"])
    ap.add_argument("animal", nargs="?")
    args = ap.parse_args(argv)
    if args.cmd == "check":
        proto, info = load_protocol()
        art = verify_reference_artifacts(proto)
        print(json.dumps({"G-PROTO": info, "reference_artifacts": {
            "n_checked": art["n_checked"], "pass": art["pass"],
            "mismatches": art["mismatches"]}}, indent=1, sort_keys=True))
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
