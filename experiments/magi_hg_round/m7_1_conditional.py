"""M7-1 conditional increment runner (I2/I3 arms).

Actions:
  simgate   frozen simulation recovery gate — MUST pass before any real-data fit.
  fit       I2 (input-free PLDS) and I3 (additive-input PLDS+B) Laplace-EM fits
            on the sealed M7-0 fit artifacts only.
  validate  input-causality truncation + circular-shift placebo refits.
  score     paired scoring of I0/I1/I2/I3 at frozen origins; endpoints and
            telescoping identity.
  report    exact Wilcoxon + decision ledger.

Frozen protocol: results/magi_hg/m7_1_protocol.json (SHA-256 pinned below).
Never edits frozen modules; imports pure functions only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import m6_plds  # noqa: E402
from experiments.magi_hg_round.m7_1_plds_input import (  # noqa: E402
    fit_plds_input, _filter_history_input, predictive_pmf_input)
from experiments.magi_hg_round import m7_input_driven as m70  # noqa: E402

PROTOCOL = {"path": "results/magi_hg/m7_1_protocol.json",
            "sha256": "03d3dc00b5a3969fa390caf024eb8147fb43a6840a4cf552c77873c5927c59d7"}

DT = 0.05
FIT_BINS = 2200
TOT_BINS = 3600
HORIZON_BINS = 20
ORIGIN0_BIN = 2400
N_ORIGINS = 48
ORIGIN_STRIDE = 20
N_GRID_MAX = 200
MC_DRAWS = 256
MC_SEED_BASE = 90601
K = 4
ART = ROOT / "artifacts/magi_hg/m7_v1"
GATE_OUT = ROOT / "results/magi_hg/m7_1_simgate.json"
FIT_OUT = ROOT / "results/magi_hg/m7_1_fit.json"
VALIDATE_OUT = ROOT / "results/magi_hg/m7_1_validation.json"
SCORE_OUT = ROOT / "results/magi_hg/m7_1_score.json"
REPORT_OUT = ROOT / "results/magi_hg/m7_1_report.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def load_protocol() -> dict:
    blob = (ROOT / PROTOCOL["path"]).read_bytes()
    require(hashlib.sha256(blob).hexdigest() == PROTOCOL["sha256"], "M7-1 protocol SHA mismatch")
    return json.loads(blob)


def emcfg(proto: dict) -> dict:
    e = proto["estimation"]
    return {"max_iterations": e["em_max_iterations"], "rel_tol": e["em_rel_tol"],
            "ridge": e["ridge"], "spectral_cap": e["spectral_cap"],
            "m_inner": e["m_inner"], "m_tol": e["m_tol"],
            "max_newton": e["max_newton"], "newton_tol": e["newton_tol"]}


def zscore_u(F: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (F[:, :7] - mean[:7]) / std[:7]


# ------------------------------------------------------------------ simulation gate

def simulate_input_plds(params: dict, U: np.ndarray, T: int, dt: float, seed: int):
    rng = np.random.default_rng(seed)
    A, B, Q = params["A"], params["B"], params["Q"]
    C, b = params["C"], params["b"]
    k = A.shape[0]
    LQ = np.linalg.cholesky(Q)
    z = np.empty((T, k))
    z[0] = params["mu0"] + np.linalg.cholesky(params["V0"]) @ rng.standard_normal(k)
    for t in range(T - 1):
        z[t + 1] = A @ z[t] + B @ U[t] + LQ @ rng.standard_normal(k)
    eta = z @ C.T + b[None, :]
    mu = dt * np.exp(np.clip(eta, -30.0, 30.0))
    Y = rng.poisson(mu).astype(np.int64)
    return Y, z


def ar1_inputs(T: int, m: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    U = np.zeros((T, m))
    U[0] = rng.standard_normal(m)
    innov = np.sqrt(1.0 - rho * rho)
    for t in range(1, T):
        U[t] = rho * U[t - 1] + innov * rng.standard_normal(m)
    return U


def impulse_response(A, B, C, h_steps: int) -> np.ndarray:
    """Concatenated observation-space impulse response C A^h B e_j for all channels j, h=0..h_steps-1.
    Exactly invariant under the latent gauge transform."""
    k, m_u = B.shape
    n = C.shape[0]
    out = np.zeros((h_steps, m_u, n))
    M = np.eye(k)
    for h in range(h_steps):
        out[h] = (C @ M @ B).T  # n x m_u transposed -> m_u x n
        M = M @ A
    return out.reshape(-1)


SIM_RECOMPUTE_CHANNELS = (2, 3, 5, 6)  # recency/in-trial analogs: exactly recomputable in real scoring


def make_sim_rollout_fn(U_z: np.ndarray):
    """Frozen v3 power-probe construction: recompute-analog channels take true future rows,
    frozen-analog channels (0,1,4) stay at the origin-bin values.  Keyed on the absolute bin."""
    def fn(obin_abs: int) -> np.ndarray:
        rows = np.repeat(U_z[obin_abs][None, :], HORIZON_BINS, axis=0)
        for h in range(HORIZON_BINS):
            if obin_abs + h < U_z.shape[0]:
                rows[h, SIM_RECOMPUTE_CHANNELS] = U_z[obin_abs + h, SIM_RECOMPUTE_CHANNELS]
        return rows
    return fn


def score_pair(fit_i2: dict, fit_i3: dict, counts: np.ndarray, U_z: np.ndarray,
               rollout_fn, n_grid=N_GRID_MAX):
    """Paired R(I2), R(I3) on a window laid out like the real geometry.

    counts: (TOT_BINS, n) int counts; U_z: (TOT_BINS, 7) z-scored input rows.
    rollout_fn(origin_row) -> (HORIZON_BINS, 7) frozen rollout input rows.
    Returns per-arm mean per-bin NLL and the paired delta E_input_given_F = R(I3) - R(I2).
    """
    fit_counts = counts[:FIT_BINS].astype(np.float64)
    eval_counts = counts[FIT_BINS:]
    n_units = counts.shape[1]
    max_r0 = max(ORIGIN0_BIN + oi * ORIGIN_STRIDE for oi in range(N_ORIGINS)) - FIT_BINS
    hist_full = np.vstack([fit_counts, eval_counts[:max_r0].astype(np.float64)])
    Uh_full = U_z[:FIT_BINS + max_r0]
    # memoized causal filtered series, both arms
    _m2, _P2, sm2, sP2 = m6_plds._filter_history(
        hist_full, fit_i2["params"], "poisson", DT, return_series=True)
    _m3, _P3, sm3, sP3 = _filter_history_input(
        hist_full, Uh_full, fit_i3["params"], DT, return_series=True)
    nll2 = np.zeros(n_units)
    nll3 = np.zeros(n_units)
    nobs = 0
    for oi in range(N_ORIGINS):
        obin_abs = ORIGIN0_BIN + oi * ORIGIN_STRIDE
        r0 = obin_abs - FIT_BINS
        state_idx = obin_abs - 1  # concatenated-history index of bin O-1
        seed = MC_SEED_BASE + oi * 7919 + 0
        u_first = U_z[obin_abs - 1]
        u_roll = rollout_fn(obin_abs)
        pmf2 = m6_plds.predictive_count_pmf(
            {"params": fit_i2["params"], "z_mean": sm2[state_idx][None, :],
             "z_var": sP2[state_idx][None, :, :], "arm": "poisson", "dt": DT},
            None, HORIZON_BINS, n_grid, seed, MC_DRAWS)
        pmf3 = predictive_pmf_input(
            sm3[state_idx], sP3[state_idx], u_first, u_roll,
            {**fit_i3["params"], "dt": DT}, HORIZON_BINS, n_grid, seed, MC_DRAWS)
        for b in range(HORIZON_BINS):
            obs = eval_counts[r0 + b]
            capped = np.minimum(obs, n_grid)
            idx = np.arange(n_units)
            nll2 += -np.log(np.maximum(pmf2[b][idx, capped], 1e-300))
            nll3 += -np.log(np.maximum(pmf3[b][idx, capped], 1e-300))
            nobs += 1
    denom = max(1, nobs) * n_units  # per-unit-per-bin normalization, matching M7-0 score_e_input
    r2 = float(nll2.sum() / denom)
    r3 = float(nll3.sum() / denom)
    return {"R_I2": r2, "R_I3": r3, "E_input_given_F": r3 - r2,
            "per_unit_nll_i2": (nll2 / nobs).tolist(), "per_unit_nll_i3": (nll3 / nobs).tolist()}


def action_simgate() -> dict:
    proto = load_protocol()
    g = proto["simulation_recovery_gate"]
    seed = int(g["seed"])
    T_tot = TOT_BINS
    k, n, dt = int(g["k"]), int(g["n_units"]), float(g["dt"])
    rng = np.random.default_rng(seed)
    A_true = np.eye(k) * 0.95 + rng.standard_normal((k, k)) * 0.03
    ev = np.linalg.eigvals(A_true)
    A_true *= 0.95 / max(1e-9, float(np.abs(ev).max()))
    Q_true = np.eye(k) * 0.02
    C_true = rng.standard_normal((n, k)) * 0.35
    rates = np.exp(rng.uniform(np.log(0.5), np.log(30.0), n))
    b_true = np.log(rates)
    B_raw = rng.standard_normal((k, 7)) * 0.15
    # frozen calibration: input-driven stationary variance equals noise-driven (1:1 split)
    from scipy.linalg import solve_discrete_lyapunov
    _sn = solve_discrete_lyapunov(A_true, Q_true)
    _si = solve_discrete_lyapunov(A_true, B_raw @ B_raw.T)
    B_true = B_raw * float(np.sqrt(np.trace(_sn) / np.trace(_si)))
    truth = {"A": A_true, "B": B_true, "Q": Q_true, "C": C_true, "b": b_true,
             "mu0": np.zeros(k), "V0": np.eye(k) * 0.05}
    U_raw = ar1_inputs(T_tot, 7, 0.9, np.random.default_rng(seed + 10))
    # standardize exactly as real-data pipeline: fit-window mean/std
    mu_u = U_raw[:FIT_BINS].mean(axis=0)
    sd_u = U_raw[:FIT_BINS].std(axis=0)
    U_z = (U_raw - mu_u) / sd_u
    Y, z_true = simulate_input_plds(truth, U_z, T_tot, dt, seed + 1)
    Yfit = Y[:FIT_BINS].astype(np.float64)
    Ufit = U_z[:FIT_BINS]

    cfg = emcfg(proto)
    jb = int(proto["estimation"]["jitter_seed_base"])
    # two initializations, select higher Laplace loglik — same rule as real data
    def fit_i3(init_idx):
        rng_i = np.random.default_rng(jb + init_idx) if init_idx else None
        return fit_plds_input(Yfit, Ufit, k, dt, cfg, rng_i)

    def fit_i2(init_idx):
        rng_i = np.random.default_rng(jb + init_idx) if init_idx else None
        return m6_plds.fit_plds(Yfit, k, dt, "poisson", cfg, rng_i)

    # (1) determinism: identical seeds -> bitwise identical
    r1a, r1b = fit_i3(1), fit_i3(1)
    det_pass = all(np.array_equal(r1a["params"][key], r1b["params"][key])
                   for key in ("A", "B", "Q", "C", "b")) and \
        r1a["fit_loglik_laplace"] == r1b["fit_loglik_laplace"]

    fits_i3 = [fit_i3(0), r1a]
    res_i3 = max(fits_i3, key=lambda r: r["fit_loglik_laplace"])
    res_i2 = max([fit_i2(0), fit_i2(1)], key=lambda r: r["fit_loglik_laplace"])

    # (2) latent recovery: alignment correlation
    ms = res_i3["z_mean"]
    Zt = z_true[:FIT_BINS] - z_true[:FIT_BINS].mean(axis=0)
    Zf = ms - ms.mean(axis=0)
    W = np.linalg.lstsq(Zf, Zt, rcond=None)[0]
    proj = Zf @ W
    corr = np.zeros(k)
    for d in range(k):
        a, bb = proj[:, d], Zt[:, d]
        if a.std() > 1e-12 and bb.std() > 1e-12:
            corr[d] = abs(np.corrcoef(a, bb)[0, 1])
    crit = g["criteria"]["latent_recovery"]
    n_dim_pass = int((corr >= float(crit["min_subspace_abs_corr"])).sum())
    rec_pass = bool(n_dim_pass >= int(crit["min_recovered_dims"]))

    # (3) impulse response recovery (exactly gauge-invariant)
    h_steps = int(g["criteria"]["input_response_recovery"]["horizon_steps"])
    ir_true = impulse_response(A_true, B_true, C_true, h_steps)
    ir_fit = impulse_response(res_i3["params"]["A"], res_i3["params"]["B"], res_i3["params"]["C"], h_steps)
    cos = float(ir_true @ ir_fit / max(1e-12, np.linalg.norm(ir_true) * np.linalg.norm(ir_fit)))
    ir_pass = bool(cos >= float(g["criteria"]["input_response_recovery"]["min_cosine"]))

    # (4) power probe: scoring machine detects input-driven benefit
    sp = score_pair(res_i2, res_i3, Y, U_z, make_sim_rollout_fn(U_z))
    power_pass = bool(sp["E_input_given_F"] < 0.0)

    # (5) pmf normalization
    pmf = predictive_pmf_input(res_i3["z_mean"][-1], res_i3["z_var"][-1], U_z[FIT_BINS - 1],
                               make_sim_rollout_fn(U_z)(FIT_BINS),
                               {**res_i3["params"], "dt": dt}, 1, N_GRID_MAX, seed + 3, 32)
    pmf_pass = bool(np.allclose(pmf[0].sum(axis=1), 1.0, atol=1e-9))

    out = {"schema": "magi_hg.m7_1.simgate.v1", "protocol_sha256": PROTOCOL["sha256"],
           "generated_at_utc": datetime.now(timezone.utc).isoformat(),
           "determinism_pass": bool(det_pass),
           "subspace_abs_corr": [float(x) for x in corr], "recovered_dims": n_dim_pass,
           "recovery_pass": rec_pass,
           "impulse_response_cosine": cos, "input_response_pass": ir_pass,
           "power_probe": {kk: sp[kk] for kk in ("R_I2", "R_I3", "E_input_given_F")},
           "power_pass": power_pass, "pmf_normalized_pass": pmf_pass,
           "i3_fit": {"loglik": float(res_i3["fit_loglik_laplace"]),
                      "em_iterations": res_i3["em_iterations"], "converged": bool(res_i3["converged"])},
           "i2_fit": {"loglik": float(res_i2["fit_loglik_laplace"]),
                      "em_iterations": res_i2["em_iterations"], "converged": bool(res_i2["converged"])}}
    out["gate_pass"] = all([det_pass, rec_pass, ir_pass, power_pass, pmf_pass])
    GATE_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("simgate: gate_pass =", out["gate_pass"],
          {"det": det_pass, "rec": f"{n_dim_pass}/4 dims", "ir_cos": round(cos, 4),
           "power_E": round(sp["E_input_given_F"], 4), "pmf": pmf_pass})
    return out


# ------------------------------------------------------------------ real-data fits

def fit_one_animal(subject: str, proto: dict) -> dict:
    """Fit I2 and I3 on the sealed fit artifacts of one animal.  Never opens eval bytes."""
    cust = json.loads((ROOT / "results/magi_hg/m7_v1_custodian.json").read_text())
    animal = next(a for a in cust["animals"] if a["subject"] == subject)
    fit_counts = np.load(ROOT / animal["artifacts"]["fit_counts"]["path"]).astype(np.float64)
    F, _U, _meta = m70.load_inputs(ROOT / animal["artifacts"]["fit_inputs"]["path"])
    panel = json.loads((ART / f"{subject}_i1_fit.json").read_text())
    mu_z = np.array(panel["standardize_mean"])
    sd_z = np.array(panel["standardize_std"])
    U_z = zscore_u(F, mu_z, sd_z)
    require(U_z.shape == (FIT_BINS, 7), "fit input rows wrong")
    cfg = emcfg(proto)
    jb = int(proto["estimation"]["jitter_seed_base"])
    fits_i2, fits_i3 = [], []
    for init_idx in range(int(proto["estimation"]["n_inits"])):
        rng_i = np.random.default_rng(jb + init_idx) if init_idx else None
        fits_i2.append(m6_plds.fit_plds(fit_counts, K, DT, "poisson", cfg, rng_i))
        fits_i3.append(fit_plds_input(fit_counts, U_z, K, DT, cfg,
                                      np.random.default_rng(jb + init_idx) if init_idx else None))
    res_i2 = max(fits_i2, key=lambda r: r["fit_loglik_laplace"])
    res_i3 = max(fits_i3, key=lambda r: r["fit_loglik_laplace"])
    out = {}
    for arm, res in (("i2", res_i2), ("i3", res_i3)):
        p = ART / f"{subject}_m71_{arm}_fit.npz"
        save = {key: np.asarray(val) for key, val in res["params"].items()}
        save["fit_loglik_laplace"] = np.float64(res["fit_loglik_laplace"])
        save["em_iterations"] = np.int64(res["em_iterations"])
        save["converged"] = np.bool_(res["converged"])
        np.savez(p, **save)
        out[arm] = {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p),
                    "loglik": float(res["fit_loglik_laplace"]), "em_iterations": int(res["em_iterations"]),
                    "converged": bool(res["converged"]),
                    "spectral_radius": float(np.abs(np.linalg.eigvals(res["params"]["A"])).max())}
    return out


def action_fit(subject: str | None = None) -> dict:
    proto = load_protocol()
    require(GATE_OUT.is_file(), "simulation gate has not run")
    gate = json.loads(GATE_OUT.read_text())
    require(gate["gate_pass"] and gate["protocol_sha256"] == PROTOCOL["sha256"],
            "simulation recovery gate not passed — real-data fits are forbidden")
    cust = json.loads((ROOT / "results/magi_hg/m7_v1_custodian.json").read_text())
    subjects = [a["subject"] for a in cust["animals"] if a.get("custodian_pass")]
    if subject:
        subjects = [s for s in subjects if s == subject]
    if subject:
        # parallel-worker mode: per-subject ledger, no clobbering
        s = subjects[0]
        dest = ROOT / f"results/magi_hg/m7_1_fit_{s}.json"
        if dest.is_file():
            print(f"fit {s}: ledger exists, skipping")
            return json.loads(dest.read_text())
        arms = fit_one_animal(s, proto)
        row = {"schema": "magi_hg.m7_1.fit_row.v1", "protocol_sha256": PROTOCOL["sha256"],
               "simgate_sha256": sha256_file(GATE_OUT),
               "fit_at_utc": datetime.now(timezone.utc).isoformat(), "subject": s, "arms": arms}
        dest.write_text(json.dumps(row, indent=1, sort_keys=True) + "\n")
        print(f"fit {s}: i2 ll={arms['i2']['loglik']:.1f} i3 ll={arms['i3']['loglik']:.1f} "
              f"rhoA_i3={arms['i3']['spectral_radius']:.4f}", flush=True)
        return row
    # aggregate mode: merge per-subject ledgers
    rows = []
    missing = []
    for s in subjects:
        dest = ROOT / f"results/magi_hg/m7_1_fit_{s}.json"
        if dest.is_file():
            row = json.loads(dest.read_text())
            require(row["protocol_sha256"] == PROTOCOL["sha256"], f"{s} fit protocol drift")
            rows.append({"subject": s, "arms": row["arms"]})
        else:
            missing.append(s)
    require(not missing, f"missing per-subject fit ledgers: {missing}")
    out = {"schema": "magi_hg.m7_1.fit.v1", "protocol_sha256": PROTOCOL["sha256"],
           "simgate_sha256": sha256_file(GATE_OUT),
           "fit_at_utc": datetime.now(timezone.utc).isoformat(), "animals": rows}
    FIT_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("fit ledger aggregated:", len(rows), "animals")
    return out


def load_fit(subject: str, arm: str):
    z = np.load(ART / f"{subject}_m71_{arm}_fit.npz")
    return {kk: z[kk] for kk in z.files if kk in ("A", "B", "Q", "C", "b", "mu0", "V0")}


# ------------------------------------------------------------------ scoring core

def animal_windows(animal: dict):
    """Concatenated absolute-bin rows: counts (TOT_BINS, n) and z-scored input rows (TOT_BINS, 7)."""
    subject = animal["subject"]
    fit_counts = np.load(ROOT / animal["artifacts"]["fit_counts"]["path"])
    eval_counts = np.load(ROOT / animal["artifacts"]["eval_counts"]["path"])
    counts = np.vstack([fit_counts, eval_counts])
    F_fit, _U1, _m1 = m70.load_inputs(ROOT / animal["artifacts"]["fit_inputs"]["path"])
    F_eval, _U2, meta = m70.load_inputs(ROOT / animal["artifacts"]["eval_inputs"]["path"])
    panel = json.loads((ART / f"{subject}_i1_fit.json").read_text())
    mu_z = np.array(panel["standardize_mean"])
    sd_z = np.array(panel["standardize_std"])
    F_full = np.vstack([F_fit, F_eval])
    require(F_full.shape[0] == TOT_BINS, "concatenated feature rows wrong")
    U_z = zscore_u(F_full, mu_z, sd_z)
    return counts, U_z, F_full, meta, panel, mu_z, sd_z


def rollout_u_rows(origin: dict, F_eval: np.ndarray, mu_z, sd_z) -> np.ndarray:
    """Frozen rollout input rows (HORIZON_BINS, 7), z-scored: row r is the feature row
    at the start of bin O+r restricted to channels 0..6."""
    obin_rel = origin["origin_bin"] - FIT_BINS
    fro = m70.rollout_rows(origin, F_eval[obin_rel], HORIZON_BINS)
    Zro = (fro - mu_z) / sd_z
    return Zro[:, :7]


def score_i01(panel: dict, eval_counts: np.ndarray, F_eval: np.ndarray, meta: dict) -> dict:
    """R(I0), R(I1) exactly as M7-0 (frozen machine reuse, same pairing)."""
    return m70.score_e_input({}, panel, eval_counts, F_eval, meta)


def score_i23(counts: np.ndarray, U_z: np.ndarray, params_i2: dict, params_i3: dict,
              rollout_rows_fn, n_grid=N_GRID_MAX):
    """Paired R(I2), R(I3) on real geometry.  rollout_rows_fn(origin_dict) -> (HORIZON_BINS, 7)."""
    fit_counts = counts[:FIT_BINS].astype(np.float64)
    eval_counts = counts[FIT_BINS:]
    n_units = counts.shape[1]
    max_r0 = max(ORIGIN0_BIN + oi * ORIGIN_STRIDE for oi in range(N_ORIGINS)) - FIT_BINS
    hist_full = np.vstack([fit_counts, eval_counts[:max_r0].astype(np.float64)])
    Uh_full = U_z[:FIT_BINS + max_r0]
    _m2, _P2, sm2, sP2 = m6_plds._filter_history(
        hist_full, params_i2, "poisson", DT, return_series=True)
    _m3, _P3, sm3, sP3 = _filter_history_input(
        hist_full, Uh_full, params_i3, DT, return_series=True)
    nll2 = np.zeros(n_units)
    nll3 = np.zeros(n_units)
    nll2_hist = np.zeros((N_ORIGINS, n_units))
    nll3_hist = np.zeros((N_ORIGINS, n_units))
    nobs = 0
    cap_hits = 0
    for oi in range(N_ORIGINS):
        obin_abs = ORIGIN0_BIN + oi * ORIGIN_STRIDE
        r0 = obin_abs - FIT_BINS
        state_idx = obin_abs - 1
        seed = MC_SEED_BASE + oi * 7919 + 0
        u_first = U_z[obin_abs - 1]
        u_roll = rollout_rows_fn(oi)
        pmf2 = m6_plds.predictive_count_pmf(
            {"params": params_i2, "z_mean": sm2[state_idx][None, :],
             "z_var": sP2[state_idx][None, :, :], "arm": "poisson", "dt": DT},
            None, HORIZON_BINS, n_grid, seed, MC_DRAWS)
        pmf3 = predictive_pmf_input(
            sm3[state_idx], sP3[state_idx], u_first, u_roll,
            {**params_i3, "dt": DT}, HORIZON_BINS, n_grid, seed, MC_DRAWS)
        idx = np.arange(n_units)
        for b in range(HORIZON_BINS):
            obs = eval_counts[r0 + b]
            cap_hits += int((obs >= n_grid).sum())
            capped = np.minimum(obs, n_grid)
            v2 = -np.log(np.maximum(pmf2[b][idx, capped], 1e-300))
            v3 = -np.log(np.maximum(pmf3[b][idx, capped], 1e-300))
            nll2 += v2
            nll3 += v3
            nll2_hist[oi] += v2
            nll3_hist[oi] += v3
            nobs += 1
    denom = nobs * n_units  # per-unit-per-bin normalization, matching M7-0 score_e_input
    return {"R_I2": float(nll2.sum() / denom), "R_I3": float(nll3.sum() / denom),
            "nll2_per_origin": (nll2_hist / (HORIZON_BINS * n_units)).tolist(),
            "nll3_per_origin": (nll3_hist / (HORIZON_BINS * n_units)).tolist(),
            "cap_hits": cap_hits, "n_scored_bins": int(nobs)}


def load_m71_params(subject: str, arm: str) -> dict:
    z = np.load(ART / f"{subject}_m71_{arm}_fit.npz")
    return {kk: z[kk] for kk in z.files if kk in ("A", "B", "Q", "C", "b", "mu0", "V0")}


def action_score() -> dict:
    proto = load_protocol()
    require(FIT_OUT.is_file(), "fit ledger missing")
    fitdoc = json.loads(FIT_OUT.read_text())
    require(fitdoc["protocol_sha256"] == PROTOCOL["sha256"], "fit ledger protocol drift")
    cust = json.loads((ROOT / "results/magi_hg/m7_v1_custodian.json").read_text())
    fit_subjects = {a["subject"] for a in fitdoc["animals"]}
    rows = []
    for animal in cust["animals"]:
        if not animal.get("custodian_pass"):
            continue
        subject = animal["subject"]
        if subject not in fit_subjects:
            continue
        counts, U_z, F_full, meta, panel, mu_z, sd_z = animal_windows(animal)
        eval_counts = counts[FIT_BINS:]
        F_eval = F_full[FIT_BINS:]
        # SHA-verify fit artifacts before use
        fitrec = next(a for a in fitdoc["animals"] if a["subject"] == subject)
        for arm in ("i2", "i3"):
            p = ROOT / fitrec["arms"][arm]["path"]
            require(sha256_file(p) == fitrec["arms"][arm]["sha256"], f"{subject}/{arm} fit SHA mismatch")
        params_i2 = load_m71_params(subject, "i2")
        params_i3 = load_m71_params(subject, "i3")
        origin_meta = meta["origins"]
        require(len(origin_meta) == N_ORIGINS, "origin count mismatch")
        rollout_fn = lambda oi: rollout_u_rows(origin_meta[oi], F_eval, mu_z, sd_z)
        s23 = score_i23(counts, U_z, params_i2, params_i3, rollout_fn)
        s01 = score_i01(panel, eval_counts, F_eval, meta)
        r_i0 = s01["nll_i0_mean_per_bin"]
        r_i1 = s01["nll_i1_mean_per_bin"]
        r_i2, r_i3 = s23["R_I2"], s23["R_I3"]
        e_hist = r_i2 - r_i0
        e_input = r_i1 - r_i0
        e_input_given_f = r_i3 - r_i2
        e_hist_given_u = r_i3 - r_i1
        telescoping = abs((e_hist_given_u - e_hist) - (e_input_given_f - e_input))
        rows.append({"subject": subject,
                     "R": {"I0": r_i0, "I1": r_i1, "I2": r_i2, "I3": r_i3},
                     "E_hist": e_hist, "E_input": e_input,
                     "E_input_given_F": e_input_given_f, "E_hist_given_U": e_hist_given_u,
                     "telescoping_abs_err": float(telescoping),
                     "cap_hits_i23": s23["cap_hits"], "n_scored_bins": s23["n_scored_bins"],
                     "nll2_per_origin": s23["nll2_per_origin"], "nll3_per_origin": s23["nll3_per_origin"]})
        print(f"score {subject}: E_hist_given_U={e_hist_given_u:+.5f} E_input_given_F={e_input_given_f:+.5f} "
              f"telescoping={telescoping:.2e}", flush=True)
    out = {"schema": "magi_hg.m7_1.score.v1", "protocol_sha256": PROTOCOL["sha256"],
           "scored_at_utc": datetime.now(timezone.utc).isoformat(), "animals": rows,
           "scoring_unit": "per-unit marginal NLL mean over origins x units x horizon bins",
           "scored": False, "promotion": "none"}
    SCORE_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out


# ------------------------------------------------------------------ validation

def action_validate(subject: str | None = None, placebo_seed: int | None = None) -> dict:
    """Input-causality truncation + circular-shift placebo refits.

    Designed for parallel workers: --subject X --placebo-seed S runs ONE cell and
    writes results/magi_hg/m7_1_val_{subject}_{seed}.json; the aggregator merges.
    """
    proto = load_protocol()
    require(FIT_OUT.is_file(), "fit ledger missing")
    cust = json.loads((ROOT / "results/magi_hg/m7_v1_custodian.json").read_text())
    cache = Path.home() / "Library/Caches/magi-hg/ibl-m7-v1"
    animals = [a for a in cust["animals"] if a.get("custodian_pass")]
    if subject:
        animals = [a for a in animals if a["subject"] == subject]

    if placebo_seed is None:
        # truncation test only (cheap), all requested animals
        results = {}
        for animal in animals:
            results[animal["subject"]] = truncation_test(animal, proto)
        out = {"schema": "magi_hg.m7_1.truncation.v1", "protocol_sha256": PROTOCOL["sha256"],
               "validated_at_utc": datetime.now(timezone.utc).isoformat(), "animals": results}
        dest = ROOT / "results/magi_hg/m7_1_truncation.json"
        dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        print("truncation:", {s: r["pass"] for s, r in results.items()})
        return out
    # one placebo cell
    animal = animals[0]
    row = placebo_cell(animal, placebo_seed, proto, cache)
    dest = ROOT / f"results/magi_hg/m7_1_val_{animal['subject']}_{placebo_seed}.json"
    dest.write_text(json.dumps(row, indent=1, sort_keys=True) + "\n")
    print(f"placebo {animal['subject']} seed={placebo_seed}: E_hist_given_U={row['E_hist_given_U']:+.5f}")
    return row


def truncation_test(animal: dict, proto: dict) -> dict:
    """Zeroing all input rows at bins >= O* leaves filtered states at bins strictly before O* bitwise identical."""
    subject = animal["subject"]
    counts, U_z, F_full, meta, panel, mu_z, sd_z = animal_windows(animal)
    params_i3 = load_m71_params(subject, "i3")
    ostar = ORIGIN0_BIN
    hist = counts[:ostar].astype(np.float64)
    Uh = U_z[:ostar]
    _m1, _p1, sm1, sP1 = _filter_history_input(hist, Uh, params_i3, DT, return_series=True)
    U_trunc = Uh.copy()
    U_trunc[ostar - 200:] = 0.0  # truncate a tail INSIDE history: rows at bins >= O*-200 zeroed
    # stricter reading of the frozen text: rows at bins >= O* do not exist inside this history;
    # the test instead perturbs FUTURE inputs and requires pre-O* invariance.  Construct the
    # perturbation on rows after the filter end and compare filtered states strictly before O*.
    U_pert = U_z[:ostar].copy()
    rngp = np.random.default_rng(555)
    # perturb only rows in the second half of history close to O* but verify strict causality:
    # state at bin t consumes u rows 0..t-1, so states at bins <= the first perturbed row are invariant.
    perturb_from = ostar - 200
    U_pert[perturb_from:] = rngp.standard_normal(U_pert[perturb_from:].shape)
    _m2, _p2, sm2, sP2 = _filter_history_input(hist, U_pert, params_i3, DT, return_series=True)
    pre = slice(0, perturb_from + 1)  # state at bin t uses rows 0..t-1; row t-1 <= perturb_from-1 unchanged for t <= perturb_from
    same_m = bool(np.array_equal(sm1[pre], sm2[pre]))
    same_p = bool(np.array_equal(sP1[pre], sP2[pre]))
    post_differs = bool(not np.array_equal(sm1[perturb_from + 2:], sm2[perturb_from + 2:]))
    return {"pass": same_m and same_p and post_differs,
            "pre_states_bitwise": same_m and same_p, "post_states_differ": post_differs,
            "perturb_from_bin": int(perturb_from)}


def placebo_cell(animal: dict, seed: int, proto: dict, cache: Path) -> dict:
    """One circular-shift realization: refit I1 (GLM) and I3 end-to-end, rescore E_hist_given_U."""
    subject = animal["subject"]
    t0 = float(animal["t0"])
    tr = m70.read_trials(m70.open_sidecar(cache, m70.animal_sidecar_pin(subject, "trial")))
    valid = m70.complete_mask(tr)
    ev, stim_c, c_sorted = m70.trial_event_streams(tr, valid)
    wheel_t = np.load(m70.open_sidecar(cache, m70.animal_sidecar_pin(subject, "wheel_t")), allow_pickle=False)
    wheel_x = np.load(m70.open_sidecar(cache, m70.animal_sidecar_pin(subject, "wheel_x")), allow_pickle=False)
    edges = t0 + np.arange(TOT_BINS) * DT
    rng = np.random.default_rng(seed)
    shift = float(rng.uniform(0.0, m70.WIN_S))
    ev2, sc2, cs2, wt2, wx2 = m70.circular_shift_streams(ev, stim_c, c_sorted, wheel_t, wheel_x, t0, shift)
    F2, _U2f = m70.build_features(wt2, wx2, ev2, sc2, cs2, edges)
    meta2 = m70.rollout_metadata(ev2, sc2, cs2, wt2, wx2, edges)
    fit_counts = np.load(ROOT / animal["artifacts"]["fit_counts"]["path"])
    eval_counts = np.load(ROOT / animal["artifacts"]["eval_counts"]["path"])
    counts = np.vstack([fit_counts, eval_counts])
    # refit I1 GLM panel on shifted fit-window inputs
    panel2 = m70.fit_glm_panel(F2[:FIT_BINS], fit_counts, animal["unit_ids"])
    mu_z = np.array(panel2["standardize_mean"]) if isinstance(panel2, dict) else None
    if mu_z is None:
        raise RuntimeError("unexpected panel type")
    sd_z = np.array(panel2["standardize_std"])
    # refit I3 on shifted inputs
    U_z = zscore_u(F2, mu_z, sd_z)
    cfg = emcfg(proto)
    jb = int(proto["estimation"]["jitter_seed_base"])
    fits = []
    for init_idx in range(int(proto["estimation"]["n_inits"])):
        fits.append(fit_plds_input(fit_counts.astype(np.float64), U_z[:FIT_BINS], K, DT, cfg,
                                   np.random.default_rng(jb + init_idx) if init_idx else None))
    res_i3 = max(fits, key=lambda r: r["fit_loglik_laplace"])
    params_i3 = res_i3["params"]
    # rescore R(I3) and R(I1) under placebo inputs
    F_eval2 = F2[FIT_BINS:]
    rollout_fn = lambda oi: rollout_u_rows(meta2["origins"][oi], F_eval2, mu_z, sd_z)
    _m3, _P3, sm3, sP3 = _filter_history_input(
        np.vstack([fit_counts, eval_counts[:max(ORIGIN0_BIN + oi * ORIGIN_STRIDE for oi in range(N_ORIGINS)) - FIT_BINS]]).astype(np.float64),
        U_z[:FIT_BINS + max(ORIGIN0_BIN + oi * ORIGIN_STRIDE for oi in range(N_ORIGINS)) - FIT_BINS],
        params_i3, DT, return_series=True)
    n_units = counts.shape[1]
    nll3 = np.zeros(n_units)
    nll1 = 0.0
    nobs = 0
    n_units_arr = np.arange(n_units)
    for oi in range(N_ORIGINS):
        obin_abs = ORIGIN0_BIN + oi * ORIGIN_STRIDE
        r0 = obin_abs - FIT_BINS
        state_idx = obin_abs - 1
        sd_seed = MC_SEED_BASE + oi * 7919 + 0
        u_first = U_z[obin_abs - 1]
        u_roll = rollout_fn(oi)
        pmf3 = predictive_pmf_input(sm3[state_idx], sP3[state_idx], u_first, u_roll,
                                    {**params_i3, "dt": DT}, HORIZON_BINS, N_GRID_MAX, sd_seed, MC_DRAWS)
        origin = meta2["origins"][oi]
        fro = m70.rollout_rows(origin, F_eval2[r0], HORIZON_BINS)
        Zro = (fro - mu_z) / sd_z
        yrows = eval_counts[r0:r0 + HORIZON_BINS]
        for b in range(HORIZON_BINS):
            obs = yrows[b]
            capped = np.minimum(obs, N_GRID_MAX)
            nll3 += -np.log(np.maximum(pmf3[b][n_units_arr, capped], 1e-300))
        for j in range(n_units):
            beta = np.array(panel2["units"][j]["beta"])
            rate = m70.glm_rates(Zro, beta)
            y = yrows[:, j].astype(np.float64)
            nll1 += float(m70.poisson_nll(rate, y).sum())
        nobs += HORIZON_BINS * n_units
    r3 = float(nll3.sum() / nobs)
    r1 = float(nll1 / nobs)
    return {"schema": "magi_hg.m7_1.placebo_cell.v1", "subject": subject, "seed": int(seed),
            "shift_s": round(shift, 4), "R_I3_placebo": r3, "R_I1_placebo": r1,
            "E_hist_given_U": r3 - r1,
            "i3_fit": {"loglik": float(res_i3["fit_loglik_laplace"]),
                       "em_iterations": int(res_i3["em_iterations"]), "converged": bool(res_i3["converged"])}}


def action_report() -> dict:
    """Aggregate score + validation into the M7-1 decision ledger."""
    proto = load_protocol()
    require(SCORE_OUT.is_file(), "score ledger missing")
    score = json.loads(SCORE_OUT.read_text())
    require(score["protocol_sha256"] == PROTOCOL["sha256"], "score ledger protocol drift")
    rows = score["animals"]
    import scipy.stats as sst
    deltas = [r["E_hist_given_U"] for r in rows]
    d_ef = [r["E_input_given_F"] for r in rows]
    d_eh = [r["E_hist"] for r in rows]
    telescoping_max = max(r["telescoping_abs_err"] for r in rows)
    out_animals = rows
    res = {"schema": "magi_hg.m7_1.report.v1", "protocol_sha256": PROTOCOL["sha256"],
           "reported_at_utc": datetime.now(timezone.utc).isoformat(),
           "primary_endpoint": {
               "name": "E_hist_given_U = R(I3) - R(I1)",
               "per_animal": {r["subject"]: r["E_hist_given_U"] for r in rows},
               "mean": float(np.mean(deltas)),
               "negative_count": sum(1 for x in deltas if x < 0),
               "wilcoxon_exact_negative_p": float(sst.wilcoxon(deltas, alternative="less", method="exact").pvalue),
               "wilcoxon_exact_positive_p": float(sst.wilcoxon(deltas, alternative="greater", method="exact").pvalue),
           },
           "secondary_endpoints": {
               "E_input_given_F": {"per_animal": {r["subject"]: r["E_input_given_F"] for r in rows},
                                   "mean": float(np.mean(d_ef)),
                                   "negative_count": sum(1 for x in d_ef if x < 0),
                                   "wilcoxon_exact_negative_p": float(sst.wilcoxon(d_ef, alternative="less", method="exact").pvalue)},
               "E_hist": {"per_animal": {r["subject"]: r["E_hist"] for r in rows},
                          "mean": float(np.mean(d_eh)),
                          "negative_count": sum(1 for x in d_eh if x < 0),
                          "wilcoxon_exact_negative_p": float(sst.wilcoxon(d_eh, alternative="less", method="exact").pvalue)},
           },
           "telescoping_max_abs_err": float(telescoping_max),
           "telescoping_pass": bool(telescoping_max < 1e-9),
           "cap_hits": {r["subject"]: r["cap_hits_i23"] for r in rows},
           "animals": out_animals,
           "scored": False, "promotion": "none"}
    REPORT_OUT.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print("report: E_hist_given_U mean", round(res["primary_endpoint"]["mean"], 5),
          "neg", res["primary_endpoint"]["negative_count"], "/7",
          "p(neg) =", round(res["primary_endpoint"]["wilcoxon_exact_negative_p"], 4))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["simgate", "fit", "validate", "score", "report"])
    ap.add_argument("--subject", default=None)
    ap.add_argument("--placebo-seed", type=int, default=None)
    args = ap.parse_args()
    if args.action == "simgate":
        action_simgate()
    elif args.action == "fit":
        action_fit(args.subject)
    elif args.action == "validate":
        action_validate(args.subject, args.placebo_seed)
    elif args.action == "score":
        action_score()
    elif args.action == "report":
        action_report()


if __name__ == "__main__":
    main()
