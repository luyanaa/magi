"""Z-P0-C4 freeze script: v3 pseudo-ML evidence + colored-residual protocol + runner SHA pin.

Usage:
    # Full deterministic pipeline (recompute fit from frozen store, write evidence, freeze protocol):
    .venv/bin/python scripts/magi_hg_z_c4_freeze_protocol.py

    # Recompute evidence only:
    .venv/bin/python scripts/magi_hg_z_c4_freeze_protocol.py --fit-only

    # Freeze protocol from externally supplied fit values (JSON file; no hardcoded rho/alpha/W):
    .venv/bin/python scripts/magi_hg_z_c4_freeze_protocol.py --fit-input path/to/fit.json

    # Recompute fit and verify it agrees with an external fit JSON before freezing:
    .venv/bin/python scripts/magi_hg_z_c4_freeze_protocol.py --fit-input path/to/fit.json --verify-fit

The external fit JSON may be an evidence file produced by this script (keys
``slices.<slice>.rho/alpha/c4_2_W/c4_2_rho_modes``) or a minimal JSON with the
same keys (``W`` / ``rho_modes`` aliases accepted).

Fit device v3 (pre-registration section 3 revision 3, stationary-variance
parameterisation):
- innovations from C3-2 config (T5-VB x raw r_d1*I, k=38) over t in [0,420),
  scored on t in [120,420); no mean profiling (mean is part of colored structure);
- composite-noise covariance Sigma = sigma^2 * [alpha*R(rho) + (1-alpha)*I]
  with per-channel profiled sigma^2 = qf/T;
- panel pseudo-log-likelihood summed over 22 fish x 38 channels;
- grid rho, alpha in {0.05,...,0.95};
- GOF diagnostics (empirical ACF crude/mean-centered, model-implied ACF lags 1-8);
- C4-2: N1 from uncentered innovations (no mean subtraction, preserving mean
  structure as in v3), top-4 symmetrized eigenvectors as W (rows unit norm,
  deterministic sign), per-mode rho_j closed-form lag-1 moment match, and
  q_u_from_q_b enforcing total colored stationary variance n_anc * q_b.

Protocol generation reads all numeric fitted values from the fit JSON/result
(never hardcoded), computes protocol bytes, writes the JSON, prints its
SHA-256 to stdout, and updates ``PROTOCOL_SHA256`` in the C4 runner.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.linalg import solve_triangular

from experiments.magi_hg_round import z_param_store as zstore
from experiments.magi_hg_round import z_robust_t5_model as rt5m

SLICE_KEYS = ("primary_b180_m16", "sensitivity_b120_m16")
T_FIT0, T_FIT1 = 120, 420
LAGS = 8
GRID = [round(0.05 * i, 2) for i in range(1, 20)]
DEFAULT_STORE = ROOT / "results/magi_hg/z_p0_c2_param_store_v1"
DEFAULT_C3_PROTOCOL = ROOT / "results/magi_hg/z_p0_c3_unified_prob_v1_protocol.json"
DEFAULT_C3_RESULTS = ROOT / "results/magi_hg/z_p0_c3_unified_prob_v1_results.json"
DEFAULT_EVIDENCE = ROOT / "results/magi_hg/z_p0_c4_innov_acf_evidence_v1.json"
DEFAULT_PROTOCOL = ROOT / "results/magi_hg/z_p0_c4_colored_residual_v1_protocol.json"
DEFAULT_RUNNER = ROOT / "experiments/magi_hg_round/z_p0_c4_colored_residual.py"


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except Exception:
        return str(Path(path).resolve())


def _sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(Path(path).read_bytes())


def _canonical_list_sha(obj) -> str:
    text = json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return _sha_bytes(text.encode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Innovation extraction (frozen C3-2 config)
# ---------------------------------------------------------------------------


def _fish_innovations(
    bundle: dict,
    c3_protocol: dict,
    skey: str,
) -> np.ndarray:
    arrays = bundle["arrays"]
    g = lambda k: arrays[f"fit__{skey}__{k}"]
    name = str(bundle["meta"]["name"])
    obs = g("obs_anc_spon")
    a_m, q_m, c_all = g("a_c2"), g("q_c2_opt"), g("c_all_anc")
    n_anc = obs.shape[1]
    r_d1 = float(arrays[f"scalar__{skey}__r_d1"])
    r_use = r_d1 * np.eye(n_anc, dtype=np.float64)
    p5 = c3_protocol["pinned_inputs"]["t5_params_pinned"][name][skey]
    rc = c3_protocol["model"]["robust_params"]
    f = rt5m.run_t5_vb_filter(
        obs[:T_FIT1], a_m, q_m, c_all, r_use,
        a0=float(p5["a0_t5"]), nu_obs=float(p5["nu_t5"]),
        vb_max_iter=int(rc["vb_max_iter"]), vb_tol=float(rc["vb_tol"]),
    )
    m = f["m"]
    return np.asarray(
        [obs[t] - c_all @ (a_m @ m[t - 1]) for t in range(T_FIT0, T_FIT1)],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# 2. Pseudo-ML v3 (stationary variance, no mean profiling, profiled sigma^2)
# ---------------------------------------------------------------------------


def _ar1_corr(t_len: int, rho: float) -> np.ndarray:
    i = np.arange(t_len)
    return np.power(float(rho), np.abs(i[:, None] - i[None, :]))


def _composite_corr(t_len: int, rho: float, alpha: float) -> np.ndarray:
    c = float(alpha) * _ar1_corr(t_len, rho) + (1.0 - float(alpha)) * np.eye(t_len, dtype=np.float64)
    return 0.5 * (c + c.T)


def _panel_loglik_v3(innov_list: list[np.ndarray], rho: float, alpha: float) -> float:
    """Panel pseudo log-likelihood v3: Sigma = sigma_c^2 [alpha R(rho) + (1-alpha) I]."""
    total_nll = 0.0
    by_len: dict[int, list[np.ndarray]] = {}
    for e in innov_list:
        by_len.setdefault(int(e.shape[0]), []).append(e)
    for t_len, arrs in by_len.items():
        c_mat = _composite_corr(t_len, rho, alpha)
        l_chol = np.linalg.cholesky(c_mat)
        logdet_c = 2.0 * float(np.sum(np.log(np.diag(l_chol))))
        e_big = np.concatenate(arrs, axis=1)  # (T, n_fish*ch)
        w = solve_triangular(l_chol, e_big, lower=True, check_finite=False)
        qf = np.sum(w * w, axis=0)
        s2 = np.maximum(qf / float(t_len), 1e-300)
        nll = (
            0.5 * float(t_len) * math.log(2.0 * math.pi)
            + 0.5 * float(t_len) * np.log(s2)
            + 0.5 * logdet_c
            + 0.5 * float(t_len)
        )
        total_nll += float(np.sum(nll))
    return -total_nll


def _fit_action_gof(innov_list: list[np.ndarray], rho: float, alpha: float) -> dict:
    lags = list(range(1, LAGS + 1))
    raw_per_fish = []
    cen_per_fish = []
    for e in innov_list:
        t_len, ch = e.shape
        v0 = np.maximum((e * e).mean(axis=0), 1e-300)
        raw = np.asarray([
            float(np.mean([np.mean(e[:-lag, c] * e[lag:, c]) / v0[c] for c in range(ch)]))
            for lag in lags
        ])
        xc = e - e.mean(axis=0, keepdims=True)
        vc = np.maximum((xc * xc).mean(axis=0), 1e-300)
        cen = np.asarray([
            float(np.mean([np.mean(xc[:-lag, c] * xc[lag:, c]) / vc[c] for c in range(ch)]))
            for lag in lags
        ])
        raw_per_fish.append(raw)
        cen_per_fish.append(cen)
    emp_raw = np.mean(np.stack(raw_per_fish, axis=0), axis=0)
    emp_cen = np.mean(np.stack(cen_per_fish, axis=0), axis=0)
    model_acf = np.asarray([float(alpha) * (float(rho) ** lag) for lag in lags])
    return {
        "empirical_acf_crude": [round(float(x), 4) for x in emp_raw],
        "empirical_acf_mean_centered": [round(float(x), 4) for x in emp_cen],
        "model_implied_acf": [round(float(x), 4) for x in model_acf],
        "acf_panel_mean": [float(x) for x in emp_cen],
        "acf_panel_mean_crude": [float(x) for x in emp_raw],
        "acf_mean_centered_lags1_8": [float(x) for x in emp_cen],
        "acf_crude_lags1_8": [float(x) for x in emp_raw],
        "model_acf_lags1_8": [float(x) for x in model_acf],
        "model_acf": [float(x) for x in model_acf],
        "fit_residual_l2": float(np.sqrt(np.sum((emp_cen - model_acf) ** 2))),
        "acf_residual_l2_centered": float(np.sqrt(np.sum((emp_cen - model_acf) ** 2))),
        "acf_target_shape_mismatch_note": (
            "AR(1) composite-noise ACF is shape-constrained; residual reported as evidence, not a failure"
        ),
        "per_fish_acf": {
            str(i + 1): {
                "crude_lags1_8": [float(x) for x in raw_per_fish[i]],
                "mean_centered_lags1_8": [float(x) for x in cen_per_fish[i]],
                "acf1_crude": float(raw_per_fish[i][0]),
                "acf1_mean_centered": float(cen_per_fish[i][0]),
            }
            for i in range(len(innov_list))
        },
    }


def _fit_c4_2(innov_list: list[np.ndarray]) -> dict:
    """C4-2 W/N1/mode rho fit per pre-registration section 5 (v3: no mean subtraction)."""
    n_fish = len(innov_list)
    t_len, n_anc = innov_list[0].shape
    n1_list = []
    z_list = []
    for e in innov_list:
        rms = np.sqrt(np.maximum((e * e).mean(axis=0), 1e-300))
        z = e / rms[None, :]  # no mean subtraction: preserve mean structure (v3 alignment)
        z_list.append(z)
        c0 = (z[1:].T @ z[1:]) / float(t_len - 1)
        c1 = (z[:-1].T @ z[1:]) / float(max(t_len - 2, 1))
        d = np.sqrt(np.maximum(np.diag(c0), 1e-18))
        n1_list.append(c1 / np.outer(d, d))
    n1 = np.mean(np.stack(n1_list, axis=0), axis=0)
    n1_sym = 0.5 * (n1 + n1.T)
    evals, evecs = np.linalg.eigh(n1_sym)
    order = np.argsort(evals)[::-1]
    top_idx = order[:4]
    W = evecs[:, top_idx].T.copy()  # (4, n_anc) rows = loadings
    # deterministic sign: largest-|component| positive
    for j in range(W.shape[0]):
        jmax = int(np.argmax(np.abs(W[j])))
        if W[j, jmax] < 0.0:
            W[j] = -W[j]
    row_norm = np.sqrt(np.sum(W * W, axis=1))
    W = W / np.maximum(row_norm, 1e-18)[:, None]
    row_norm_sq = np.sum(W * W, axis=1)
    rhos_raw = []
    rhos = []
    for j in range(W.shape[0]):
        nums = 0.0
        dens = 0.0
        for z in z_list:
            p = z @ W[j]
            nums += float(np.mean(p[:-1] * p[1:]))
            dens += float(np.mean(p * p))
        r_raw = nums / max(dens, 1e-300)
        rhos_raw.append(float(r_raw))
        rhos.append(float(np.clip(r_raw, 0.05, 0.95)))
    rank = W.shape[0]
    q_u_from_q_b = [float(n_anc) / float(rank) / float(v) for v in row_norm_sq]
    top6 = [float(evals[i]) for i in order[:6]]
    off = n1.copy()
    np.fill_diagonal(off, 0.0)
    return {
        "n1": [[float(x) for x in row] for row in n1],
        "n1_sym": [[float(x) for x in row] for row in n1_sym],
        "n1_top_eigs": top6,
        "n1_offdiag_mean": float(off.mean()),
        "n1_offdiag_entry_mean": float(off.sum() / float(n_anc * (n_anc - 1))) if n_anc > 1 else 0.0,
        "c4_2_W": [[float(x) for x in row] for row in W],
        "W_sha256": _canonical_list_sha([[float(x) for x in row] for row in W]),
        "c4_2_rho_modes": rhos,
        "c4_2_rho_modes_raw": rhos_raw,
        "c4_2_q_u_from_q_b": q_u_from_q_b,
        "n1_standardization": "per-fish per-channel divide by uncentered RMS sqrt(mean(e^2)); no mean subtraction; C0 denom T-1, C1 denom T-2; N1=C1/outer(sqrt(diag C0),sqrt(diag C0)); mean over fish then symmetrized",
        "c4_2_mode_rho_rule": "closed-form panel lag-1 moment match of projected uncentered standardized innovations z@W_j, clipped to [0.05,0.95]",
        "c4_2_q_u_rule": "q_u_from_q_b_j = n_anc / (rank * ||W_j||^2); q_u_j = q_b * q_u_from_q_b_j (stationary variance); total colored stationary variance equals n_anc * q_b",
    }


def run_fit(store_dir: Path, c3_protocol: dict, c3_protocol_path: Path) -> dict:
    """Recompute innovations per slice and fit v3 pseudo-ML + C4-2 W/N1/modes."""
    fish_names = list(c3_protocol["fish"])
    innov_by_slice: dict[str, list[np.ndarray]] = {sk: [] for sk in SLICE_KEYS}
    for f_idx in range(len(fish_names)):
        bundle = zstore.load_fish_bundle(store_dir, f_idx, verify=True)
        for skey in SLICE_KEYS:
            innov_by_slice[skey].append(_fish_innovations(bundle, c3_protocol, skey))
        print(f"[c4-fit] innovations {f_idx + 1}/{len(fish_names)}", flush=True)
        del bundle

    evidence = {
        "schema": "magi_hg_z_p0_c4_innov_acf_evidence/v1",
        "fit_method": "pseudo_ml_v3_stationary_variance_no_mean_profile_profiled_sigma2",
        "fit_device_description": (
            "v3 (preregistration section 3 revision 3): innovations e in [120,420) from C3-2 "
            "config; no mean profiling (mean is part of colored structure); composite covariance "
            "Sigma = sigma_c^2 * [alpha*R(rho) + (1-alpha)*I] with per-channel profiled "
            "sigma_c^2 = qf/T; panel pseudo log-likelihood summed over 22 fish x 38 channels on "
            "grid rho,alpha in {0.05..0.95 step 0.05}."
        ),
        "fit_window_s": [T_FIT0, T_FIT1],
        "n_fish": len(fish_names),
        "fish": fish_names,
        "grid": {"rho": GRID, "alpha": GRID},
        "slices": {},
    }
    for skey in SLICE_KEYS:
        innov_list = innov_by_slice[skey]
        best = None
        ll_grid = {}
        for rho in GRID:
            for alpha in GRID:
                ll = _panel_loglik_v3(innov_list, rho, alpha)
                ll_grid[f"{rho:.2f},{alpha:.2f}"] = float(ll)
                if best is None or ll > best[0]:
                    best = (ll, float(rho), float(alpha))
        if best is None:
            raise RuntimeError("empty fit grid")
        ll_best, rho_best, alpha_best = best
        gof = _fit_action_gof(innov_list, rho_best, alpha_best)
        c42 = _fit_c4_2(innov_list)
        slice_out = {
            "rho": rho_best,
            "alpha": alpha_best,
            "fit_ll": float(ll_best),
            "ll_grid": ll_grid,
        }
        slice_out.update(gof)
        slice_out.update(c42)
        evidence["slices"][skey] = slice_out
        print(
            f"[c4-fit] {skey}: rho={rho_best:.2f} alpha={alpha_best:.2f} ll={ll_best:.1f} "
            f"modes_rho={[round(r, 3) for r in c42['c4_2_rho_modes']]}",
            flush=True,
        )
    return evidence


# ---------------------------------------------------------------------------
# 3. Fit input extraction / verification
# ---------------------------------------------------------------------------


def _extract_fit_values(fit_json: dict) -> dict[str, dict]:
    """Normalise external fit JSON into per-slice raw numeric values."""
    slices_src = fit_json.get("slices", fit_json)
    out: dict[str, dict] = {}
    for skey in SLICE_KEYS:
        if skey not in slices_src:
            raise ValueError(f"fit input missing slice {skey!r}")
        src = slices_src[skey]
        rho = src.get("rho", src.get("rho_global"))
        alpha = src.get("alpha", src.get("alpha_global"))
        if rho is None or alpha is None:
            raise ValueError(f"fit input slice {skey!r} missing rho/alpha")
        W = src.get("c4_2_W", src.get("W"))
        if W is None:
            raise ValueError(f"fit input slice {skey!r} missing c4_2_W/W")
        rho_modes = src.get("c4_2_rho_modes", src.get("rho_modes"))
        if rho_modes is None:
            raise ValueError(f"fit input slice {skey!r} missing c4_2_rho_modes/rho_modes")
        out[skey] = {
            "rho": float(rho),
            "alpha": float(alpha),
            "W": np.asarray(W, dtype=np.float64),
            "rho_modes": np.asarray(rho_modes, dtype=np.float64).reshape(-1),
            "q_u_from_q_b_in": src.get("c4_2_q_u_from_q_b", src.get("q_u_from_q_b")),
        }
    return out


def _verify_fit_consistency(external: dict[str, dict], recomputed_evidence: dict) -> None:
    recomputed = _extract_fit_values(recomputed_evidence)
    for skey in SLICE_KEYS:
        ext = external[skey]
        rec = recomputed[skey]
        if abs(ext["rho"] - rec["rho"]) > 1e-12 or abs(ext["alpha"] - rec["alpha"]) > 1e-12:
            raise ValueError(
                f"fit mismatch {skey}: rho/alpha ext=({ext['rho']},{ext['alpha']}) "
                f"rec=({rec['rho']},{rec['alpha']})"
            )
        if ext["W"].shape != rec["W"].shape:
            raise ValueError(f"fit mismatch {skey}: W shape {ext['W'].shape} vs {rec['W'].shape}")
        if ext["W"].shape == rec["W"].shape:
            row_errs = []
            for j in range(ext["W"].shape[0]):
                e1 = float(np.max(np.abs(ext["W"][j] - rec["W"][j])))
                e2 = float(np.max(np.abs(ext["W"][j] + rec["W"][j])))
                row_errs.append(min(e1, e2))
            w_err = max(row_errs) if row_errs else 0.0
        else:
            w_err = float("inf")
        if w_err > 1e-6:
            raise ValueError(f"fit mismatch {skey}: W max_abs_err={w_err:.3e}")
        m_err = float(np.max(np.abs(ext["rho_modes"] - rec["rho_modes"])))
        if m_err > 1e-6:
            raise ValueError(f"fit mismatch {skey}: rho_modes max_abs_err={m_err:.3e}")
    print("[c4-fit] external fit input agrees with recomputed fit", flush=True)


# ---------------------------------------------------------------------------
# 4. Protocol construction
# ---------------------------------------------------------------------------


def _normalize_W(W: np.ndarray, n_anc: int) -> np.ndarray:
    if W.ndim != 2 or W.shape[1] != n_anc:
        raise ValueError(f"W must have shape (rank, {n_anc}), got {W.shape}")
    if W.shape[0] < 1:
        raise ValueError("W rank must be >= 1")
    if np.any(~np.isfinite(W)):
        raise ValueError("W contains non-finite values")
    row_sq = np.sum(W * W, axis=1)
    if np.any(row_sq <= 0.0):
        raise ValueError("W has a zero row")
    if np.max(np.abs(row_sq - 1.0)) > 1e-9:
        W = W / np.sqrt(row_sq)[:, None]
    return W


def _build_protocol(
    fitted: dict[str, dict],
    c3_protocol: dict,
    c3_protocol_path: Path,
    c3_results_path: Path,
    store_dir: Path,
    evidence_path: Path,
    evidence_sha: str,
    fit_input_sha: str | None,
    protocol_path: Path | None = None,
) -> dict:
    n_anc = int(c3_protocol["panel"]["anchor_count"])
    c3_proto_sha = _sha_file(c3_protocol_path)
    c3_results_sha = _sha_file(c3_results_path)
    manifest_raw = (store_dir / "manifest.json").read_bytes()
    manifest_sha = _sha_bytes(manifest_raw)
    c3_pin = c3_protocol["pinned_inputs"]
    if manifest_sha != c3_pin["param_store"]["manifest_sha256"]:
        raise ValueError("live param store manifest differs from frozen C3 protocol pin")
    per_fish = {}
    manifest = json.loads(manifest_raw.decode("utf-8"))
    fish_names = list(manifest["fish"])
    for idx_str, entry in manifest["bundles"].items():
        bundle_path = store_dir / entry["file"]
        per_fish[fish_names[int(idx_str)]] = _sha_file(bundle_path)
    if per_fish != c3_pin["param_store"]["per_fish_bundle_sha256"]:
        raise ValueError("live per-fish bundle hashes differ from frozen C3 protocol pin")

    colored_residual = {}
    lowrank_shared = {}
    for skey in SLICE_KEYS:
        vals = fitted[skey]
        rho = float(vals["rho"])
        alpha = float(vals["alpha"])
        if not (0.0 < rho < 1.0):
            raise ValueError(f"rho out of (0,1) for {skey}: {rho}")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha out of (0,1) for {skey}: {alpha}")
        W = _normalize_W(np.asarray(vals["W"], dtype=np.float64), n_anc)
        rho_modes = np.asarray(vals["rho_modes"], dtype=np.float64).reshape(-1)
        if rho_modes.shape[0] != W.shape[0]:
            raise ValueError(f"rho_modes length {rho_modes.shape[0]} != rank {W.shape[0]}")
        if np.any(~np.isfinite(rho_modes)) or np.any(np.abs(rho_modes) >= 1.0):
            raise ValueError(f"invalid rho_modes for {skey}: {rho_modes}")
        row_sq = np.sum(W * W, axis=1)
        q_u_from_q_b = [float(n_anc) / float(W.shape[0]) / float(v) for v in row_sq]
        if vals.get("q_u_from_q_b_in") is not None:
            given = np.asarray(vals["q_u_from_q_b_in"], dtype=np.float64).reshape(-1)
            if given.shape != (W.shape[0],) or float(np.max(np.abs(given - np.asarray(q_u_from_q_b)))) > 1e-6:
                raise ValueError(f"q_u_from_q_b input inconsistent for {skey}")
        w_sha = _canonical_list_sha([[float(x) for x in row] for row in W])
        colored_residual[skey] = {
            "rho": rho,
            "alpha": alpha,
            "q_b_rule": "q_b = alpha * r_d1 (stationary variance; exact-marginal split adjusts <= few ulps of q_b)",
            "r_w_rule": "r_w = r_d1 - q_b ((1-alpha)*r_d1 up to ulp; exact q_b + r_w == r_d1 enforced)",
            "process_noise_rule": "q_eta = q_b * (1 - rho**2)",
            "init_variance_rule": "b_0 ~ N(0, q_b)",
            "marginal_constraint": "q_b + r_w == r_d1",
        }
        lowrank_shared[skey] = {
            "rank": int(W.shape[0]),
            "W": [[float(x) for x in row] for row in W],
            "W_sha256": w_sha,
            "rho_modes": [float(x) for x in rho_modes],
            "q_u_from_q_b": q_u_from_q_b,
            "q_u_rule": (
                "q_u_j = q_b * q_u_from_q_b_j (stationary variance); "
                "sum_j ||W_j||^2 q_u_j = n_anc * q_b (total colored stationary variance matches C4-1)"
            ),
            "process_noise_rule": "q_u_proc_j = q_u_j * (1 - rho_modes_j**2)",
            "init_variance_rule": "u_0 ~ N(0, diag(q_u))",
            "W_normalization": "rows unit L2 norm; deterministic largest-|component| positive sign in fit",
        }

    arms = {
        "C4-0": {
            "model_family": "baseline_c3_2",
            "inference": "t5_vb",
            "r_source": "raw_r_d1",
            "c3_reference_arm": "C3-2",
            "description": "baseline anchor: calls C3-2 code path verbatim (H0 bitwise invariant), R=r_d1*I",
        },
        "C4-1": {
            "model_family": "colored_channel_independent",
            "inference": "t5_vb",
            "r_source": "marginal_split_r_w_plus_q_b",
            "description": "channel-independent stationary-variance AR(1) colored residual, T5-VB augmented filter",
        },
        "C4-2": {
            "model_family": "lowrank_shared",
            "inference": "t5_vb",
            "r_source": "marginal_split_r_w_plus_q_u",
            "rank": 4,
            "description": "low-rank shared latent memory u in R^4 (frozen W/rho_modes, shared alpha share), T5-VB augmented filter",
        },
        "C4-3": {
            "model_family": "colored_channel_independent",
            "inference": "gaussian_kalman",
            "r_source": "marginal_split_r_w_plus_q_b",
            "description": "channel-independent stationary-variance AR(1) colored residual, exact Gaussian Kalman filter",
        },
    }
    arm_order = ["C4-0", "C4-1", "C4-2", "C4-3"]
    model_c3 = c3_protocol["model"]
    model = {
        "k_grid": list(model_c3["k_grid"]),
        "eval_guardrails_k": list(model_c3["eval_guardrails_k"]),
        "robust_params": dict(model_c3["robust_params"]),
        "generation": dict(model_c3["generation"]),
        "probabilistic": dict(model_c3["probabilistic"]),
        "t5": dict(model_c3.get("t5", {})),
        "colored_residual": colored_residual,
        "lowrank_shared": lowrank_shared,
        "colored_state_scope": "anchored channels only; probe channels have no colored state and keep y=H z + v, v~N(0,r_d1)",
    }
    if "s3_c" in model_c3:
        model["s3_c"] = model_c3["s3_c"]

    pinned_inputs = {
        "param_store": {
            "path": _rel(store_dir) + "/",
            "manifest_sha256": manifest_sha,
            "c2_protocol_sha256": c3_pin["param_store"].get("c2_protocol_sha256"),
            "bitvalidation_verdict": c3_pin["param_store"].get("bitvalidation_verdict"),
            "per_fish_bundle_sha256": per_fish,
        },
        "c3_protocol": {"path": _rel(c3_protocol_path), "sha256": c3_proto_sha},
        "c3_results": {"path": _rel(c3_results_path), "sha256": c3_results_sha},
        "innov_acf_evidence": {"path": _rel(evidence_path), "sha256": evidence_sha},
        "t5_params_pinned": c3_protocol["pinned_inputs"]["t5_params_pinned"],
    }
    if "t5_results_path" in c3_pin:
        pinned_inputs["t5_results"] = {
            "path": c3_pin["t5_results_path"],
            "sha256": c3_pin["t5_results_sha256"],
        }
    if fit_input_sha is not None:
        pinned_inputs["fit_input_sha256"] = fit_input_sha

    protocol = {
        "schema": "magi_hg.z_p0_c4_colored_residual.protocol.v1",
        "lane": "z_p0_c4_colored_residual",
        "scope": (
            "Preregistered Wave-4+ experiment on 22 Borealis v1.1 fish testing whether "
            "low-dof observation-side colored residual (stationary-variance AR(1), fixed marginal "
            "variance) independently contributes to whitening, multi-step risk and generation "
            "fidelity on the frozen C3-2 base; 4 arms x 2 slices x k grid, zero-refit."
        ),
        "blind_6": False,
        "nl3": False,
        "promotion": "none",
        "scored": False,
        "retrospective": True,
        "prospective_specificity": None,
        "parents": {
            "z_p0_c3_unified_prob_protocol": {"path": _rel(c3_protocol_path), "sha256": c3_proto_sha},
            "z_p0_c3_unified_prob_results": {"path": _rel(c3_results_path), "sha256": c3_results_sha},
            "c3_param_store_manifest": {"path": _rel(store_dir / "manifest.json"), "sha256": manifest_sha},
            "z_p0_c4_innov_acf_evidence": {"path": _rel(evidence_path), "sha256": evidence_sha},
        },
        "data": dict(c3_protocol.get("data", {})),
        "fish": list(c3_protocol["fish"]),
        "panel": c3_protocol["panel"],
        "clock": c3_protocol["clock"],
        "slices": c3_protocol["slices"],
        "arms": arms,
        "arm_order": arm_order,
        "model": model,
        "identifiability": {
            "colored_parameterisation": "stationary-variance q_b (q_b=alpha*r_d1); q_eta=q_b*(1-rho^2); init b_0~N(0,q_b)",
            "marginal_variance_constraint": "q_b + r_w == r_d1 (bitwise assertion in runner)",
            "t5_scale_layers": c3_protocol.get("identifiability", {}).get("scale_layers", []),
            "probe_policy": "colored state absent from probe observation equation; probe path covariance uses z edge block",
        },
        "pinned_inputs": pinned_inputs,
        "evaluation": {
            "no_p_values": False,
            "no_promotion": True,
            "execution_context": "single_process_sequential",
            "h0_invariant": "C4-0 must bitwise reproduce frozen C3-2 archive per-fish/slice/k C3 metrics (max_abs_err==0.0); deviation blocks downstream contrasts",
            "generation_metrics_k": 38,
            "new_metrics": [
                "preq_nll",
                "innov_acf1",
                "innov_acf3",
                "innov_acf6",
                "innov_xcov1_off",
                "innov_xcov1_off_top4_eigs",
            ],
            "realrisk_diff": "online_r_real(k=24) - online_r_real(k=38) per fish/slice/arm, derived in analysis assembly",
            "preq_nll_definition": "mean over spontaneous t in [420,600) of 0.5*(logdet(2*pi*s_pre*S_base) + e' (s_pre*S_base)^-1 e); T5 arms s_pre from s_hat_pre artifact, Gaussian s_pre=1",
            "innov_acf_definition": "mean-centered standardized spontaneous innovations; per-channel lag 1/3/6 ACF averaged over channels",
            "innov_xcov1_definition": "N1 normalized lag-1 cross-covariance of mean-centered standardized spontaneous innovations; innov_xcov1_off = strict off-diagonal mean; top4 eigs of symmetrized N1",
            "marginal_constraint_assertion": "q_b + r_w == r_d1 exact in float64",
            "probe_path_covariance": "path_cov_init_block receives z edge block p[:d,:d]; low-rank u process noise excluded from probe path covariance",
        },
        "artifacts": {
            "protocol": _rel(protocol_path if protocol_path is not None else DEFAULT_PROTOCOL),
            "evidence": _rel(evidence_path),
            "results": "results/magi_hg/z_p0_c4_colored_residual_v1_results.json",
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    return protocol


def _write_protocol(protocol: dict, protocol_path: Path, runner_path: Path) -> str:
    text = json.dumps(protocol, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    protocol_path.write_text(text, encoding="utf-8")
    new_sha = _sha_bytes(text.encode("utf-8"))
    runner_src = runner_path.read_text(encoding="utf-8")
    new_src, n_sub = re.subn(
        r'PROTOCOL_SHA256 = (?:"[0-9a-f]{64}"|"__PENDING_FREEZE__")',
        f'PROTOCOL_SHA256 = "{new_sha}"',
        runner_src,
        count=1,
    )
    if n_sub != 1:
        raise ValueError(f"PROTOCOL_SHA256 substitution count {n_sub} != 1 in {runner_path}")
    runner_path.write_text(new_src, encoding="utf-8")
    return new_sha


def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE)
    ap.add_argument("--c3-protocol", type=Path, default=DEFAULT_C3_PROTOCOL)
    ap.add_argument("--c3-results", type=Path, default=DEFAULT_C3_RESULTS)
    ap.add_argument("--evidence-out", type=Path, default=DEFAULT_EVIDENCE)
    ap.add_argument("--protocol-out", type=Path, default=DEFAULT_PROTOCOL)
    ap.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    ap.add_argument("--fit-input", type=Path, default=None, help="external JSON with fitted rho/alpha/W/rho_modes")
    ap.add_argument("--fit-only", action="store_true", help="recompute fit and write evidence JSON, do not freeze protocol")
    ap.add_argument("--verify-fit", action="store_true", help="with --fit-input: recompute fit and verify consistency before freezing")
    ap.add_argument("--freeze-only", action="store_true", help="use --fit-input (or existing evidence file) without recomputing fit")
    args = ap.parse_args()

    store = Path(args.store)
    c3_protocol_path = Path(args.c3_protocol)
    c3_results_path = Path(args.c3_results)
    evidence_out = Path(args.evidence_out)
    protocol_out = Path(args.protocol_out)
    runner = Path(args.runner)
    c3_protocol = _load_json(c3_protocol_path)

    fit_input_sha = None

    if args.fit_only:
        recomputed = run_fit(store, c3_protocol, c3_protocol_path)
        fitted = _extract_fit_values(recomputed)
        evidence_out.write_text(json.dumps(recomputed, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        for skey in SLICE_KEYS:
            print(f"[c4-freeze] fitted {skey}: rho={fitted[skey]['rho']} alpha={fitted[skey]['alpha']}")
        print(f"[c4-freeze] evidence archived: {evidence_out}")
        return

    if args.fit_input is not None or args.freeze_only:
        if args.fit_input is not None:
            fit_input_path = Path(args.fit_input)
            fit_json = _load_json(fit_input_path)
            fit_input_sha = _sha_file(fit_input_path)
            fitted = _extract_fit_values(fit_json)
            if args.verify_fit:
                recomputed = run_fit(store, c3_protocol, c3_protocol_path)
                _verify_fit_consistency(fitted, recomputed)
                evidence_payload = recomputed
            else:
                evidence_payload = fit_json
            if fit_input_path.resolve() != evidence_out.resolve():
                evidence_out.write_text(
                    json.dumps(evidence_payload, indent=1, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            evidence_sha = _sha_file(evidence_out)
        else:
            if not evidence_out.exists():
                raise SystemExit("--freeze-only without --fit-input requires an existing evidence JSON")
            evidence_sha = _sha_file(evidence_out)
            fitted = _extract_fit_values(_load_json(evidence_out))
    else:
        # Default deterministic pipeline: recompute fit from the frozen store, write evidence, freeze protocol.
        recomputed = run_fit(store, c3_protocol, c3_protocol_path)
        fitted = _extract_fit_values(recomputed)
        evidence_out.write_text(json.dumps(recomputed, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        evidence_sha = _sha_file(evidence_out)

    if evidence_sha is None:
        raise SystemExit("evidence JSON missing")
    protocol = _build_protocol(
        fitted, c3_protocol, c3_protocol_path, c3_results_path, store, evidence_out,
        evidence_sha, fit_input_sha, protocol_path=protocol_out,
    )
    new_sha = _write_protocol(protocol, protocol_out, runner)
    for skey in SLICE_KEYS:
        print(f"[c4-freeze] {skey}: rho={fitted[skey]['rho']} alpha={fitted[skey]['alpha']}")
    print(f"protocol sha256: {new_sha}")
    print("runner PROTOCOL_SHA256 updated")


if __name__ == "__main__":
    main()
