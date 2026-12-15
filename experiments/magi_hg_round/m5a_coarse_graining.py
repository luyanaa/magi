"""MAGI-HG M5-A observation coarse-graining x dynamics complexity runner.

Pre-registration discipline: this module carries ``PROTOCOL_SHA256``; the
freeze script writes the protocol JSON first and patches the pin here.  The
``run`` action refuses to execute when the protocol file or its SHA do not
match, when the results archive already exists, or when any pinned parent
artifact fails verification.  scored=false, promotion=none.

Pipeline per animal (six M3-short-replication engineering-pass mice):
  1. intake: replay spike times offline/ledger-pinned per frozen split rows;
  2. bin: exact half-open counts per resolution in {100,250,500,1000} ms with
     bitwise conservation against the finest resolution block sums;
  3. observe: regional mean rates (20-unit pooling, spikes/s/unit) z-scored
     with fit-phase mean/std, fixed-chart observed-state interface;
  4. fit: C0 linear, C1 switch_mean/switch_cov (K=2 main, K=3 sensitivity),
     C2 smooth nonlinear — NL1 frozen hyperparameters verbatim, fit phase
     [0,110) window-local seconds only;
  5. evaluate: physical 1 s ahead prediction MSE at integer-second origins
     120..167, paired per window per origin; matrix-power propagation for C0,
     frozen-seed MC mean propagation (32 draws) for switching/nonlinear arms;
     evaluation targets always the native (uninjected) trace;
  6. noise-matched control arm C0_noise_matched per the frozen Poisson
     variance-equalizing injection rule (seed base 20261601).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryFile

import numpy as np

from . import launch_contract as contract
from . import m0_ibl as m0, m0_ibl_ranges as ranges, m0_ibl_sources as src
from . import m1_ibl_temporal as temporal, m2_ibl_v3_replay as replay
from . import m3_ibl_launch as launch
from . import nl1_models as arms

PROTOCOL_PATH = "results/magi_hg/m5a_coarse_graining_v1_protocol.json"
RESULTS_PATH = "results/magi_hg/m5a_coarse_graining_v1_results.json"
PROTOCOL_SHA256 = "deaf20fae8ffd4b0a1392b11ce69710c795ef7f17d3d667e6b5f575c035d74ae"

RESOLUTIONS_MS = (100, 250, 500, 1000)
FINEST_MS = 100
REFERENCE_GRID_MS = 50
STEPS_PER_RESOLUTION = {r: 1000 // r for r in RESOLUTIONS_MS}
FIT_END_S = 110
EVAL_ORIGINS_S = list(range(120, 168))
MC_DRAWS = 32
SEED_NOISE_BASE = 20261601
SEED_MC_BASE = 20261602
EM_CFG = {
    "max_iterations": 100,
    "relative_loglik_tolerance": 1e-7,
    "initial_transition_pseudocount": 1.0,
    "mean_offset_ridge": 0.001,
    "regression_ridge": 0.001,
    "regime_covariance_shrinkage_to_linear": 0.08,
    "covariance_eigenvalue_floor": 1e-6,
}


def _require(test, reason):
    if not test:
        raise src.IntakeError(reason)


def _load_pinned_protocol() -> dict:
    raw = (contract.ROOT / PROTOCOL_PATH).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == PROTOCOL_SHA256,
             "M5-A protocol SHA-256 differs from the runner pin")
    return json.loads(raw)


def _pinned_parent(rel: str, sha: str):
    raw = (contract.ROOT / rel).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == sha, f"Pinned parent {rel} SHA mismatch")
    return json.loads(raw) if rel.endswith(".json") else {"path": rel, "sha256_verified": True}


def verify_parents(protocol: dict) -> dict:
    return {key: _pinned_parent(entry["path"], entry["sha256"])
            for key, entry in protocol["parents"].items()}


# ---------------------------------------------------------------- intake ----

def load_phases(row: dict, cfg: dict, base: dict, cache: Path) -> tuple[list[dict], dict]:
    """Replay spike times offline-pinned for one animal split row (m3 score_mouse machinery)."""
    caps = cfg["transport"]
    target, meta = row["selected"], row["footer"]
    client = src.PublicSources(cache, base["sources"]["bucket"],
                               {**base["budget"], "max_http_gets": caps.get("max_http_gets_per_target", 64),
                                "max_total_bytes": target["projected_bytes"] + (1 << 20),
                                "http_timeout_s": cfg.get("runtime", {}).get("socket_timeout_s", 30)})
    offline = src.PublicSources(cache, base["sources"]["bucket"],
                                {"max_http_gets": 0, "max_total_bytes": 0, "http_timeout_s": 1})
    files = replay._sidecar_files(row, offline)
    fs = m0._sample_rate(files["ap_meta"].read_text(encoding="utf-8"))
    knots = np.load(files["sync"], allow_pickle=False)
    asset = src.Asset(**row["asset"])
    gate = base["clock_gate"]
    followup = {"row_groups_per_window": target["row_groups_per_window"],
                "sorted_projected_bytes": target["projected_bytes"],
                "max_sorted_projected_bytes": caps["max_projected_bytes_per_target"]}
    policy = {"max_sorted_range_bytes": caps["max_sort_logical_object_bytes"],
              "max_footer_bytes": caps["max_footer_bytes"]}
    with TemporaryFile(dir=cache) as spool:
        view = ranges.SpikeProjection(client, asset, spool, policy, meta["sha256"], meta["upper_bytes"])
        groups = temporal._plan_groups(view, row["selected"]["windows_s_half_open"], followup)
        expected = replay._check_ranges(view, meta, groups, target, caps, asset)
        replay._fetch_ranges(view, client, expected, asset)
        loaded = replay._load_events(view, groups)
    phases = []
    for window, g in zip(target["windows_s_half_open"], groups, strict=True):
        t, _, c, ap = replay._clip_phase(loaded, g, window, gate, fs, knots, row["ap_anchor_span_s"])
        phases.append({"span": window, "times": t, "clusters": c, "ap": ap})
    return phases, {"ranges": client.ledger, "GETs": client.request_count, "bytes": client.bytes_received}


# ------------------------------------------------------------- binning -----

def bin_panel(times: np.ndarray, clusters: np.ndarray, panel_flat: list[int],
              span: list[int], bin_ms: int) -> np.ndarray:
    """Exact half-open per-unit counts (n_bins, 40) on the absolute-time grid."""
    start, end = int(span[0]), int(span[1])
    edges = launch._phase_edges(start, end, bin_ms)
    ids = np.asarray(panel_flat, dtype=np.int64)
    return launch._unit_counts(times, clusters, ids, edges)


def check_conservation(ref_counts: np.ndarray, counts: np.ndarray, ratio: int) -> None:
    """Bitwise block-sum conservation of a resolution grid against the reference grid."""
    n_bins, n_units = counts.shape
    _require(ref_counts.shape[0] == n_bins * ratio, "Reference grid does not nest the resolution grid exactly")
    reduced = ref_counts.reshape(n_bins, ratio, n_units).sum(axis=1)
    _require(np.array_equal(reduced, counts), "Per-unit count conservation violated")


# ------------------------------------------------------------- dynamics ----

def regional_rates(counts: np.ndarray, bin_ms: int) -> np.ndarray:
    dt = bin_ms / 1000.0
    return counts.reshape(len(counts), 2, 20).mean(axis=2) / dt


def zscore(rates: np.ndarray, fit_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = rates[:fit_bins].mean(axis=0)
    scale = rates[:fit_bins].std(axis=0)
    _require(bool(np.all(scale > 0.0)), "A regional rate is constant over fit")
    return (rates - center) / scale, center, scale


def fit_families(z_fit: np.ndarray) -> dict:
    linear = arms.fit_linear(z_fit, ridge=0.001, qfloor=1e-6)
    fitted = {"C0": {"family": "linear", "linear": linear}}
    for family, key in (("switch_mean", "C1_mean"), ("switch_cov", "C1_cov")):
        for k in (2, 3):
            try:
                model = arms.fit_switching(family, z_fit, k, linear, EM_CFG)
                fitted[f"{key}_K{k}"] = {"family": family, "K": k, "model": model}
            except Exception as exc:
                fitted[f"{key}_K{k}"] = {"family": family, "K": k, "void": True,
                                         "void_reason": f"fit failure: {type(exc).__name__}"}
    try:
        model = arms.fit_smooth_nonlinear(z_fit, linear, rank=2, ridge=0.001, qfloor=1e-6)
        fitted["C2"] = {"family": "smooth_nonlinear", "model": model}
    except Exception as exc:
        fitted["C2"] = {"family": "smooth_nonlinear", "void": True,
                        "void_reason": f"fit failure: {type(exc).__name__}"}
    return fitted


def mse_linear(linear: dict, z: np.ndarray, origins: np.ndarray, steps: int) -> np.ndarray:
    """Exact matrix-power multi-step predictive-mean MSE."""
    A, b = linear["A"], linear["b"]
    Apow = np.linalg.matrix_power(A, steps)
    geo = sum((np.linalg.matrix_power(A, i) for i in range(steps)), start=np.zeros_like(A))
    mse = []
    for t0 in origins:
        mean = Apow @ z[t0] + geo @ b
        mse.append(float(np.mean((mean - z[t0 + steps]) ** 2)))
    return np.asarray(mse)


def mse_mc(model, z: np.ndarray, origins: np.ndarray, steps: int, seed_seq: list[int]) -> np.ndarray:
    """Frozen-seed MC mean propagation (32 draws/origin) under the causal regime posterior."""
    _, beta, _ = arms.forward_filter(model, z)
    mse = []
    d = z.shape[1]
    for t0 in origins:
        rng = np.random.default_rng([*seed_seq, int(t0)])
        probs = np.broadcast_to(beta[t0], (MC_DRAWS, model.K)).copy()
        x0 = np.broadcast_to(z[t0], (MC_DRAWS, d)).copy()
        paths, _ = arms.rollout(model, x0, probs, steps, rng)
        mean = paths[:, -1, :].mean(axis=0)
        mse.append(float(np.mean((mean - z[t0 + steps]) ** 2)))
    return np.asarray(mse)


# ---------------------------------------------------------- evaluation -----

def evaluate_window(counts_by_res: dict, animal_idx: int, window_idx: int) -> dict:
    """Full fit + evaluation for one animal window across all resolutions."""
    out = {"resolutions": {}}
    for res in RESOLUTIONS_MS:
        counts = counts_by_res[res]
        fit_bins = int(round(FIT_END_S * 1000 / res))
        rates = regional_rates(counts, res)
        z, center, scale = zscore(rates, fit_bins)
        steps = STEPS_PER_RESOLUTION[res]
        origins = np.asarray([int(round(o * 1000 / res)) for o in EVAL_ORIGINS_S], dtype=np.int64)
        _require(int(origins[-1]) + steps < len(z), "Evaluation origins exceed the trace")
        fitted = fit_families(z[:fit_bins])
        rows = {"z_center": center.tolist(), "z_scale": scale.tolist(), "steps": steps, "arms": {},
                "linear_fit": {"spectral_norm_before_cap": float(fitted["C0"]["linear"]["spectral_norm_before_cap"]),
                               "spectral_capped": bool(fitted["C0"]["linear"]["spectral_capped"])}}

        try:
            mse_c0 = mse_linear(fitted["C0"]["linear"], z, origins, steps)
            _require(bool(np.isfinite(mse_c0).all()), "nonfinite mse")
            rows["arms"]["C0"] = {"mse_per_origin": mse_c0.tolist(), "mse_mean": float(mse_c0.mean())}
        except Exception as exc:
            rows["arms"]["C0"] = {"void": True, "void_reason": f"evaluation failure: {type(exc).__name__}"}

        # noise-matched control: inject noise into coarse observations to match
        # the finest-resolution Poisson level; targets remain native.
        if res > FINEST_MS:
            lam = rates[:fit_bins].mean(axis=0)  # spikes/s/unit fit-phase mean per region
            v_fine = lam / (20 * FINEST_MS / 1000.0)
            v_coarse = lam / (20 * res / 1000.0)
            v_inj = np.maximum(v_fine - v_coarse, 0.0)
            rng = np.random.default_rng([SEED_NOISE_BASE, animal_idx, window_idx, res])
            noise = rng.standard_normal(rates.shape) * np.sqrt(v_inj)
            z_nm, _, _ = zscore(rates + noise, fit_bins)
            lin_nm = arms.fit_linear(z_nm[:fit_bins], ridge=0.001, qfloor=1e-6)
            try:
                mse_nm = mse_linear(lin_nm, z_nm, origins, steps)
                _require(bool(np.isfinite(mse_nm).all()), "nonfinite mse")
                rows["arms"]["C0_noise_matched"] = {"mse_per_origin": mse_nm.tolist(),
                                                    "mse_mean": float(mse_nm.mean())}
            except Exception as exc:
                rows["arms"]["C0_noise_matched"] = {"void": True,
                                                    "void_reason": f"evaluation failure: {type(exc).__name__}"}

        for key, entry in fitted.items():
            if entry["family"] == "linear":
                continue
            if entry.get("void"):
                rows["arms"][key] = {"void": True, "void_reason": entry["void_reason"], "K": entry.get("K")}
                continue
            if "model" in entry and not entry["model"].converged:
                rows["arms"][key] = {"void": True,
                                     "void_reason": f"EM/fit nonconvergence after {entry['model'].iterations} iterations",
                                     "K": entry.get("K")}
                continue
            arm_idx = {"C1_mean": 1, "C1_cov": 2, "C2": 3}[key.rsplit("_K", 1)[0] if "_K" in key else key]
            k = entry.get("K", 1)
            seed_seq = [SEED_MC_BASE, animal_idx, window_idx, res, arm_idx, k]
            try:
                mse = mse_mc(entry["model"], z, origins, steps, seed_seq)
                _require(bool(np.isfinite(mse).all()), "nonfinite mse")
                rows["arms"][key] = {"mse_per_origin": mse.tolist(), "mse_mean": float(mse.mean()),
                                     "K": entry.get("K"), "em_iterations": int(entry["model"].iterations),
                                     "em_loglik": float(entry["model"].loglik)}
            except Exception as exc:
                rows["arms"][key] = {"void": True,
                                     "void_reason": f"evaluation failure: {type(exc).__name__}", "K": entry.get("K")}
        out["resolutions"][str(res)] = rows
    return out


def process_animal(animal_idx: int, protocol: dict, parents: dict) -> dict:
    split = parents["m3_short_split"]
    m3_cfg = parents["m3_short_protocol"]
    base = contract.pinned_json(m3_cfg["sources"]["base"])
    cache = Path.home() / "Library/Caches/magi-hg/ibl-m3-short-replication-v1"
    animal = protocol["data"]["animals"][animal_idx]
    row = [r for r in split["screened"] if r["subject"] == animal["subject"]][0]
    phases, transport = load_phases(row, m3_cfg, base, cache)
    panel_flat = [u for region in animal["panel"] for u in region]
    windows = []
    for window_idx, phase in enumerate(phases):
        counts_by_res = {r: bin_panel(phase["times"], phase["clusters"], panel_flat, phase["span"], r)
                         for r in RESOLUTIONS_MS}
        reference = bin_panel(phase["times"], phase["clusters"], panel_flat, phase["span"], REFERENCE_GRID_MS)
        for res in RESOLUTIONS_MS:
            check_conservation(reference, counts_by_res[res], res // REFERENCE_GRID_MS)
        windows.append({"span": phase["span"], **evaluate_window(counts_by_res, animal_idx, window_idx)})
    return {"subject": animal["subject"], "windows": windows,
            "transport_gets": transport["GETs"], "transport_bytes": transport["bytes"]}


def pilot(animal_idx: int) -> None:
    protocol = _load_pinned_protocol()
    parents = verify_parents(protocol)
    result = process_animal(animal_idx, protocol, parents)
    summary = {"-".join(str(s) for s in w["span"]): {r: {a: (v.get("mse_mean") if not v.get("void") else f"VOID: {v['void_reason']}")
                                                         for a, v in res["arms"].items()}
                                                     for r, res in w["resolutions"].items()} for w in result["windows"][:1]}
    print(json.dumps({"subject": result["subject"], "first_window": summary}, indent=1))


def run(workers: int) -> None:
    protocol = _load_pinned_protocol()
    parents = verify_parents(protocol)
    out_path = contract.ROOT / RESULTS_PATH
    _require(not out_path.exists() and not out_path.is_symlink(),
             "A frozen M5-A artifact cannot be overwritten")
    started = datetime.now(timezone.utc).isoformat()
    n = len(protocol["data"]["animals"])
    rows = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {i: pool.submit(process_animal, i, protocol, parents) for i in range(n)}
        for i in range(n):
            rows[protocol["data"]["animals"][i]["subject"]] = futures[i].result()
            print(f"[M5-A] {protocol['data']['animals'][i]['subject']} complete", flush=True)
    archive = {
        "schema": "magi_hg.m5a_coarse_graining.results.v1",
        "scored": False,
        "promotion": "none",
        "protocol": {"path": PROTOCOL_PATH, "sha256": PROTOCOL_SHA256},
        "started_at_utc": started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis": {"animals": rows},
    }
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(archive, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    tmp.rename(out_path)
    print(f"[M5-A] archived {RESULTS_PATH}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("pilot", "run"))
    ap.add_argument("--animal-idx", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.action == "pilot":
        pilot(args.animal_idx)
    else:
        run(args.workers)


if __name__ == "__main__":
    main()
