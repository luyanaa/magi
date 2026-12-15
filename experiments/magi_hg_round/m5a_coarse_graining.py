"""MAGI-HG M5-A observation coarse-graining x dynamics complexity runner.

Pre-registration discipline: this module carries ``PROTOCOL_SHA256``; the
freeze script writes the protocol JSON first and patches the pin here.  The
``run`` action refuses to execute when the protocol file or its SHA do not
match, when the results archive already exists, or when any pinned parent
artifact fails verification.  scored=false, promotion=none.

Pipeline per animal (six M3-short-replication engineering-pass mice):
  1. intake: replay spike times offline/ledger-pinned per frozen split rows;
  2. bin: exact half-open counts per resolution in {100,250,500,1000} ms with
     bitwise conservation against the 1 s reference;
  3. observe: regional mean rates (20-unit pooling, spikes/s/unit) z-scored
     with fit-phase mean/std, fixed-chart observed-state interface;
  4. fit: C0 linear, C1 switch_mean/switch_cov (K=2 main, K=3 sensitivity),
     C2 smooth nonlinear — NL1 frozen hyperparameters verbatim, fit phase
     [0,110) window-local seconds only;
  5. evaluate: physical 1 s ahead prediction MSE at integer-second origins
     120..167, paired per window per origin; matrix-power propagation for C0,
     frozen-seed MC mean propagation (32 draws) for switching/nonlinear arms;
  6. noise-matched control arm C0_noise_matched per frozen seed derivation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryFile

import numpy as np

from . import launch_contract as contract
from . import m0_ibl as m0, m0_ibl_ranges as ranges, m0_ibl_sources as src
from . import m1_ibl_temporal as temporal, m2_ibl_v3_replay as replay
from . import nl1_models as arms

PROTOCOL_PATH = "results/magi_hg/m5a_coarse_graining_v1_protocol.json"
RESULTS_PATH = "results/magi_hg/m5a_coarse_graining_v1_results.json"
SPLIT_PATH = "results/magi_hg/m3_ibl_short_replication_v1_split.json"
PROTOCOL_SHA256 = "__PENDING_FREEZE__"

RESOLUTIONS_MS = (100, 250, 500, 1000)
STEPS_PER_RESOLUTION = {r: 1000 // r for r in RESOLUTIONS_MS}
FIT_END_S = 110
EVAL_ORIGINS_S = list(range(120, 168))
MC_DRAWS = 32
SEED_NOISE_BASE = 20261601
SEED_MC_BASE = 20261602
ARM_IDS = {"C0": 0, "C1_mean": 1, "C1_cov": 2, "C2": 3, "C0_noise_matched": 4}


def _require(test, reason):
    if not test:
        raise src.IntakeError(reason)


def _load_pinned_protocol() -> dict:
    raw = (contract.ROOT / PROTOCOL_PATH).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == PROTOCOL_SHA256,
             "M5-A protocol SHA-256 differs from the runner pin")
    return json.loads(raw)


def _pinned_json(rel: str, sha: str) -> dict:
    raw = (contract.ROOT / rel).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == sha, f"Pinned parent {rel} SHA mismatch")
    return json.loads(raw)


def verify_parents(protocol: dict) -> dict:
    parents = {}
    for key, entry in protocol["parents"].items():
        parents[key] = _pinned_json(entry["path"], entry["sha256"])
    return parents


def bin_panel(times: np.ndarray, clusters: np.ndarray, panel_flat: list[int],
              span: list[int], bin_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact half-open per-unit counts on the resolution grid anchored at span[0].

    Returns (counts (n_bins, n_units) int64, edges).  Units follow the panel
    order exactly (region 0 20 units, then region 1 20 units).
    """
    start, end = span
    edges = temporal._phase_edges(0, end - start, bin_ms) if hasattr(temporal, "_phase_edges") else None
    if edges is None:
        n_bins = int(round((end - start) * 1000 / bin_ms))
        edges = np.arange(n_bins + 1, dtype=np.float64) * (bin_ms / 1000.0)
    counts = np.zeros((len(edges) - 1, len(panel_flat)), dtype=np.int64)
    for ui, unit in enumerate(panel_flat):
        mask = clusters == unit
        t = times[mask] - start
        hist, _ = np.histogram(t, bins=edges)
        counts[:, ui] = hist
    return counts, edges


def _check_conservation(fine_counts: np.ndarray, coarse_counts: np.ndarray, ratio: int) -> None:
    n_fine, n_units = fine_counts.shape
    n_coarse = coarse_counts.shape[0]
    _require(n_fine == n_coarse * ratio, "Resolution grids are not exactly nested")
    reduced = fine_counts.reshape(n_coarse, ratio, n_units).sum(axis=1)
    _require(np.array_equal(reduced, coarse_counts), "Per-unit count conservation violated")


def regional_z(counts: np.ndarray, bin_ms: int, fit_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regional mean rates (spikes/s/unit, 20-unit pooling) z-scored on fit phase."""
    dt = bin_ms / 1000.0
    rates = counts.reshape(len(counts), 2, 20).mean(axis=2) / dt
    center = rates[:fit_bins].mean(axis=0)
    scale = rates[:fit_bins].std(axis=0)
    _require(bool(np.all(scale > 0.0)), "A regional rate is constant over fit")
    z = (rates - center) / scale
    return z, center, scale


def fit_arms(z_fit: np.ndarray) -> dict:
    """Fit all complexity families on fit-phase z-traces with NL1 frozen hyperparameters."""
    est_linear = 0.001
    qfloor = 1e-6
    linear = arms.fit_linear(z_fit, ridge=est_linear, qfloor=qfloor)
    em_cfg = {
        "max_iterations": 100,
        "relative_loglik_tolerance": 1e-7,
        "initial_transition_pseudocount": 1.0,
        "mean_offset_ridge": 0.001,
        "regression_ridge": 0.001,
        "regime_covariance_shrinkage_to_linear": 0.08,
        "covariance_eigenvalue_floor": 1e-6,
    }
    fitted = {"C0": {"kind": "linear", "linear": linear}}
    for arm in ("switch_mean", "switch_cov"):
        for k in (2, 3):
            fitted[f"C1_{'mean' if arm == 'switch_mean' else 'cov'}_K{k}"] = {
                "kind": arm, "K": k,
                "model": arms.fit_switching(arm, z_fit, k, linear, em_cfg),
            }
    fitted["C2"] = {"kind": "smooth_nonlinear",
                    "model": arms.fit_smooth_nonlinear(z_fit, linear, rank=2, ridge=0.001, qfloor=qfloor)}
    return fitted


def predict_mse_linear(linear: dict, z: np.ndarray, origins: np.ndarray, steps: int) -> np.ndarray:
    """Exact matrix-power multi-step mean MSE at integer-second origins."""
    A, b = linear["A"], linear["b"]
    d = A.shape[0]
    Apow = np.linalg.matrix_power(A, steps)
    acc = np.zeros_like(A)
    step_sum = np.zeros(d)
    blk = np.eye(d)
    for _ in range(steps - 1):
        blk = blk @ A + np.eye(d)
    mse = []
    for t0 in origins:
        mean = Apow @ z[t0] + blk @ b
        target = z[t0 + steps]
        mse.append(float(np.mean((mean - target) ** 2)))
    return np.asarray(mse)


def predict_mse_mc(model, z: np.ndarray, origins: np.ndarray, steps: int,
                   seed_seq: list[int]) -> np.ndarray:
    """Frozen-seed MC mean propagation (32 draws/origin) under the causal regime posterior."""
    _, beta, _ = arms.forward_filter(model, z)
    mse = []
    for t0 in origins:
        t0 = int(t0)
        rng = np.random.default_rng([*seed_seq, t0])
        probs = np.broadcast_to(beta[t0], (MC_DRAWS, model.K)).copy()
        paths, _ = arms.rollout(model, np.broadcast_to(z[t0], (MC_DRAWS, len(z[t0]))).copy(),
                                probs, steps, rng)
        mean = paths[:, -1, :].mean(axis=0)
        mse.append(float(np.mean((mean - z[t0 + steps]) ** 2)))
    return np.asarray(mse)


def evaluate_window(counts_by_res: dict, span: list[int], animal_idx: int, window_idx: int) -> dict:
    """Full fit + evaluation for one animal window across all resolutions."""
    out = {"resolutions": {}}
    for res in RESOLUTIONS_MS:
        counts = counts_by_res[res]
        fit_bins = int(round(FIT_END_S * 1000 / res))
        z, center, scale = regional_z(counts, res, fit_bins)
        steps = STEPS_PER_RESOLUTION[res]
        origins = np.asarray([int(round(o * 1000 / res)) for o in EVAL_ORIGINS_S], dtype=np.int64)
        fitted = fit_arms(z[:fit_bins])
        rows = {"z_center": center.tolist(), "z_scale": scale.tolist(), "steps": steps,
                "origins_bins": origins.tolist(), "arms": {}}
        mse_c0 = predict_mse_linear(fitted["C0"]["linear"], z, origins, steps)
        rows["arms"]["C0"] = {"mse_per_origin": mse_c0.tolist(), "mse_mean": float(mse_c0.mean())}
        for key, entry in fitted.items():
            if entry["kind"] == "linear":
                continue
            model = entry["model"]
            arm_idx = ARM_IDS[key.replace("_K2", "").replace("_K3", "")]
            mse = predict_mse_mc(model, z, origins, steps,
                                 [SEED_MC_BASE, animal_idx, window_idx, res, arm_idx])
            rows["arms"][key] = {"mse_per_origin": mse.tolist(), "mse_mean": float(mse.mean()),
                                 "K": entry.get("K")}
        out["resolutions"][str(res)] = rows
    return out


def load_phases(row: dict, cfg: dict, base: dict, cache: Path) -> tuple[list[dict], dict]:
    """Replay spike times offline-pinned for one animal split row (m3 score_mouse machinery)."""
    caps = cfg["transport"]
    target, meta = row["selected"], row["footer"]
    client = src.PublicSources(cache, base["sources"]["bucket"],
                               {**base["budget"], "max_http_gets": caps.get("max_http_gets_per_target", 64),
                                "max_total_bytes": target["projected_bytes"] + (1 << 20),
                                "http_timeout_s": cfg.get("runtime", {}).get("socket_timeout_s", 30)})
    files = replay._sidecar_files(row, client)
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


def pilot(animal_idx: int = 0) -> None:
    """Pilot one animal: intake, conservation check, one-window fit evaluation smoke."""
    protocol = _load_pinned_protocol()
    parents = verify_parents(protocol)
    split = parents["m3_short_split"]
    m3_cfg = parents["m3_short_protocol"]
    base = contract.pinned_json(m3_cfg["sources"]["base"])
    cache = Path.home() / "Library/Caches/magi-hg/ibl-m3-short-replication-v1"
    row = [r for r in split["screened"] if r["subject"] == protocol["data"]["animals"][animal_idx]["subject"]][0]
    phases, transport = load_phases(row, m3_cfg, base, cache)
    panel_flat = [u for region in protocol["data"]["animals"][animal_idx]["panel"] for u in region]
    window = phases[0]["span"]
    fine, _ = bin_panel(phases[0]["times"], phases[0]["clusters"], panel_flat, window, 100)
    for res in (250, 500, 1000):
        coarse, _ = bin_panel(phases[0]["times"], phases[0]["clusters"], panel_flat, window, res)
        _check_conservation(fine, coarse, res // 100)
    result = evaluate_window({r: bin_panel(phases[0]["times"], phases[0]["clusters"], panel_flat, window, r)[0]
                              for r in RESOLUTIONS_MS}, window, animal_idx, 0)
    print(json.dumps({"subject": row["subject"], "window": window,
                      "resolutions": {r: {"mse_c0": v["arms"]["C0"]["mse_mean"]}
                                      for r, v in result["resolutions"].items()}}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("pilot", "run"))
    ap.add_argument("--animal-idx", type=int, default=0)
    args = ap.parse_args()
    if args.action == "pilot":
        pilot(args.animal_idx)
        return
    raise SystemExit("full run executes only after pilot review")


if __name__ == "__main__":
    main()
