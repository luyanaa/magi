"""A2 Dev-41 fold 2: D5.3 W46 with a matched stochastic VAR(2) anchor contrast."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import d2_orthogonal_coupled_residual as d2
import d5_1_2_baselines_and_calibration as d512
from d5_path_scoring import sampled_origin_scores
from decoder import (
    AdaptiveOrthogonalAnchor,
    AutonomousRealizationGenerator,
    CausalPCAChart,
    IntegratedMAGIDGenerator,
    StochasticPCAVAR2Baseline,
    evaluate_path_calibration,
)
from decoder.autonomous_realization import _norm_es

ARMS = ("StochVAR3", "StochVAR3_AdaptiveAnchor", "Legacy_D5B", "Integrated_D5_3")
W46 = np.array([4, 5, 6])
W46_DRAWS, MAX_ORIGINS, BOOTSTRAP_DRAWS = 64, 8, 2000


@dataclass(frozen=True)
class _MatchedVAR:
    baseline: StochasticPCAVAR2Baseline
    anchored: StochasticPCAVAR2Baseline
    chart: CausalPCAChart
    anchor: AdaptiveOrthogonalAnchor


def _fit_var_pair(yf, yc, chart, anchor, H, seed):
    var = StochasticPCAVAR2Baseline(dim=3).fit(yf, yc, step_frames=H, seed=seed + 2)
    perp = chart.orthogonal_projection_std
    lagged, _ = anchor.anchor.predict_sequence(perp(yf))
    resid = yf - (var.project_x(yf) @ var.W_out_[:-1] + var.W_out_[-1]) - perp(lagged)
    # Exactly the VAR baseline's AR(1) moment fit, with only the residual changed.
    phi = np.clip(np.sum(resid[1:] * resid[:-1], axis=0) / (np.sum(resid[:-1] ** 2, axis=0) + 1e-8), 0.0, 0.995)
    anchored = copy(var)
    anchored.phi_e_ = phi
    anchored.sig_e_ = np.maximum(np.std(resid[1:] - phi * resid[:-1], axis=0), 1e-4)
    return _MatchedVAR(var, anchored, chart, anchor)


def _anchor_origin_terms(pair, prefix, origins):
    perp = pair.chart.orthogonal_projection_std
    residual = perp(prefix)
    prior, _ = pair.anchor.anchor.predict_sequence(residual)
    lagged = prior[origins]
    return perp(lagged), perp(pair.anchor.anchor.step(lagged, residual[origins]))


def _anchor_mean_path(pair, post, n_frames):
    """The first future frame uses the post-origin state as its lagged anchor."""
    perp = pair.chart.orthogonal_projection_std
    a = pair.anchor
    mu = perp(a.anchor.mu_)
    phi = 1.0 - a.lambda_shrink_ * (1.0 - a.anchor.phi_)
    if a.anchor_temp_ > 0.0:
        phi = np.minimum(phi, a.stochastic_phi_cap)
    out = np.empty((post.shape[0], n_frames, post.shape[-1]))
    for t in range(n_frames):
        out[:, t] = post
        post = perp(mu + phi * (post - mu))
    return out


def _repeat_origins(arr, draws):
    return np.tile(arr, (draws, 1))


def _roll_var_pair(pair, y_std, origins, draws, seed):
    base = pair.baseline
    H = base.step_frames_
    prefix = y_std[:int(origins[-1]) + 1]
    x = base.project_x(prefix)
    x_now = x[origins]
    residual = prefix[origins] - (x_now @ base.W_out_[:-1] + base.W_out_[-1])
    lagged, post = _anchor_origin_terms(pair, prefix, origins)
    x0, xp = _repeat_origins(x_now, draws), _repeat_origins(x[origins - H], draws)
    shape = (draws, len(origins), 6 * H, prefix.shape[1])
    baseline = base.rollout_simulate(
        x0, xp, _repeat_origins(residual, draws), 6, rng=np.random.default_rng(seed),
    ).reshape(shape)
    anchored = pair.anchored.rollout_simulate(
        x0, xp, _repeat_origins(residual - lagged, draws), 6, rng=np.random.default_rng(seed),
    ).reshape(shape)
    # Both macro/bridge streams are paired. Add only the anchor mean; the
    # residual AR(1) already models unexplained channel variance.
    anchored += _anchor_mean_path(pair, post, 6 * H)[None, ...]
    return baseline, anchored


def _score(bat, p, origins, H):
    if not np.isfinite(bat).all():
        raise ValueError("Nonfinite W46 forecast")
    y = p["y_std"]
    targets = y[origins[:, None] + W46 * H]
    flat = targets.reshape(-1, y.shape[1])
    chunks = bat[:, :, W46 * H - 1, :]
    cat = chunks.reshape(bat.shape[0], -1, y.shape[1])
    avg = cat.mean(axis=0)
    sx = p["x"][origins[:, None] + W46 * H]
    mx = p["chart"].project_std(avg).reshape(sx.shape)
    path = evaluate_path_calibration(cat, flat, chart=p["chart"], w46_chunks=chunks.transpose(1, 0, 2, 3),
                                     y_chunks=targets)
    full = d512._avg_rows(list(sampled_origin_scores(
        bat, y, origins, lambda samples, truth: d512._eval_full(samples, truth, acf_max_lag=10),
    )))
    return {
        "macro_mse": float(np.mean((mx - sx) ** 2)),
        "mse": float(np.mean((avg - flat) ** 2)),
        "es_norm": _norm_es(cat, flat),
        "joint_9d_cov90": float(path["joint_9d_cov90"]),
        "vs_05": float(path["vs_05"]),
        "std_ratio": float(full["std_ratio"]),
    }


def _eval_record(rec, fold_spec, seed):
    p = d2._prepare_record(rec, fold_spec)
    H = int(rec.get("H_step", d2.h6_core.H))
    ts, te = p["test_start"], p["test_end"]
    cands = np.arange(max(ts, H), te - 6 * H, H, dtype=np.int64)
    if not len(cands):
        raise ValueError("No paired W46 test origin")
    origins = cands[::(len(cands) + MAX_ORIGINS - 1) // MAX_ORIGINS][:MAX_ORIGINS]
    y = p["y_std"]
    inputs = (y, p["x"], p["s"], p["o"])
    fs, fe, cs, ce = (p[key] for key in ("fit_start", "fit_end", "cal_start", "cal_end"))
    args = [a[lo:hi] for lo, hi in ((fs, fe), (cs, ce)) for a in inputs]
    kwargs = dict(dt=p["dt"], step_frames=H, seed=seed)
    d5b = AutonomousRealizationGenerator().fit(p["chart"], *args, **kwargs)
    integrated = IntegratedMAGIDGenerator().fit(p["chart"], *args, **kwargs)
    pair = _fit_var_pair(args[0], args[4], p["chart"], integrated.adaptive_anchor, H, seed)
    baseline, anchored = _roll_var_pair(pair, y, origins, W46_DRAWS, seed + 2000)

    def initial(gen):
        return [gen.initial_state_at(int(u), *(a[:u + 1] for a in inputs)) for u in origins]

    m = W46_DRAWS * len(origins)
    d5b_draws, _ = d5b.rollout_simulate(
        d512._stack_states(initial(d5b), W46_DRAWS), 6, num_samples=m,
        rng=np.random.default_rng(seed + 10), stochastic=True, substep_bridge=True, low_rank_anchor=False,
    )
    integ_draws, _ = integrated.rollout_simulate(
        integrated._stack_batch_states(initial(integrated), W46_DRAWS), 6, num_samples=m,
        rng=np.random.default_rng(seed + 20), stochastic=True,
    )
    arms = {name: _score(bat.reshape(baseline.shape), p, origins, H)
            for name, bat in zip(ARMS, (baseline, anchored, d5b_draws, integ_draws))}
    V, U = pair.chart.components_, pair.baseline.pca_.components_
    return {
        "record_id": str(rec["record_id"]), "seed": seed, "H_frames": H,
        "split_frames": [fs, fe, cs, ce, ts, te], "origins": origins.tolist(),
        "chart_subspace_gap": float(np.linalg.norm(V - U @ (U.T @ V))), "arms": arms,
    }


def _summary(rows):
    return {
        a: {k: float(np.mean([r["arms"][a][k] for r in rows])) for k in rows[0]["arms"][a]}
        for a in ARMS
    }


def run_benchmark(output_path: Path, seed: int = 20261206):
    if output_path.exists():
        raise FileExistsError(output_path)
    cohorts = d2._load_cohort_records()
    if sum(map(len, cohorts.values())) != 41:
        raise ValueError("Expected exactly 41 development records")
    rows, groups = [], {}
    for j, (cohort, items) in enumerate(cohorts.items()):
        rs = [_eval_record(it["record"], it["fold_spec"], seed + 100 * j + i)
              for i, it in enumerate(items)]
        for r in rs:
            r["cohort"] = cohort
        rows.extend(rs)
        groups[cohort] = _summary(rs)
        print(f"[A2 VAR anchor] {cohort}: {len(rs)} records", flush=True)

    rng = np.random.default_rng(seed + 7919)
    idx = rng.integers(0, len(rows), size=(BOOTSTRAP_DRAWS, len(rows)))
    a = "StochVAR3_AdaptiveAnchor"
    paired = {}
    for b in ("StochVAR3", "Legacy_D5B", "Integrated_D5_3"):
        contrast = paired[f"{a}_minus_{b}"] = {}
        for k in ("macro_mse", "mse", "es_norm"):
            delta = np.array([r["arms"][a][k] - r["arms"][b][k] for r in rows])
            lo, hi = np.percentile(delta[idx].mean(axis=1), (2.5, 97.5))
            contrast[k] = {"mean": float(delta.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}

    payload = {
        "schema": "magi_d.a2_var_anchor.v1", "firewall": "Dev41_only", "fold": 2, "n_records": len(rows),
        "anchor": "Same Integrated D5.3 fit; projected lagged mean, residual AR(1) refit; no extra anchor noise",
        "summary": {"ALL_41": _summary(rows), **groups}, "records": rows,
        "paired_whole_record_ci95": paired,
        "gates": {"reference_pca_subspaces_agree": all(r["chart_subspace_gap"] < 1e-8 for r in rows)},
    }
    with output_path.open("x", encoding="utf-8") as out:
        json.dump(payload, out, indent=2, allow_nan=False)
    return payload
