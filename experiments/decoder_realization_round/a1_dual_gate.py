"""A+ A1: gated W46 forecasts on Dev-41 and Toyoshima 24/21, never external data."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROUND = Path(__file__).resolve().parent
sys.path.insert(0, str(ROUND.parents[1]))

import d2_orthogonal_coupled_residual as d2
import d7_1_2_toyoshima_transfer as d712
import d8_3_support_aware_selection as d83
import d9_1_few_shot_digital_twin as d91
import d9_2_population_covariance_prior as d92
from decoder import (
    HierarchicalMultiAnimalTwin,
    IntegratedMAGIDGenerator,
    MultiAnimalChartAtlas,
    PopulationCovariancePrior,
    PopulationPriorBundle,
    SharedMacroDynamicsPrior,
    StochasticPersistenceBaseline,
    block_diag_orth,
)
from decoder.hierarchical_twin import fit_w46_covariance_gate, guard_integrated_fast_macro
from decoder.integrated_magi_d import _select_cal_origins
from decoder.support_selector import compute_support_diagnostics, decide_dynamics_gate, guard_fast_var2

SEED = 20261207
W46 = np.array([4, 5, 6], dtype=np.int64)
DRAWS = 32
METRICS = ("macro_mse", "es_norm", "std_ratio", "joint_9d_cov90", "vs_05")
DEV_WINDOWS = ((10, 8), (30, 14))


def _prefix(p: dict[str, Any], end: int) -> dict[str, Any]:
    return {**p, **{key: p[key][:end] for key in ("x", "s", "o", "y_std")}}


def _fit_args(p: dict[str, Any]) -> tuple[np.ndarray, ...]:
    return tuple(p[key][lo:hi] for lo, hi in ((p["fs"], p["fe"]), (p["cs"], p["ce"]))
                 for key in ("y_std", "x", "s", "o"))


def _test_origins(p: dict[str, Any]) -> np.ndarray:
    H = p["H"]
    cands = np.arange(max(p["ts"], p["fs"] + H), p["te"] - 6 * H, H, dtype=np.int64)
    if cands.size == 0:
        raise ValueError("No paired W46 test origins")
    return cands[::max(1, (len(cands) + 5) // 6)][:6]


def _draw_gen(gen, p, origins, seed, *, draws=DRAWS, stochastic=True):
    states = [gen.initial_state_at(
        int(u), p["y_std"][:u + 1], p["x"][:u + 1], p["s"][:u + 1], p["o"][:u + 1]
    ) for u in origins]
    arr, _ = gen.rollout_simulate(
        gen._stack_batch_states(states, draws), 6, num_samples=draws * len(origins),
        rng=np.random.default_rng(seed), stochastic=stochastic,
    )
    return arr.reshape(draws, len(origins), 6 * p["H"], p["y_std"].shape[1])


def _draw_hier(twin, w, p, origins, seed):
    bat = np.empty((DRAWS, len(origins), 6 * p["H"], p["y_std"].shape[1]))
    for i, u in enumerate(origins):
        hb = twin.initial_belief_at(
            int(u), p["y_std"][:u + 1], p["x"][:u + 1], p["s"][:u + 1], p["o"][:u + 1],
            prior_lambda_weights=w,
        )
        bat[:, i] = twin.simulate(hb, 6, num_samples=DRAWS, rng=np.random.default_rng(seed + i))["y"]
    return bat


def _draw_persistence(model, p, origins, seed):
    return np.stack([
        model.rollout_simulate(
            np.broadcast_to(p["y_std"][u], (DRAWS, p["y_std"].shape[1])),
            6 * p["H"], rng=np.random.default_rng(seed + i),
        ) for i, u in enumerate(origins)
    ], axis=1)


def _cal_mse(mean_y, p, origins):
    x_target = p["x"][origins[:, None] + W46 * p["H"]]
    return float(np.mean((p["chart"].project_std(mean_y) - x_target) ** 2))


def _cal_gen_mean(gen, cal, origins):
    return _draw_gen(gen, cal, origins, 0, draws=1, stochastic=False)[0][:, W46 * cal["H"] - 1, :]


def _cal_persist_mse(model, p, origins):
    if len(origins) < 2:
        return float("nan")
    y0 = p["y_std"][origins, None, :]
    mu = model.mu_fit_
    powers = model.phi_rw_ ** (W46 * p["H"])
    return _cal_mse(mu + (y0 - mu) * powers[None, :, None], p, origins)


def _w46_moments(samples, p, origins):
    y = samples[:, :, W46 * p["H"] - 1, :]
    x = p["chart"].project_std(y).reshape(DRAWS, len(origins), 9)
    mu = np.mean(x, axis=0)
    centered = x - mu
    cov = np.einsum("mni,mnj->nij", centered, centered) / (DRAWS - 1) + 1e-4 * np.eye(9)
    true = p["x"][origins[:, None] + W46 * p["H"]].reshape(-1, 9)
    return true - mu, cov


def _scores(batches, p, origins):
    cache, scores = {}, {}
    for name, bat in batches.items():
        if id(bat) not in cache:
            cache[id(bat)] = d91._score_rollout_batch(bat, p, origins)
        scores[name] = cache[id(bat)]
    return scores


def _posterior(twin, cal, n_fit):
    w_init = twin.prefix_prior_weights(twin.lambda_grid, n_fit_steps=n_fit)
    return twin.calibrate_lambda_posterior_on_cal(
        cal["y_std"], cal["x"], cal["s"], cal["o"], cal["fe"], cal["ce"],
        prior_lambda_weights=w_init,
    )[0]


def _fit_source_priors(train, H, seed):
    atlas = MultiAnimalChartAtlas(dim=3, n_gpa_iters=6).fit([
        {"V": p["chart"].components_, "labels": rec["labels"]} for rec, p in train
    ])
    aligned, rotations = [], []
    for rec, p in train:
        R = atlas.align_animal(p["chart"].components_, rec["labels"], mode="label_procrustes")["R"]
        rotations.append(R)
        aligned.append({"animal_id": rec["animal_id"], **{
            f"z_{key}_fit": p[key][p["fs"]:p["fe"]] @ R for key in ("x", "s", "o")
        }})
    mean = SharedMacroDynamicsPrior().fit_from_aligned_trajectories(aligned, step_frames=H)
    cov_rows = []
    for (rec, p), R in zip(train, rotations):
        _, xf, sf, of, _, xc, sc, oc = _fit_args(p)
        sid = int(rec["record_id"])
        mac = mean.build_hierarchical_macro(xf, sf, of, xc, sc, oc, R, step_frames=p["H"],
                                             mode="zero_shot", seed=seed + sid)
        cal = _prefix(p, p["ce"])
        origins = _select_cal_origins(p["fe"], p["ce"], p["H"], max_origins=8)
        err, cov = d92._macro_w46_errors_and_covs(mac, cal["x"], cal["s"], cal["o"], origins, p["H"], seed + sid + 50)
        if len(err):
            B = block_diag_orth(R)
            cov_rows.append({"animal_id": rec["animal_id"], "errors_canon": err @ B,
                             "emp_covs_canon": B.T @ cov @ B})
    pop = PopulationCovariancePrior(conformal_tau=4.0).fit_from_aligned_errors(cov_rows)
    if mean.n_animals_ != 20 or pop.n_animals_ != 20:
        raise ValueError("LOAO requires priors from exactly 20 other animals")
    return PopulationPriorBundle(atlas, mean), pop


def _eval_toy_case(bundle, pop, rec, p, seed):
    H = p["H"]
    args = _fit_args(p)
    yf, xf, sf, of, yc, xc, sc, oc = args
    n_fit = max(len(xf) // H, 1)
    cal = _prefix(p, p["ce"])
    cal_orig = _select_cal_origins(p["fe"], p["ce"], H, max_origins=10)
    test_orig = _test_origins(p)
    twin = HierarchicalMultiAnimalTwin(bundle, p["chart"], rec["labels"], *args,
                                       dt=p["dt"], step_frames=H, seed=seed)
    stable_twin, stability = twin.with_fast_stability_guard()
    w0 = _posterior(twin, cal, n_fit)
    unsafe = any(not r.accepted for r in stability)
    damped = any(r.damping < 1.0 for r in stability)
    w = _posterior(stable_twin, cal, n_fit) if damped and not unsafe else w0
    shared_w = np.zeros_like(w)
    shared_w[-1] = 1.0
    persist = StochasticPersistenceBaseline().fit(yf, yc, step_frames=H, seed=seed + 1)
    persist_loss = _cal_persist_mse(persist, cal, cal_orig)

    shared_loss = hier_loss = float("nan")
    if len(cal_orig) >= 2:
        if stability[-1].accepted:
            shared_mean = _cal_gen_mean(stable_twin.member_gens[-1], cal, cal_orig)
            shared_loss = _cal_mse(shared_mean, cal, cal_orig)
        if not unsafe:
            hier_mean = sum(float(wk) * _cal_gen_mean(gen, cal, cal_orig)
                            for wk, gen in zip(w, stable_twin.member_gens) if wk > 0.0)
            hier_loss = _cal_mse(hier_mean, cal, cal_orig)

    shared_gate = twin.decide_w46_dynamics(xf, sf, shared_w, stability, n_cal=len(cal_orig),
                                           cal_mse=shared_loss, persist_cal_mse=persist_loss)
    hier_gate = twin.decide_w46_dynamics(xf, sf, w, stability, n_cal=len(cal_orig),
                                         cal_mse=hier_loss, persist_cal_mse=persist_loss)
    bat_p = _draw_persistence(persist, p, test_orig, seed + 1)
    bat_s = _draw_gen(twin.member_gens[-1], p, test_orig, seed + 3)
    bat_h = _draw_hier(twin, w0, p, test_orig, seed + 4)
    stable_s = bat_p if not stability[-1].accepted else (
        _draw_gen(stable_twin.member_gens[-1], p, test_orig, seed + 3) if stability[-1].damping < 1.0 else bat_s
    )
    stable_h = bat_p if unsafe else (_draw_hier(stable_twin, w, p, test_orig, seed + 4) if damped else bat_h)
    selected_h = hier_gate.select(stable_h, bat_p)
    arms = _scores({
        "StochPersist": bat_p, "LocalOnly": _draw_gen(twin.base_gen, p, test_orig, seed + 2),
        "Shared": bat_s, "Hierarchical": bat_h,
        "Shared_StabilityOnly": stable_s, "Hierarchical_StabilityOnly": stable_h,
        "Shared_Gated": shared_gate.select(stable_s, bat_p), "Hierarchical_Gated": selected_h,
    }, p, test_orig)

    if len(cal_orig):
        cal_samples = (_draw_hier(stable_twin, w, cal, cal_orig, seed + 14) if hier_gate.enabled
                       else _draw_persistence(persist, cal, cal_orig, seed + 11))
        err_c, cov_c = _w46_moments(cal_samples, cal, cal_orig)
    else:
        err_c, cov_c = np.empty((0, 9)), np.empty((0, 9, 9))
    err_t, cov_t = _w46_moments(selected_h, p, test_orig)
    local = fit_w46_covariance_gate(err_c, cov_c, population=None, rotation=twin.R_align, n_fit_steps=n_fit)
    selected = fit_w46_covariance_gate(err_c, cov_c, population=pop, rotation=twin.R_align, n_fit_steps=n_fit)
    return {
        "arms": arms,
        "mean_gates": {"Shared": asdict(shared_gate), "Hierarchical": asdict(hier_gate)},
        "stability": [asdict(r) for r in stability],
        "cov_gate": {k: v for k, v in vars(selected).items() if k != "population_native"},
        "cov_arms_on_same_mean": {
            name: pop.score_9d_predictions(err_t, choice.transform(cov_t), choice.q90)
            for name, choice in (("Local_ScaledConformal", local), ("Independent_CovGate", selected))
        },
        "fit_cal_test": [p[k] for k in ("fs", "fe", "cs", "ce", "ts", "te")],
        "origins": {"cal": cal_orig.tolist(), "test": test_orig.tolist()},
    }


def run_toyoshima(seed=SEED):
    from a2_local_covariance import score_matched_covariances

    records = d712._load_toyoshima_all_24()
    full = [(r, d712._prepare_regime_view(r, "full")) for r in records]
    rows = {rg: [] for rg in d91.REGIMES}
    cov_rows = {rg: [] for rg in d91.REGIMES}
    priors = {}
    source_animals = {}
    for i, (rec, p_full) in enumerate(full):
        aid, H = rec["animal_id"], rec["H_step"]
        prior_key = (aid, H)
        if prior_key not in priors:
            train = [(r, p) for r, p in full if r["animal_id"] != aid]
            source_animals[aid] = sorted({r["animal_id"] for r, _ in train})
            priors[prior_key] = _fit_source_priors(train, H, seed)
        bundle, pop = priors[prior_key]
        for rg in d91.REGIMES:
            p = p_full if rg == "full" else d712._prepare_regime_view(rec, rg)
            ids = {"record_id": str(rec["record_id"]), "animal_id": aid}
            rows[rg].append({**ids, **_eval_toy_case(bundle, pop, rec, p, seed + 23 * i + len(rg))})
            # A2 is matched to the original D9.2 fixed mean and RNG, not the A1 gated mean.
            seed_cov = seed + 29 * i + len(rg)
            _, xf, sf, of, _, xc, sc, oc = _fit_args(p)
            cal = _prefix(p, p["ce"])
            R = bundle.atlas.align_animal(p["chart"].components_, rec["labels"], mode="label_procrustes")["R"]
            mac = bundle.dynamics_prior.build_hierarchical_macro(xf, sf, of, xc, sc, oc, R, step_frames=H, seed=seed_cov)
            co = _select_cal_origins(p["fe"], p["ce"], H, max_origins=10)
            to = _test_origins(p)
            err_c, cov_c = d92._macro_w46_errors_and_covs(mac, cal["x"], cal["s"], cal["o"], co, H, seed_cov + 10)
            err_t, cov_t = d92._macro_w46_errors_and_covs(mac, p["x"], p["s"], p["o"], to, H, seed_cov + 20)
            gamma = pop.default_gamma(max(len(xf) // H, 1))
            cov_rows[rg].append({**ids, "gamma": gamma, "n_cal": len(co), "n_test": len(to),
                                 "arms": score_matched_covariances(pop, R, gamma, err_c, cov_c, err_t, cov_t)})
        if (i + 1) % 6 == 0:
            print(f"[A1/A2 Toyoshima] {i + 1}/24 recordings", flush=True)

    summary, paired, cov_matched, cov_paired = {}, {}, {}, {}
    for rg, rs in rows.items():
        cov = cov_rows[rg]
        summary[rg] = {
            "arms": d712._aggregate_by_unique_animals(rs, tuple(rs[0]["arms"]), METRICS),
            "dynamics_routes_records": {a: dict(Counter(r["mean_gates"][a]["reason"] for r in rs))
                                        for a in ("Shared", "Hierarchical")},
            "cov_routes_records": dict(Counter(r["cov_gate"]["reason"] for r in rs)),
            "mean_off_cov_on_records": sum(r["mean_gates"]["Hierarchical"]["reason"] != "supported_skill_and_stability"
                                           and r["cov_gate"]["gamma"] > 0.0 for r in rs),
            "cov_arms_on_same_mean": d712._aggregate_by_unique_animals(
                [{**r, "arms": r["cov_arms_on_same_mean"]} for r in rs], tuple(rs[0]["cov_arms_on_same_mean"]),
                ("nll_9d", "joint_9d_cov90", "log_radius_per_dim"),
            ),
        }
        paired[rg] = {
            f"{a}_minus_{b}_macro_mse": d91._paired_bootstrap_ci(
                rs, lambda r: r["arms"][a]["macro_mse"] - r["arms"][b]["macro_mse"], seed=seed + len(rg)
            ) for a, b in (("LocalOnly", "Hierarchical_Gated"), ("Hierarchical", "Hierarchical_Gated"),
                           ("Shared", "Shared_Gated"))
        }
        cov_matched[rg] = d712._aggregate_by_unique_animals(
            cov, tuple(cov[0]["arms"]), ("nll_9d", "joint_9d_cov90", "log_radius_per_dim", "mean_mahal_sq"),
        )
        cov_paired[rg] = {
            f"{a}_minus_PopCov_Shrink_nll": d91._paired_bootstrap_ci(
                cov, lambda r: r["arms"][a]["nll_9d"] - r["arms"]["PopCov_Shrink"]["nll_9d"], seed=seed + len(rg)
            ) for a in ("Local_Shrink_Diag", "Local_Shrink_Iso", "PopCov_NoCrossTime_Check")
        }
    return {
        "schema": "magi_d.a_plus_toy.v1", "firewall": "24_Toyoshima_records_21_animals_strict_LOAO",
        "source_animals": source_animals, "rows": rows, "summary_21animals": summary,
        "bootstrap_21animals_ci95": paired,
        "local_shrinkage_a2": {"rows": cov_rows, "summary_21animals": cov_matched, "bootstrap_21animals_ci95": cov_paired},
        "gates": {
            "few_shot_zero_point_loss_5H_10H": all(
                paired[rg]["Hierarchical_minus_Hierarchical_Gated_macro_mse"]["mean"] >= -1e-12
                for rg in ("5H", "10H")
            ),
            "few_shot_gain_vs_local_ci_positive_5H_10H": all(
                paired[rg]["LocalOnly_minus_Hierarchical_Gated_macro_mse"]["ci_95_lo"] > 0.0
                for rg in ("5H", "10H")
            ),
        },
    }


def run_dev(seed=SEED):
    cohorts = d2._load_cohort_records()
    if sum(map(len, cohorts.values())) != 41:
        raise ValueError("Expected exactly 41 development records")
    rows = {}
    for name, items in cohorts.items():
        for i, item in enumerate(items):
            rec = item["record"]
            H = int(rec.get("H_step", d2.h6_core.H))
            fs, fe, cs, ce, ts, te = d2._split_indices(rec["edges"], item["fold_spec"])
            if fe != cs or ce != ts:
                raise ValueError("A1 Dev-41 protocol expects a contiguous fit/cal/test split")
            views = [("Standard", fs, fe)] + [(f"{nf}H+{nc}H", ts - (nf + nc) * H, ts - nc * H)
                                              for nf, nc in DEV_WINDOWS]
            for window, a, b in views:
                p = d83._prepare_subprefix(rec, a, b, ts, ts, te)
                p.update(fs=a, fe=b, cs=b, ce=ts, ts=ts, te=te)
                args = _fit_args(p)
                yf, xf, _, _, yc, *_ = args
                sid_seed = seed + i + len(window) * 23
                gen = IntegratedMAGIDGenerator().fit(p["chart"], *args, dt=p["dt"], step_frames=H, seed=sid_seed)
                safe, stability = guard_integrated_fast_macro(gen)
                persist = StochasticPersistenceBaseline().fit(yf, yc, step_frames=H, seed=sid_seed + 1)
                cal = _prefix(p, ts)
                co, to = _select_cal_origins(b, ts, H, max_origins=10), _test_origins(p)
                diag = compute_support_diagnostics(xf, len(xf), ts - a, H)
                cal_mse = (_cal_mse(_cal_gen_mean(safe, cal, co), cal, co)
                           if stability.accepted and len(co) >= 2 else float("nan"))
                gate = decide_dynamics_gate(n_eff=diag["n_eff"], d_eff=diag["d_eff"], n_cal=len(co),
                                            stable=stability.accepted, cal_mse=cal_mse,
                                            persist_cal_mse=_cal_persist_mse(persist, cal, co))
                bat_i = _draw_gen(gen, p, to, sid_seed + 2)
                bat_p = _draw_persistence(persist, p, to, sid_seed + 1)
                bat_s = bat_p if not stability.accepted else (
                    _draw_gen(safe, p, to, sid_seed + 2) if safe is not gen else bat_i
                )
                scores = _scores({"StochPersist": bat_p, "Integrated": bat_i, "StabilityOnly": bat_s,
                                  "Dynamics_Gated": gate.select(bat_s, bat_p)}, p, to)
                rows.setdefault(window, []).append({
                    "cohort": name, "record_id": str(rec["record_id"]),
                    "fit_cal_test": [a, b, b, ts, ts, te],
                    "origins": {"cal": co.tolist(), "test": to.tolist()},
                    "gate": asdict(gate), "stability": asdict(stability), "arms": scores,
                })
        print(f"[A1 Dev] {name}: {len(items)} records", flush=True)
    return {
        "schema": "magi_d.a_plus_dev.v1", "firewall": "Dev41_only", "rows": rows,
        "summary": {win: {"n_records": len(rs), "routes": dict(Counter(r["gate"]["reason"] for r in rs)),
                          "arms": {a: {m: float(np.mean([r["arms"][a][m] for r in rs])) for m in METRICS}
                                   for a in rs[0]["arms"]}} for win, rs in rows.items()},
        "gates": {"short_prefix_routes_to_persistence": all(
            r["gate"]["reason"] == "low_fit_support" and r["arms"]["Dynamics_Gated"] == r["arms"]["StochPersist"]
            for r in rows["10H+8H"]
        )},
    }


def synthetic_evidence():
    from decoder.autonomous_realization import StochasticSlowFastMacro

    a1 = np.array([[0.8, 50.0], [0.0, 0.8]])
    a2 = np.zeros_like(a1)
    near_unit = guard_fast_var2(np.eye(2) * 0.999, a2)
    stable = guard_fast_var2(np.eye(2) * 0.6, a2)
    gen = IntegratedMAGIDGenerator()
    mac = gen.macro = StochasticSlowFastMacro(step_frames=2)
    mac.raw_params_ = mac.fast_params_ = (a1, a2, np.zeros(2))
    mac.mu_o_, mac.phi_o_ = np.zeros(2), np.ones(2)
    mac.L_o_, mac.L_blend_ = np.eye(2) * 0.1, np.eye(2) * 0.05
    mac.bridge_std_ = np.zeros(2)
    guarded, nonnormal = guard_integrated_fast_macro(gen)
    o = np.array([0.4, -0.3])
    x = o + np.array([0.0, 1.0])
    raw, safe = (
        cand.macro.rollout_macro_substepped(
            x, x, x - o, x - o, o, n_steps=12, rng=np.random.default_rng(SEED),
            stochastic=True, substep_bridge=False,
        ) for cand in (gen, guarded)
    )
    slow_diff = float(np.max(np.abs(raw[2] - safe[2])))
    amp = [max(float(np.linalg.norm(np.linalg.matrix_power(g * a1, k) @ (x - o))) for k in range(1, 13))
           for g in (1.0, nonnormal.damping)]
    return {
        "schema": "magi_d.a_plus_synthetic.v1", "nonnormal": asdict(nonnormal), "near_unit": asdict(near_unit),
        "stable": asdict(stable), "impulse_amplitude_raw_guarded": amp,
        "slow_unit_root_max_abs_diff": slow_diff, "slow_unit_root_path": safe[2][0, :, 0].tolist(),
        "gates": {
            "spectral_only_misses_nonnormal_transient": nonnormal.radius_before < 0.985 and nonnormal.gain_before > 40.0,
            "guarded_gain_and_radius_bounded": nonnormal.accepted and nonnormal.gain_after <= 4.0
            and nonnormal.radius_after <= 0.985 and amp[1] <= 4.0,
            "near_unit_damped": near_unit.accepted and near_unit.damping < 1.0,
            "admissible_fast_is_identity": stable.accepted and stable.damping == 1.0,
            "legal_slow_random_walk_unchanged": slow_diff == 0.0 and float(np.ptp(safe[2][0, :, 0])) > 0.1,
        },
    }
