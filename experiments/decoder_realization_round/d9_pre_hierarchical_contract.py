"""D9-pre: Formal Contract Verification for HierarchicalMultiAnimalTwin (Synthetic Multi-Animal Worlds)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decoder import (  # noqa: E402
    CausalHuberDecomposer,
    CausalPCAChart,
    HierarchicalBeliefState,
    HierarchicalMultiAnimalTwin,
    MultiAnimalChartAtlas,
    PopulationPriorBundle,
    SharedMacroDynamicsPrior,
)

DEFAULT_OUT_PATH = ROUND_DIR / "d9_pre_hierarchical_contract_results.json"


def _random_orth(d: int, seed: int) -> np.ndarray:
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    return Q


def _sim_macro_steps(T_steps: int, H: int, A1: np.ndarray, A2: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = np.zeros((T_steps, 3), dtype=np.float64)
    for t in range(2, T_steps):
        z[t] = z[t - 1] @ A1.T + z[t - 2] @ A2.T + rng.standard_normal(3) * 0.25
    return np.repeat(z, H, axis=0)


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261206) -> dict[str, Any]:
    t0 = time.perf_counter()
    H = 4
    dt = 0.5
    A1_pop = np.array([[0.82, -0.15, 0.0], [0.18, 0.78, 0.04], [0.0, -0.04, 0.88]], dtype=np.float64)
    A2_pop = np.array([[-0.10, 0.0, 0.0], [0.0, -0.08, 0.0], [0.0, 0.0, -0.05]], dtype=np.float64)
    A1_shift = np.array([[0.30, 0.35, 0.0], [-0.35, 0.30, 0.0], [0.0, 0.0, 0.38]], dtype=np.float64)

    master = [f"N{i:03d}" for i in range(48)]
    V_canon, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((48, 3)))

    train_atlas, train_dyn = [], []
    for k in range(8):
        rng_k = np.random.default_rng(seed + 10 + k)
        idx = sorted(rng_k.choice(48, size=34, replace=False).tolist())
        lbls = [master[i] for i in idx]
        zk = _sim_macro_steps(90, H, A1_pop, A2_pop, seed + 200 + k)
        yk = zk @ V_canon[idx].T + rng_k.standard_normal((90 * H, 34)) * 0.08
        ck = CausalPCAChart(dim=3).fit(yk[: 45 * H])
        xk = ck.project_std(ck.standardize(yk))
        Vk = ck.components_
        hk = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(xk[: 45 * H], cycle_frames=H)
        sk, ok = hk.transform(xk)
        train_atlas.append({"V": Vk, "labels": lbls})
        train_dyn.append({"V": Vk, "labels": lbls, "x": xk, "s": sk, "o": ok, "animal_id": f"Pop_{k}"})

    atlas = MultiAnimalChartAtlas(dim=3, n_gpa_iters=6).fit(train_atlas)
    aligned = []
    for td in train_dyn:
        al = atlas.align_animal(td["V"], td["labels"], mode="label_procrustes")
        R = al["R"]
        aligned.append({
            "animal_id": td["animal_id"],
            "z_x_fit": atlas.rotate_macro_sequence(td["x"], R),
            "z_s_fit": atlas.rotate_macro_sequence(td["s"], R),
            "z_o_fit": atlas.rotate_macro_sequence(td["o"], R),
        })
    dyn_prior = SharedMacroDynamicsPrior().fit_from_aligned_trajectories(aligned, step_frames=H)
    bundle = PopulationPriorBundle(atlas=atlas, dynamics_prior=dyn_prior, lambda_grid=(0.0, 4.0, 25.0, 100.0, float("inf")))

    # Test matched vs shifted individual animals across 4 seeds
    seeds = (seed, seed + 1, seed + 2, seed + 3)
    matched_pm, shifted_pm = [], []
    matched_high_ratio, shifted_low_ratio = [], []
    semigroup_diffs = []
    zero_obs_diffs = []
    ltv_rel_errs = []
    equiv_diffs = []
    roundtrip_errs = []

    for sd in seeds:
        rng_s = np.random.default_rng(sd + 500)
        idx_t = sorted(rng_s.choice(48, size=34, replace=False).tolist())
        lbl_t = [master[i] for i in idx_t]
        fs, fe, cs, ce = 0, 14 * H, 14 * H, 28 * H

        for tag, A1_true in (("matched", A1_pop), ("shifted", A1_shift)):
            z_raw = _sim_macro_steps(75, H, A1_true, A2_pop, sd + (1000 if tag == "matched" else 2000))
            y_t = z_raw @ V_canon[idx_t].T + np.random.default_rng(sd + 3000).standard_normal((75 * H, 34)) * 0.08
            chart = CausalPCAChart(dim=3).fit(y_t[fs:fe])
            y_std = chart.standardize(y_t)
            x_t = chart.project_std(y_std)
            hub = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x_t[fs:fe], cycle_frames=H)
            s_t, o_t = hub.transform(x_t)

            htwin = HierarchicalMultiAnimalTwin(
                bundle, chart, lbl_t,
                y_std[fs:fe], x_t[fs:fe], s_t[fs:fe], o_t[fs:fe],
                y_std[cs:ce], x_t[cs:ce], s_t[cs:ce], o_t[cs:ce],
                dt=dt, step_frames=H, seed=sd, noise_temp_override=1.0,
            )
            hb0 = htwin.initial_belief_at(ce, y_std[: ce + 1], x_t[: ce + 1], s_t[: ce + 1], o_t[: ce + 1])

            # Serialization check
            rt = HierarchicalBeliefState.from_dict(hb0.to_dict())
            roundtrip_errs.append(float(np.max(np.abs(rt.expected_macro_mean() - hb0.expected_macro_mean()))))

            # Zero-obs check
            hb_z, _ = htwin.assimilate_block(hb0, y_obs_block=None)
            zero_obs_diffs.append(float(np.max(np.abs(hb_z.lambda_weights - hb0.lambda_weights))))

            # Semigroup check
            sf = htwin.simulate(hb0, 6, num_samples=16, rng=np.random.default_rng(sd + 4000))
            rs = np.random.default_rng(sd + 4000)
            s1 = htwin.simulate(hb0, 3, num_samples=16, rng=rs)
            s2 = htwin.simulate(
                hb0, 3, num_samples=16, rng=rs,
                init_states=s1["end_state"], lambda_indices=s1["lambda_indices"],
                epistemic_ens_indices=s1["epistemic_ens_indices"],
            )
            semigroup_diffs.append(float(np.max(np.abs(sf["y"] - np.concatenate([s1["y"], s2["y"]], axis=1)))))

            # Law of total variance vs M=1024 MC (substep_bridge=False matches D8.0 predict_block contract)
            _, mom = htwin.predict_block(hb0)
            mc = htwin.simulate(
                hb0, 1, num_samples=1024, rng=np.random.default_rng(sd + 5000), substep_bridge=False
            )
            mc_var = np.var(mc["y"], axis=0, ddof=1)
            an_var = mom["y_var_diag"]
            rel_err = float(np.median(np.abs(an_var - mc_var) / np.maximum(an_var, 1e-6)))
            ltv_rel_errs.append(rel_err)

            # Online assimilation posterior adaptation over 15 blocks
            hb_c = hb0.copy()
            for k in range(15):
                sl = slice(ce + 1 + k * H, ce + 1 + (k + 1) * H)
                hb_c, _ = htwin.assimilate_block(hb_c, y_obs_block=y_std[sl])
            pm25 = hb_c.prior_mass(25.0)
            if tag == "matched":
                matched_pm.append(pm25)
                matched_high_ratio.append(float(np.sum(hb_c.lambda_weights[-2:])))
            else:
                shifted_pm.append(pm25)
                shifted_low_ratio.append(float(np.sum(hb_c.lambda_weights[:2])))

            if sd == seeds[0] and tag == "matched":
                Q = _random_orth(3, seed=sd + 888)
                chart_r = CausalPCAChart(dim=3)
                chart_r.mean_ = chart.mean_.copy()
                chart_r.std_ = chart.std_.copy()
                chart_r.components_ = chart.components_ @ Q
                chart_r.eigenvalues_ = chart.eigenvalues_.copy()
                ht_r = HierarchicalMultiAnimalTwin(
                    bundle, chart_r, lbl_t,
                    y_std[fs:fe], x_t[fs:fe] @ Q, s_t[fs:fe] @ Q, o_t[fs:fe] @ Q,
                    y_std[cs:ce], x_t[cs:ce] @ Q, s_t[cs:ce] @ Q, o_t[cs:ce] @ Q,
                    dt=dt, step_frames=H, seed=sd, noise_temp_override=1.0,
                )
                equiv_diffs.append(float(np.max(np.abs(Q.T @ htwin.member_twins[-1].gen.macro.raw_params_[0] @ Q - ht_r.member_twins[-1].gen.macro.raw_params_[0]))))

    summary = {
        "max_roundtrip_err": float(np.max(roundtrip_errs)),
        "max_zero_obs_lambda_diff": float(np.max(zero_obs_diffs)),
        "max_semigroup_diff": float(np.max(semigroup_diffs)),
        "mean_ltv_mc_rel_err": float(np.mean(ltv_rel_errs)),
        "max_od_equiv_diff": float(np.max(equiv_diffs)),
        "matched_prior_mass_ge25_mean": float(np.mean(matched_pm)),
        "shifted_prior_mass_ge25_mean": float(np.mean(shifted_pm)),
        "matched_high_lambda_mass": float(np.mean(matched_high_ratio)),
        "shifted_low_lambda_mass": float(np.mean(shifted_low_ratio)),
    }
    gates = {
        "serialization_and_schema_roundtrip": bool(summary["max_roundtrip_err"] < 1e-12),
        "zero_observation_invariance": bool(summary["max_zero_obs_lambda_diff"] == 0.0),
        "semigroup_segmented_bit_exact": bool(summary["max_semigroup_diff"] == 0.0),
        "law_of_total_variance_matches_mc": bool(summary["mean_ltv_mc_rel_err"] < 0.15),
        "od_gauge_equivariance": bool(summary["max_od_equiv_diff"] < 1e-10),
        "posterior_lambda_separates_matched_vs_shifted": bool(
            summary["matched_prior_mass_ge25_mean"] > summary["shifted_prior_mass_ge25_mean"]
            and summary["matched_prior_mass_ge25_mean"] > 0.40
        ),
    }

    payload = {
        "schema": "magi_d.d9_pre_hierarchical_contract.v1",
        "elapsed_s": float(time.perf_counter() - t0),
        "summary": summary,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_benchmark()
    passed = sum(1 for v in res["gates"].values() if v)
    print(f"Completed D9-pre in {res['elapsed_s']:.1f}s | Gates ({passed}/{len(res['gates'])}):", json.dumps(res["gates"], indent=1))
    print("Summary:", json.dumps(res["summary"], indent=2))
