"""MAGI v2 Phase 0 (B0): Physical-Clock & Continuous-Time Generator Harmonization Study.

Strict Boundaries:
  * Never modifies or overwrites any frozen MAGI v1 evidence (`docs/magi_v1_evidence/*`),
    does NOT modify existing v1 `decoder/` modules, and never touches `Virgin-93`.
  * Compares 5 temporal harmonization arms on equal footing:
      - B0-A: Legacy target-frame pooling (D9 historical baseline)
      - B0-B: Per-donor independent 5.0 s physical macro step
      - B0-C: Strictly causal 4.0 Hz physical resampling prior to 5.0 s pooling
      - B0-D1: Continuous-time 1st-order Hurwitz OU generator + Van Loan
      - B0-D2: Continuous-time 2nd-order position-velocity generator + Van Loan
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
D_ROUND_DIR = REPO_ROOT / "experiments" / "decoder_realization_round"
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _p in (REPO_ROOT, D_ROUND_DIR, H6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    CausalHuberDecomposer,
    CausalPCAChart,
    HierarchicalMultiAnimalTwin,
    MAGIDDigitalTwin,
    MultiAnimalChartAtlas,
    PopulationCovariancePrior,
    PopulationPriorBundle,
    StochasticSlowFastMacro,
    block_diag_orth,
)
from decoder.continuous_time_prior import (  # noqa: E402
    PhysicalClockMacroPrior,
    compute_semigroup_errors,
    van_loan_discretize,
)
from decoder.population_covariance import CHI2_9_90  # noqa: E402
from decoder.uncertainty_calibration import _select_cal_origins  # noqa: E402
import a2_local_covariance as a2_loc  # noqa: E402
import d7_1_2_toyoshima_transfer as d712  # noqa: E402
import d9_1_few_shot_digital_twin as d91  # noqa: E402
import d9_2_population_covariance_prior as d92  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "b0_physical_clock_results.json"
ARMS = ("B0-A", "B0-B", "B0-C", "B0-D1", "B0-D2")
REGIMES = ("5H", "10H", "20H", "30H", "full")


def _simulate_ct_animal(
    seed: int,
    rate_hz: float,
    duration_s: float,
    d: int = 3,
    n_channels: int = 36,
) -> dict[str, Any]:
    """Generate one synthetic multi-rate animal from a unified ground-truth CT slow-fast SDE."""
    rng = np.random.default_rng(seed)
    dt_f = 1.0 / float(rate_hz)
    n_frames = int(round(float(duration_s) * float(rate_hz)))

    # True fast damped 2nd-order system in canonical (s, v) coordinates
    K = np.diag([0.28, 0.22, 0.16][:d]) + np.array([[0.0, 0.04, -0.02], [-0.04, 0.0, 0.03], [0.02, -0.03, 0.0]])
    Gamma = np.diag([0.65, 0.55, 0.45][:d])
    F_fast = np.zeros((2 * d, 2 * d), dtype=np.float64)
    F_fast[:d, d:] = np.eye(d)
    F_fast[d:, :d] = -K
    F_fast[d:, d:] = -Gamma
    Sigma_fast = np.zeros((2 * d, 2 * d), dtype=np.float64)
    Sigma_fast[d:, d:] = np.diag([0.14, 0.12, 0.10][:d])

    # Slow OU anchor
    F_slow = -np.diag([0.04, 0.03, 0.025][:d])
    Sigma_slow = np.diag([0.015, 0.012, 0.010][:d])

    Af, _, Qf = van_loan_discretize(F_fast, Sigma_fast, dt_f)
    Ao, _, Qo = van_loan_discretize(F_slow, Sigma_slow, dt_f)
    Lf = np.linalg.cholesky(Qf + np.eye(2 * d) * 1e-10)
    Lo = np.linalg.cholesky(Qo + np.eye(d) * 1e-10)

    w_seq = np.zeros((n_frames, 2 * d), dtype=np.float64)
    o_seq = np.zeros((n_frames, d), dtype=np.float64)
    w_seq[0, :d] = rng.standard_normal(d) * 0.4
    o_seq[0] = rng.standard_normal(d) * 0.5
    for t in range(1, n_frames):
        w_seq[t] = Af @ w_seq[t - 1] + Lf @ rng.standard_normal(2 * d)
        o_seq[t] = Ao @ o_seq[t - 1] + Lo @ rng.standard_normal(d)

    z_s = w_seq[:, :d]
    z_x = z_s + o_seq

    # Random orthogonal loading + anatomical labels -> PCA frame rotation
    Q_raw, _ = np.linalg.qr(rng.standard_normal((n_channels, d)))
    R_true, _ = np.linalg.qr(rng.standard_normal((d, d)))
    y = z_x @ R_true.T @ Q_raw.T + rng.standard_normal((n_frames, n_channels)) * 0.06
    labels = [f"NEUR_{i:02d}" for i in range(n_channels)]
    return {
        "y": y,
        "labels": labels,
        "rate_hz": float(rate_hz),
        "H_step": max(4, int(round(5.0 * float(rate_hz)))),
        "n_frames": n_frames,
        "z_x_true": z_x,
        "dt_f": dt_f,
    }


def _run_synthetic_multirate_benchmark(seed: int) -> dict[str, Any]:
    """Compare B0 arms under heterogeneous donor rates (2.0-5.5 Hz) -> ZAPBench rate (1.0938 Hz)."""
    donor_rates = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5)
    donors = []
    for idx_d, rate_d in enumerate(donor_rates):
        sim = _simulate_ct_animal(seed + 100 + idx_d, rate_hz=rate_d, duration_s=280.0)
        H_d = sim["H_step"]
        fit_end = min(int(round(180.0 * rate_d)), sim["n_frames"] - 20)
        chart = CausalPCAChart(dim=3).fit(sim["y"][:fit_end])
        y_std = chart.standardize(sim["y"])
        x = chart.project_std(y_std)
        hub = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=max(H_d, 6))
        s, o = hub.transform(x)
        donors.append({
            "animal_id": f"syn_d_{idx_d}",
            "rate_hz": float(rate_d),
            "H_step": int(H_d),
            "V": chart.components_,
            "labels": sim["labels"],
            "x_fit": x[:fit_end],
            "s_fit": s[:fit_end],
            "o_fit": o[:fit_end],
        })

    atlas = MultiAnimalChartAtlas(dim=3, n_gpa_iters=6).fit([{"V": dn["V"], "labels": dn["labels"]} for dn in donors])
    aligned_donors = []
    for dn in donors:
        R_d = atlas.align_animal(dn["V"], dn["labels"], mode="label_procrustes")["R"]
        aligned_donors.append({
            "animal_id": dn["animal_id"],
            "rate_hz": dn["rate_hz"],
            "H_step": dn["H_step"],
            "z_x_fit": atlas.rotate_macro_sequence(dn["x_fit"], R_d),
            "z_s_fit": atlas.rotate_macro_sequence(dn["s_fit"], R_d),
            "z_o_fit": atlas.rotate_macro_sequence(dn["o_fit"], R_d),
        })

    target_rate = 1.0938  # ZAPBench light-sheet volume rate
    target_H = max(4, int(round(5.0 * target_rate)))  # 5 frames ~ 4.57 s
    dt_target = float(target_H) / target_rate

    priors = {
        arm: PhysicalClockMacroPrior(clock_mode=arm).fit_from_aligned_trajectories(
            aligned_donors, step_frames=target_H, target_rate_hz=target_rate,
        )
        for arm in ARMS
    }

    # Semigroup check: split interval (dt1=0.914s ZAPBench frame step, dt2=4.57s) vs naive discrete
    dt1, dt2 = 1.0 / target_rate, dt_target
    semigroup = {}
    for arm in ARMS:
        pr = priors[arm]
        if arm in ("B0-D1", "B0-D2"):
            errs = compute_semigroup_errors(pr.discretize_raw_at, dt1, dt2)
            semigroup[arm] = errs
        else:
            # Discrete priors do not define an exact sub-macro generator: compare linear power approx
            A1_r, A2_r, _ = pr.raw_params_
            d = pr.dim_
            M_5s = np.zeros((2 * d, 2 * d))
            M_5s[:d, :d] = A1_r
            M_5s[:d, d:] = A2_r
            M_5s[d:, :d] = np.eye(d)
            # Zero-order frozen 5s step vs scaled composition cannot represent arbitrary dt1+dt2
            semigroup[arm] = {
                "transition_semigroup_err": float(np.linalg.norm(M_5s @ M_5s - M_5s, ord="fro")),
                "cov_semigroup_err": None,
                "note": "discrete_fixed_grid_no_ct_semigroup",
            }

    # Transfer evaluation onto 8 unseen synthetic targets at ZAPBench 1.0938 Hz (10H prefix)
    target_rows = {arm: [] for arm in ARMS}
    local_rows = []
    for idx_t in range(8):
        tsim = _simulate_ct_animal(seed + 500 + idx_t, rate_hz=target_rate, duration_s=220.0)
        H = tsim["H_step"]
        fs, fe, cs, ce, ts, te = 0, 10 * H, 10 * H, 20 * H, 20 * H, tsim["n_frames"] - 2
        chart = CausalPCAChart(dim=3).fit(tsim["y"][fs:fe])
        y_std = chart.standardize(tsim["y"])
        x = chart.project_std(y_std)
        hub = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[fs:fe], cycle_frames=max(H, 6))
        s, o = hub.transform(x)
        p_t = {"y_std": y_std, "x": x, "s": s, "o": o, "chart": chart, "dt": tsim["dt_f"], "H": H, "fs": fs, "fe": fe, "cs": cs, "ce": ce, "ts": ts, "te": te}
        cands = np.arange(ts, te - 6 * H, H, dtype=np.int64)
        origins = cands[::max(1, cands.size // 6)][:6]
        rec_seed = seed + 900 + idx_t * 13

        for ai, arm in enumerate(ARMS):
            bundle = PopulationPriorBundle(atlas=atlas, dynamics_prior=priors[arm], lambda_grid=(0.0, 4.0, 25.0, 100.0, float("inf")))
            htwin = HierarchicalMultiAnimalTwin(
                bundle, chart, tsim["labels"],
                y_std[fs:fe], x[fs:fe], s[fs:fe], o[fs:fe],
                y_std[cs:ce], x[cs:ce], s[cs:ce], o[cs:ce],
                dt=p_t["dt"], step_frames=H, align_mode="label_procrustes", seed=rec_seed,
            )
            prior_w = htwin.prefix_prior_weights(htwin.lambda_grid, n_fit_steps=10)
            w_cal, _ = htwin.calibrate_lambda_posterior_on_cal(
                y_std[:ce], x[:ce], s[:ce], o[:ce], fit_end=fe, cal_end=ce, log_lik_temp=2.5, prior_lambda_weights=prior_w,
            )
            if ai == 0:
                local_rows.append(d91._eval_integ_w46(htwin.base_gen, p_t, origins, seed=rec_seed + 1))
            target_rows[arm].append({
                "Shared": d91._eval_integ_w46(htwin.member_gens[-1], p_t, origins, seed=rec_seed + 2),
                "Hierarchical": d91._eval_hier_w46(htwin, w_cal, p_t, origins, seed=rec_seed + 3),
            })

    summary = {
        "target_rate_hz": target_rate,
        "target_H_frames": target_H,
        "dt_target_s": dt_target,
        "donor_rates_hz": list(donor_rates),
        "semigroup_checks": semigroup,
        "donor_dispersion_and_stability": {arm: priors[arm].diagnostics_ for arm in ARMS},
        "transfer_to_1_0938hz_10h": {
            "LocalOnly": {mk: float(np.mean([r[mk] for r in local_rows])) for mk in ("macro_mse", "es_norm", "joint_9d_cov90")},
            **{
                arm: {
                    sub: {mk: float(np.mean([r[sub][mk] for r in target_rows[arm]])) for mk in ("macro_mse", "es_norm", "joint_9d_cov90")}
                    for sub in ("Shared", "Hierarchical")
                }
                for arm in ARMS
            },
        },
    }
    return summary


def _build_twin_reusing_base(
    ref_twin: HierarchicalMultiAnimalTwin,
    bundle: PopulationPriorBundle,
    x_fit: np.ndarray,
    s_fit: np.ndarray,
    o_fit: np.ndarray,
    x_cal: np.ndarray,
    s_cal: np.ndarray,
    o_cal: np.ndarray,
    seed: int,
) -> HierarchicalMultiAnimalTwin:
    """Clone base_gen from ref_twin so IntegratedMAGIDGenerator.fit() only runs once per (rec, regime)."""
    ht = copy.copy(ref_twin)
    ht.population_prior = bundle
    ht.lambda_grid = tuple(float(l) for l in bundle.lambda_grid)
    ht.member_gens = []
    ht.member_twins = []
    for lam in ht.lambda_grid:
        g_k = copy.deepcopy(ref_twin.base_gen)
        if not np.isfinite(lam):
            mac = bundle.dynamics_prior.build_hierarchical_macro(
                x_fit, s_fit, o_fit, x_cal, s_cal, o_cal,
                ht.R_align, step_frames=ht.H, mode="zero_shot", seed=seed,
            )
        else:
            mac = bundle.dynamics_prior.build_hierarchical_macro(
                x_fit, s_fit, o_fit, x_cal, s_cal, o_cal,
                ht.R_align, step_frames=ht.H, mode="hierarchical",
                prior_weight_grid=(float(lam),), seed=seed,
            )
        g_k.macro = mac
        g_k.base_macro_noise_temp_ = float(mac.noise_temp_)
        g_k.macro_cov_scale_ = 1.0
        ht.member_gens.append(g_k)
        ht.member_twins.append(MAGIDDigitalTwin(g_k))
    return ht


def _run_toyoshima_b0_loao(seed: int) -> dict[str, Any]:
    """Strict 24-record / 21-animal Toyoshima LOAO comparing all 5 B0 clock arms."""
    recs = d712._load_toyoshima_all_24()
    full_views = [{"rec": r, "p": d712._prepare_regime_view(r, "full")} for r in recs]

    local_rows: dict[str, list[dict[str, Any]]] = {rg: [] for rg in REGIMES}
    arm_rows: dict[str, dict[str, list[dict[str, Any]]]] = {arm: {rg: [] for rg in REGIMES} for arm in ARMS}
    arm_stab: dict[str, list[dict[str, float]]] = {arm: [] for arm in ARMS}
    cov_arms = ("Local_Shrink_Diag", "Local_Shrink_Iso", "PopCov_Shrink", "PopCov_Shrink_HierConformal", "PopCov_NoCrossTime_Check")
    cov_metrics = ("joint_9d_cov90", "nll_9d", "log_radius_per_dim", "mean_mahal_sq")
    cov_rows: dict[str, dict[str, list[dict[str, Any]]]] = {arm: {rg: [] for rg in REGIMES} for arm in ARMS}

    for idx_t, fv in enumerate(full_views):
        rec_t = fv["rec"]
        aid = rec_t["animal_id"]
        sid = str(rec_t["record_id"])
        H_t = int(rec_t["H_step"])
        r_t = float(rec_t["rate_hz"])
        train_fvs = [ov for ov in full_views if ov["rec"]["animal_id"] != aid]

        atlas = MultiAnimalChartAtlas(dim=3, n_gpa_iters=6).fit([
            {"V": ov["p"]["chart"].components_, "labels": ov["rec"]["labels"]} for ov in train_fvs
        ])
        aligned_train = []
        R_tr_map: dict[str, np.ndarray] = {}
        for ov in train_fvs:
            ovp = ov["p"]
            sid_o = str(ov["rec"]["record_id"])
            R_tr = atlas.align_animal(ovp["chart"].components_, ov["rec"]["labels"], mode="label_procrustes")["R"]
            R_tr_map[sid_o] = R_tr
            fs_o, fe_o = ovp["fs"], ovp["fe"]
            aligned_train.append({
                "animal_id": ov["rec"]["animal_id"],
                "rate_hz": float(ov["rec"]["rate_hz"]),
                "H_step": int(ov["rec"]["H_step"]),
                "z_x_fit": atlas.rotate_macro_sequence(ovp["x"][fs_o:fe_o], R_tr),
                "z_s_fit": atlas.rotate_macro_sequence(ovp["s"][fs_o:fe_o], R_tr),
                "z_o_fit": atlas.rotate_macro_sequence(ovp["o"][fs_o:fe_o], R_tr),
            })

        priors_fold: dict[str, PhysicalClockMacroPrior] = {}
        pop_covs_fold: dict[str, PopulationCovariancePrior] = {}
        for arm in ARMS:
            pr = PhysicalClockMacroPrior(clock_mode=arm).fit_from_aligned_trajectories(
                aligned_train, step_frames=H_t, target_rate_hz=r_t,
            )
            priors_fold[arm] = pr
            arm_stab[arm].append({
                "animal_id": aid,
                "donor_param_dispersion": float(pr.diagnostics_["donor_param_dispersion"]),
                "raw_rho": float(pr.diagnostics_["raw_rho"]),
                "raw_g12": float(pr.diagnostics_["raw_g12"]),
                "fast_rho": float(pr.diagnostics_["fast_rho"]),
                "fast_g12": float(pr.diagnostics_["fast_g12"]),
            })

            # Fit PopulationCovariancePrior for this B0 arm cleanly on training donors' cal windows
            train_err_rows: list[dict[str, Any]] = []
            for ov in train_fvs:
                ovp = ov["p"]
                sid_o = str(ov["rec"]["record_id"])
                H_o = int(ov["rec"]["H_step"])
                fs_o, fe_o, cs_o, ce_o = ovp["fs"], ovp["fe"], ovp["cs"], ovp["ce"]
                R_tr = R_tr_map[sid_o]
                # O(1) retargeting onto donor's clock for B0-B..D2 (bit-exact to refitting)
                pr_o = pr if arm == "B0-A" else pr.retarget_clock(H_o, float(ov["rec"]["rate_hz"]))
                mac_tr = pr_o.build_hierarchical_macro(
                    ovp["x"][fs_o:fe_o], ovp["s"][fs_o:fe_o], ovp["o"][fs_o:fe_o],
                    ovp["x"][cs_o:ce_o], ovp["s"][cs_o:ce_o], ovp["o"][cs_o:ce_o],
                    R_tr, step_frames=H_o, mode="zero_shot", seed=seed + int(sid_o),
                )
                c_orig = _select_cal_origins(fe_o, ce_o, H_o, max_origins=6)
                err_n, cov_n = d92._macro_w46_errors_and_covs(
                    mac_tr, ovp["x"][:ce_o], ovp["s"][:ce_o], ovp["o"][:ce_o], c_orig, H_o, seed=seed + int(sid_o) + 50, mc_draws=24,
                )
                if err_n.shape[0] > 0:
                    R_blk = block_diag_orth(R_tr, n_blocks=3)
                    train_err_rows.append({
                        "animal_id": ov["rec"]["animal_id"],
                        "errors_canon": err_n @ R_blk,
                        "emp_covs_canon": np.einsum("ij,njk,kl->nil", R_blk.T, cov_n, R_blk),
                    })
            pop_covs_fold[arm] = PopulationCovariancePrior(dim=3, n_horizons=3, min_eig=1e-4, conformal_tau=4.0).fit_from_aligned_errors(train_err_rows)

        for rg in REGIMES:
            p = fv["p"] if rg == "full" else d712._prepare_regime_view(rec_t, rg)
            fs, fe, cs, ce, ts, te = p["fs"], p["fe"], p["cs"], p["ce"], p["ts"], p["te"]
            yf, yc = p["y_std"][fs:fe], p["y_std"][cs:ce]
            n_fit_steps = max((fe - fs) // H_t, 1)
            cands = np.arange(max(ts, fs + H_t), te - 6 * H_t, H_t, dtype=np.int64)
            stride = max(1, int(np.ceil(cands.size / 6.0))) if cands.size else 1
            origins = cands[::stride][:6]
            cal_orig = _select_cal_origins(fe, ce, H_t, max_origins=10)
            rec_seed = seed + idx_t * 23 + len(rg)

            ref_twin: HierarchicalMultiAnimalTwin | None = None
            R_proc = atlas.align_animal(p["chart"].components_, rec_t["labels"], mode="label_procrustes")["R"]
            for ai, arm in enumerate(ARMS):
                pr = priors_fold[arm]
                bundle = PopulationPriorBundle(atlas=atlas, dynamics_prior=pr, lambda_grid=(0.0, 4.0, 25.0, 100.0, float("inf")))
                if ref_twin is None:
                    htwin = HierarchicalMultiAnimalTwin(
                        bundle, p["chart"], rec_t["labels"],
                        yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                        yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                        dt=p["dt"], step_frames=H_t, align_mode="label_procrustes", seed=rec_seed,
                    )
                    ref_twin = htwin
                else:
                    htwin = _build_twin_reusing_base(
                        ref_twin, bundle,
                        p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                        p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                        seed=rec_seed,
                    )
                prior_w = htwin.prefix_prior_weights(htwin.lambda_grid, n_fit_steps=n_fit_steps)
                w_cal, cal_diag = htwin.calibrate_lambda_posterior_on_cal(
                    p["y_std"][:ce], p["x"][:ce], p["s"][:ce], p["o"][:ce],
                    fit_end=fe, cal_end=ce, log_lik_temp=2.5, prior_lambda_weights=prior_w,
                )
                if ai == 0:
                    local_rows[rg].append({
                        "record_id": sid,
                        "animal_id": aid,
                        "arms": {"LocalOnly": d91._eval_integ_w46(htwin.base_gen, p, origins, seed=rec_seed + 2)},
                    })
                arm_rows[arm][rg].append({
                    "record_id": sid,
                    "animal_id": aid,
                    "prior_mass_25": float(cal_diag["prior_mass_25"]),
                    "arms": {
                        "Shared": d91._eval_integ_w46(htwin.member_gens[-1], p, origins, seed=rec_seed + 3),
                        "Hierarchical": d91._eval_hier_w46(htwin, w_cal, p, origins, seed=rec_seed + 4),
                    },
                })

                # D9.2 + A2 matched covariance cross-time check on this arm's hierarchical mean
                mac_hi = pr.build_hierarchical_macro(
                    p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                    p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                    R_proc, step_frames=H_t, mode="hierarchical", seed=rec_seed + 10,
                )
                err_cal, cov_cal = d92._macro_w46_errors_and_covs(mac_hi, p["x"][:ce], p["s"][:ce], p["o"][:ce], cal_orig, H_t, seed=rec_seed + 11)
                err_te, cov_te = d92._macro_w46_errors_and_covs(mac_hi, p["x"], p["s"], p["o"], origins, H_t, seed=rec_seed + 12)
                pop_c = pop_covs_fold[arm]
                gamma = pop_c.default_gamma(n_fit_steps, prior_ess=20.0)
                matched = a2_loc.score_matched_covariances(pop_c, R_proc, gamma, err_cal, cov_cal, err_te, cov_te)
                cov_rows[arm][rg].append({"record_id": sid, "animal_id": aid, "arms": matched})

        if (idx_t + 1) % 6 == 0:
            print(
                f"[B0-Toyoshima] {idx_t + 1:2d}/24 sid={sid:<2} | 10H HierMSE: "
                + " ".join(f"{a}={arm_rows[a]['10H'][-1]['arms']['Hierarchical']['macro_mse']:.3f}" for a in ARMS),
                flush=True,
            )

    t_metrics = ("macro_mse", "es_norm", "std_ratio", "joint_9d_cov90", "vs_05")
    regime_summary: dict[str, Any] = {}
    for rg in REGIMES:
        loc_agg = d712._aggregate_by_unique_animals(local_rows[rg], ("LocalOnly",), t_metrics)["LocalOnly"]
        arm_aggs = {
            arm: d712._aggregate_by_unique_animals(arm_rows[arm][rg], ("Shared", "Hierarchical"), t_metrics)
            for arm in ARMS
        }
        cov_aggs = {
            arm: d712._aggregate_by_unique_animals(cov_rows[arm][rg], cov_arms, cov_metrics)
            for arm in ARMS
        }
        boot_vs_loc = {
            arm: d91._paired_bootstrap_ci(
                [
                    {"animal_id": lr["animal_id"], "loc_mse": lr["arms"]["LocalOnly"]["macro_mse"], "arm_mse": ar["arms"]["Hierarchical"]["macro_mse"]}
                    for lr, ar in zip(local_rows[rg], arm_rows[arm][rg])
                ],
                lambda r: r["loc_mse"] - r["arm_mse"],
                seed=seed + len(rg),
            )
            for arm in ARMS
        }
        boot_vs_b0a = {
            arm: d91._paired_bootstrap_ci(
                [
                    {"animal_id": a0["animal_id"], "a0_mse": a0["arms"]["Hierarchical"]["macro_mse"], "ak_mse": ak["arms"]["Hierarchical"]["macro_mse"]}
                    for a0, ak in zip(arm_rows["B0-A"][rg], arm_rows[arm][rg])
                ],
                lambda r: r["a0_mse"] - r["ak_mse"],
                seed=seed + 100 + len(rg),
            )
            for arm in ARMS if arm != "B0-A"
        }
        boot_nocrosstime = {
            arm: d92._paired_bootstrap_ci(
                cov_rows[arm][rg],
                lambda r: r["arms"]["PopCov_NoCrossTime_Check"]["nll_9d"] - r["arms"]["PopCov_Shrink"]["nll_9d"],
                seed=seed + 200 + len(rg),
            )
            for arm in ARMS
        }
        boot_diag_vs_pop = {
            arm: d92._paired_bootstrap_ci(
                cov_rows[arm][rg],
                lambda r: r["arms"]["Local_Shrink_Diag"]["nll_9d"] - r["arms"]["PopCov_Shrink"]["nll_9d"],
                seed=seed + 300 + len(rg),
            )
            for arm in ARMS
        }
        regime_summary[rg] = {
            "LocalOnly": loc_agg,
            "arms": arm_aggs,
            "cov_arms": cov_aggs,
            "bootstrap_local_minus_hier_mse": boot_vs_loc,
            "bootstrap_b0a_minus_arm_hier_mse": boot_vs_b0a,
            "bootstrap_nocrosstime_minus_popcov_nll": boot_nocrosstime,
            "bootstrap_diag_minus_popcov_nll": boot_diag_vs_pop,
        }

    # Equal-weight across 21 animals for stability/dispersion
    stab_summary: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        by_a: dict[str, list[dict[str, float]]] = {}
        for r in arm_stab[arm]:
            by_a.setdefault(str(r["animal_id"]), []).append(r)
        stab_summary[arm] = {
            k: float(np.mean([float(np.mean([x[k] for x in v])) for v in by_a.values()]))
            for k in ("donor_param_dispersion", "raw_rho", "raw_g12", "fast_rho", "fast_g12")
        }

    return {
        "n_recordings": 24,
        "n_unique_animals": 21,
        "stability_and_dispersion": stab_summary,
        "by_regime": regime_summary,
    }


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261207) -> dict[str, Any]:
    t0 = time.perf_counter()
    ct_src = (REPO_ROOT / "decoder" / "continuous_time_prior.py").read_bytes()
    proto_sha = hashlib.sha256(ct_src).hexdigest()
    print(f"[B0-Clock] continuous_time_prior_sha256={proto_sha[:16]}", flush=True)

    part1 = _run_synthetic_multirate_benchmark(seed=seed)
    part2 = _run_toyoshima_b0_loao(seed=seed)

    br10 = part2["by_regime"]["10H"]
    sg_d1 = part1["semigroup_checks"]["B0-D1"]
    sg_d2 = part1["semigroup_checks"]["B0-D2"]
    gates = {
        "ct_semigroup_exact_for_d1_and_d2": bool(
            sg_d1["transition_semigroup_err"] < 1e-11
            and sg_d1["cov_semigroup_err"] < 1e-11
            and sg_d2["transition_semigroup_err"] < 1e-11
            and sg_d2["cov_semigroup_err"] < 1e-11
        ),
        "harmonized_b0b_or_ct_reduces_donor_dispersion": bool(
            part2["stability_and_dispersion"]["B0-B"]["donor_param_dispersion"]
            <= part2["stability_and_dispersion"]["B0-A"]["donor_param_dispersion"]
            or part1["donor_dispersion_and_stability"]["B0-C"]["donor_param_dispersion"]
            < part1["donor_dispersion_and_stability"]["B0-A"]["donor_param_dispersion"]
        ),
        "toyoshima_10h_few_shot_transfer_preserved_all_harmonized_arms": bool(
            all(br10["bootstrap_local_minus_hier_mse"][a]["ci_95_lo"] > 0.0 for a in ("B0-B", "B0-C", "B0-D1", "B0-D2"))
        ),
        "toyoshima_popcov_crosstime_nll_gain_preserved_short": bool(
            all(
                part2["by_regime"][rg]["bootstrap_nocrosstime_minus_popcov_nll"][a]["ci_95_lo"] > 0.0
                for rg in ("5H", "10H", "20H", "30H")
                for a in ("B0-B", "B0-C", "B0-D2")
            )
        ),
    }

    payload = {
        "schema": "magi_v2.b0_physical_clock_study.v1",
        "elapsed_s": float(time.perf_counter() - t0),
        "continuous_time_prior_sha256": proto_sha,
        "part1_synthetic_multirate": part1,
        "part2_toyoshima_loao": part2,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    passed = sum(1 for v in gates.values() if v)
    print(f"\nCompleted B0 Study in {payload['elapsed_s']:.1f}s | Gates ({passed}/{len(gates)}): {json.dumps(gates, indent=1)}", flush=True)
    return payload


if __name__ == "__main__":
    run_benchmark()
