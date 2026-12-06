"""Virgin-93 Single-Shot Locked External Confirmation (Zero-Tuning Protocol).

Strictly evaluates the frozen MAGI-D / Phase D system across the 93 previously untouched
spontaneous HF cohorts (`b3 = 0`: Nejatbakhsh2020, Flavell2023, Dag2023, Uzel2022, Kaplan2020):

  * Pre-run Provenance & SHA-256 Lock BEFORE loading any Virgin-93 calcium array:
      - Verifies exact count n=93 across the 5 virgin origins.
      - Verifies zero overlap against the 177 frozen Dev+External manifest rows.
      - Computes pre-run SHA-256 lock across all frozen `decoder/*.py` modules,
        selector/D9 hyperparameters, Dev+Ext manifest, and sorted Virgin-93 manifest metadata.
  * Track 1 (D8.2 + D8.3 Open-Loop Forecast Calibration): Standard & Compact fold=2 W_46.
  * Track 2 (D8.6 Blackout Interruption & Recovery): Standard fold=2 `blackout_60s` 3-arm.
  * Track 3 (D9.1 + D9.2 Short-Prefix 10H Hierarchical LORO): On label-rich virgin cohorts
      (`Nejatbakhsh2020`, `Flavell2023`, `Dag2023`), excluding same `source_group` container
      (`D7-pre` sequential-container LORO boundary caveat explicitly documented).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    CausalHuberDecomposer,
    CausalPCAChart,
    DataSupportModelSelector,
    HierarchicalMultiAnimalTwin,
    MultiAnimalChartAtlas,
    PopulationCovariancePrior,
    PopulationPriorBundle,
    SharedMacroDynamicsPrior,
    block_diag_orth,
)
from decoder.multi_animal import _unique_label_positions  # noqa: E402
from decoder.population_covariance import CHI2_9_90  # noqa: E402
from decoder.uncertainty_calibration import _select_cal_origins  # noqa: E402
import batch3_data as b3  # noqa: E402
from batch3_scoring import select_origins  # noqa: E402
import d2_orthogonal_coupled_residual as d2  # noqa: E402
import d7_1_2_toyoshima_transfer as d712  # noqa: E402
import d8_locked_external_replication as d8_ext  # noqa: E402
import d9_1_few_shot_digital_twin as d91  # noqa: E402
import d9_2_population_covariance_prior as d92  # noqa: E402

VIRGIN_ORIGINS = ("Nejatbakhsh2020", "Flavell2023", "Dag2023", "Uzel2022", "Kaplan2020")
LABEL_RICH_ORIGINS = ("Nejatbakhsh2020", "Flavell2023", "Dag2023")
DEFAULT_OUT_PATH = ROUND_DIR / "d9_virgin93_locked_results.json"


def _compute_virgin_lock(
    selector: DataSupportModelSelector,
    dev_ext_manifest: Mapping[str, Any],
    virgin_meta_rows: Sequence[Mapping[str, str]],
    seed: int,
) -> dict[str, Any]:
    decoder_files = sorted((REPO_ROOT / "decoder").glob("*.py"))
    file_hashes = {
        p.relative_to(REPO_ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in decoder_files
    }
    selector_spec = {
        "rho_low": selector.rho_low,
        "rho_high": selector.rho_high,
        "min_cal_origins_high": selector.min_cal_origins_high,
        "max_cond_high": selector.max_cond_high,
        "fold": 2,
        "mc_draws": 32,
        "seed": int(seed),
    }
    d9_spec = {
        "lambda_grid": [0.0, 4.0, 25.0, 100.0, "inf"],
        "log_lik_temp": 2.5,
        "prefix_n_steps": 10,
        "cal_steps": 10,
        "min_eig": 1e-4,
        "conformal_tau": 4.0,
        "loro_label_rich_origins": list(LABEL_RICH_ORIGINS),
        "loro_boundary": "source_group_container_exclusion_D7pre_caveat",
        "loro_scope": "within_origin_container_exclusion_with_physical_5s_step_resampling",
    }
    lock_obj = {
        "decoder_file_hashes": file_hashes,
        "selector_spec": selector_spec,
        "d9_spec": d9_spec,
        "dev_ext_manifest_sha256": str(b3.canonical_sha256(dev_ext_manifest)),
        "virgin_manifest_rows": list(virgin_meta_rows),
    }
    digest = hashlib.sha256(json.dumps(lock_obj, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()
    return {
        "lock_sha256": digest,
        "n_decoder_files_frozen": len(file_hashes),
        "decoder_file_hashes": file_hashes,
        "selector_spec": selector_spec,
        "d9_spec": d9_spec,
        "dev_ext_manifest_sha256": lock_obj["dev_ext_manifest_sha256"],
    }


def _load_virgin_hf_record(source_row: Mapping[str, str]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Build Batch3-compatible HF view + metadata for an unseen Virgin-93 record cleanly."""
    sid = str(source_row["sample_id"])
    origin = str(source_row["origin"])
    rate_hz = float(source_row["rate_hz"])
    calcium_path = b3.HF_ROOT / "calcium" / f"{sid}.npy"
    mask_path = b3.HF_ROOT / "calcium_mask" / f"{sid}.npy"
    id_path = b3.HF_ROOT / "calcium_ids" / f"{sid}.txt"

    arr_ct = np.load(calcium_path, allow_pickle=False)
    mask_ct = np.load(mask_path, allow_pickle=False) if mask_path.is_file() else None
    raw_channels, frames = int(arr_ct.shape[0]), int(arr_ct.shape[1])
    step = b3._physical_step(rate_hz)
    _, block_frames, standard_edges = b3._uniform_block_edges(frames, rate_hz)
    standard_units = int(standard_edges.size - 1)
    _, compact_units, compact_edges = b3._compact_edges(frames, rate_hz)

    labels_all = id_path.read_text(encoding="utf-8").splitlines() if id_path.is_file() else []
    if len(labels_all) != raw_channels:
        labels_all = [""] * raw_channels

    standard_folds = {
        str(f): (
            b3._fold_support(standard_edges, b3._standard_fold_spec(f, standard_units), step, rate_hz)
            if standard_units >= 8 + 2 * f
            else b3._unsupported_fold("too few 60s blocks for this fold")
        )
        for f in b3.FOLDS
    }
    standard_supported = bool(standard_units > 12 and all(v["supported"] for v in standard_folds.values()))
    std_reason = "" if standard_supported else "insufficient_60s_blocks"
    y_full = np.asarray(arr_ct.T, dtype=np.float64)
    y_standard = None
    standard_keep = None
    if standard_supported:
        try:
            screen_end = int(standard_edges[6])
            standard_keep = b3._standard_hf_keep_mask(arr_ct, screen_end, mask_ct)
            if int(np.count_nonzero(standard_keep)) < b3.MIN_CHANNELS:
                raise b3.ManifestSupportError("too_few_standard_channels")
            y_cand = np.asarray(y_full[:, standard_keep], dtype=np.float64)
            if not np.isfinite(y_cand).all():
                raise b3.ManifestSupportError("nonfinite_standard_channels")
            y_standard = y_cand
        except b3.ManifestSupportError as exc:
            standard_supported = False
            std_reason = str(exc)

    compact_folds = {
        str(f): (
            b3._fold_support(compact_edges, b3._compact_fold_spec(f, compact_units), step, rate_hz)
            if compact_units >= 30 + 8 * f
            else b3._unsupported_fold("too few H units for this fold")
        )
        for f in b3.FOLDS
    }
    compact_supported = bool(compact_units >= b3.MIN_COMPACT_UNITS and all(v["supported"] for v in compact_folds.values()))
    cmp_reason = "" if compact_supported else f"insufficient_compact_H_units({compact_units})"
    y_compact = None
    compact_keep = None
    if compact_supported:
        try:
            compact_keep = b3._compact_keep_mask(arr_ct, step, mask_ct)
            y_compact, _ = b3._causal_compact_matrix(y_full, compact_keep, step)
        except b3.ManifestSupportError as exc:
            compact_supported = False
            cmp_reason = str(exc)

    cohort = f"HF_{origin}"
    source_group = b3._hf_container(origin, str(source_row.get("source_series", "")), sid)
    rm = {
        "record_key": f"hf_activity::{sid}",
        "sample_id": sid,
        "cohort": cohort,
        "source_origin": origin,
        "source_group": source_group,
        "tier": "virgin_external",
        "standard": bool(standard_supported),
        "compact": bool(compact_supported),
        "observed_180": bool(standard_supported and bool(standard_folds["2"].get("observed_180_eligible", False))),
        "standard_reason": std_reason,
        "compact_reason": cmp_reason,
        "frames": frames,
        "rate_hz": rate_hz,
        "H_step": int(step),
        "standard_n_units": int(standard_units),
        "compact_n_units": int(compact_units),
        "support": {
            "standard": {"supported": bool(standard_supported), "folds": standard_folds},
            "compact": {"supported": bool(compact_supported), "folds": compact_folds},
        },
    }
    if not standard_supported and not compact_supported:
        return None, rm

    rec = {
        "record_id": rm["record_key"],
        "record_key": rm["record_key"],
        "sample_id": sid,
        "cohort": cohort,
        "source_origin": origin,
        "source_group": source_group,
        "rate_hz": rate_hz,
        "dt": 1.0 / rate_hz,
        "H_step": int(step),
        "step_seconds": float(step / rate_hz),
        "half_period": float("inf"),
        "periodic_driver": False,
        "u_nom": np.zeros(frames, dtype=np.float64),
        "standard": bool(standard_supported),
        "compact": bool(compact_supported),
        "observed_180": bool(rm["observed_180"]),
        "standard_n_units": int(standard_units),
        "compact_n_units": int(compact_units),
        "cycle_frames_standard": int(block_frames),
        "cycle_frames_compact": int(block_frames),
        "edges_standard": standard_edges,
        "edges_compact": compact_edges,
        "y_standard": y_standard,
        "y_compact": y_compact,
        "compact_labels": [labels_all[i] for i, k in enumerate(compact_keep) if k] if compact_keep is not None else [],
        "standard_labels": [labels_all[i] for i, k in enumerate(standard_keep) if k] if standard_keep is not None else [],
        "support": rm["support"],
    }
    return rec, rm


def _prepare_short_10h_view(rec: Mapping[str, Any]) -> dict[str, Any] | None:
    """Prepare causal compact-fold=2 10H short-prefix view (10H fit / 10H cal / 8H test)."""
    if not bool(rec.get("compact")):
        return None
    view, fold_spec = b3.fold_record(rec, "compact", fold=2)
    p_full = d2._prepare_record(view, fold_spec)
    H = int(view["H_step"])
    dt = float(p_full["dt"])
    y = np.asarray(view["y"], dtype=np.float64)
    ts, te = int(p_full["test_start"]), int(p_full["test_end"])
    ce = ts
    fe = ce - 10 * H
    cs = fe
    fs = fe - 10 * H
    if fs < H:
        return None
    chart = CausalPCAChart(dim=3).fit(y[fs:fe])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    eff_cyc = max((fe - fs) // 3, H)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[fs:fe], cycle_frames=eff_cyc)
    s, o = huber.transform(x)
    return {
        "rec": rec,
        "labels": list(rec["compact_labels"]),
        "p_full": p_full,
        "p_short": {"y_std": y_std, "x": x, "s": s, "o": o, "chart": chart, "dt": dt, "H": H, "fs": fs, "fe": fe, "cs": cs, "ce": ce, "ts": ts, "te": te},
    }


def _resample_macro_to_step(arr: np.ndarray, H_src: int, H_dst: int) -> np.ndarray:
    """Resample macro sequence along time so H_src maps onto H_dst (~5.0s physical step)."""
    if int(H_src) == int(H_dst) or arr.shape[0] < 2:
        return np.asarray(arr, dtype=np.float64)
    T = int(arr.shape[0])
    new_len = max(int(round(T * float(H_dst) / float(max(int(H_src), 1)))), int(H_dst) + 4)
    x_old = np.arange(T, dtype=np.float64)
    x_new = np.linspace(0.0, float(T - 1), new_len, dtype=np.float64)
    out = np.empty((new_len, arr.shape[1]), dtype=np.float64)
    for j in range(arr.shape[1]):
        out[:, j] = np.interp(x_new, x_old, arr[:, j])
    return out


def _run_track3_d9_loro(loaded_records: Sequence[Mapping[str, Any]], seed: int) -> dict[str, Any]:
    """Run 10H short-prefix Hierarchical LORO (D9.1 + D9.2) on label-rich virgin cohorts."""
    views = []
    skipped_label_rich = []
    for rec in loaded_records:
        if rec["source_origin"] not in LABEL_RICH_ORIGINS:
            continue
        v = _prepare_short_10h_view(rec)
        if v is None:
            skipped_label_rich.append(str(rec["record_key"]))
        else:
            views.append(v)

    by_cohort: dict[str, list[dict[str, Any]]] = {}
    d91_rows: list[dict[str, Any]] = []
    d92_rows: list[dict[str, Any]] = []

    for idx_t, fv in enumerate(views):
        rec_t = fv["rec"]
        sg_t = str(rec_t["source_group"])
        sid = str(rec_t["sample_id"])
        origin = str(rec_t["source_origin"])
        cohort = str(rec_t["cohort"])
        p_s = fv["p_short"]
        H = int(p_s["H"])
        fs, fe, cs, ce, ts, te = p_s["fs"], p_s["fe"], p_s["cs"], p_s["ce"], p_s["ts"], p_s["te"]
        yf, yc = p_s["y_std"][fs:fe], p_s["y_std"][cs:ce]

        within_vs = [
            ov for ov in views
            if ov["rec"]["source_origin"] == origin and str(ov["rec"]["source_group"]) != sg_t
        ]
        train_vs = within_vs if len(within_vs) >= 2 else [
            ov for ov in views if str(ov["rec"]["source_group"]) != sg_t
        ]
        atlas_inputs = [
            {"V": ov["p_full"]["chart"].components_, "labels": ov["labels"]}
            for ov in train_vs
            if len(_unique_label_positions(ov["labels"])) >= 3
        ]
        if not atlas_inputs:
            skipped_label_rich.append(str(rec_t["record_key"]))
            continue
        atlas = MultiAnimalChartAtlas(dim=3, n_gpa_iters=6).fit(atlas_inputs)
        aligned_train = []
        R_tr_map: dict[str, np.ndarray] = {}
        for ov in train_vs:
            ovp = ov["p_full"]
            H_o = int(ov["rec"]["H_step"])
            R_tr = atlas.align_animal(ovp["chart"].components_, ov["labels"], mode="label_procrustes")["R"]
            R_tr_map[str(ov["rec"]["sample_id"])] = R_tr
            fs_o, fe_o = int(ovp["fit_start"]), int(ovp["fit_end"])
            aligned_train.append({
                "animal_id": str(ov["rec"]["source_group"]),
                "z_x_fit": _resample_macro_to_step(atlas.rotate_macro_sequence(ovp["x"][fs_o:fe_o], R_tr), H_o, H),
                "z_s_fit": _resample_macro_to_step(atlas.rotate_macro_sequence(ovp["s"][fs_o:fe_o], R_tr), H_o, H),
                "z_o_fit": _resample_macro_to_step(atlas.rotate_macro_sequence(ovp["o"][fs_o:fe_o], R_tr), H_o, H),
            })
        prior_loro = SharedMacroDynamicsPrior().fit_from_aligned_trajectories(aligned_train, step_frames=H)
        bundle = PopulationPriorBundle(
            atlas=atlas,
            dynamics_prior=prior_loro,
            lambda_grid=(0.0, 4.0, 25.0, 100.0, float("inf")),
        )

        # D9.2 canonical population covariance prior on training containers' cal windows
        train_err_rows: list[dict[str, Any]] = []
        for ov in train_vs:
            ovp = ov["p_full"]
            H_o = int(ov["rec"]["H_step"])
            fs_o, fe_o, cs_o, ce_o = int(ovp["fit_start"]), int(ovp["fit_end"]), int(ovp["cal_start"]), int(ovp["cal_end"])
            R_tr = R_tr_map[str(ov["rec"]["sample_id"])]
            mac_tr = prior_loro.build_hierarchical_macro(
                ovp["x"][fs_o:fe_o], ovp["s"][fs_o:fe_o], ovp["o"][fs_o:fe_o],
                ovp["x"][cs_o:ce_o], ovp["s"][cs_o:ce_o], ovp["o"][cs_o:ce_o],
                R_tr, step_frames=H_o, mode="zero_shot", seed=seed + idx_t,
            )
            c_orig = d92._select_cal_origins(fe_o, ce_o, H_o, max_origins=6)
            err_n, cov_n = d92._macro_w46_errors_and_covs(
                mac_tr, ovp["x"][:ce_o], ovp["s"][:ce_o], ovp["o"][:ce_o], c_orig, H_o, seed=seed + idx_t + 7,
            )
            if err_n.shape[0] > 0:
                R_blk = block_diag_orth(R_tr, n_blocks=3)
                train_err_rows.append({
                    "animal_id": str(ov["rec"]["source_group"]),
                    "errors_canon": err_n @ R_blk,
                    "emp_covs_canon": np.einsum("ij,njk,kl->nil", R_blk.T, cov_n, R_blk),
                })
        pop_cov = PopulationCovariancePrior(dim=3, n_horizons=3, min_eig=1e-4, conformal_tau=4.0).fit_from_aligned_errors(train_err_rows)

        cands = np.arange(ts, te - 6 * H, H, dtype=np.int64)
        if cands.size == 0:
            continue
        origins = cands[:6]
        rec_seed = seed + 5000 + idx_t * 17

        htwin = HierarchicalMultiAnimalTwin(
            bundle, p_s["chart"], fv["labels"],
            yf, p_s["x"][fs:fe], p_s["s"][fs:fe], p_s["o"][fs:fe],
            yc, p_s["x"][cs:ce], p_s["s"][cs:ce], p_s["o"][cs:ce],
            dt=p_s["dt"], step_frames=H, align_mode="label_procrustes", seed=rec_seed,
        )
        prior_w = htwin.prefix_prior_weights(htwin.lambda_grid, n_fit_steps=10)
        w_cal, cal_diag = htwin.calibrate_lambda_posterior_on_cal(
            p_s["y_std"][:ce], p_s["x"][:ce], p_s["s"][:ce], p_s["o"][:ce],
            fit_end=fe, cal_end=ce, log_lik_temp=2.5, prior_lambda_weights=prior_w,
        )
        arms_d91 = {
            "StochPersist": d712._eval_persist_w46(yf, yc, p_s, origins, seed=rec_seed + 1),
            "LocalOnly": d91._eval_integ_w46(htwin.base_gen, p_s, origins, seed=rec_seed + 2),
            "Shared": d91._eval_integ_w46(htwin.member_gens[-1], p_s, origins, seed=rec_seed + 3),
            "Hierarchical": d91._eval_hier_w46(htwin, w_cal, p_s, origins, seed=rec_seed + 4),
        }
        d91_row = {
            "record_key": str(rec_t["record_key"]),
            "cohort": cohort,
            "animal_id": sg_t,
            "prior_mass_25": float(cal_diag["prior_mass_25"]),
            "expected_log_lambda": float(cal_diag["expected_log_lambda"]),
            "arms": arms_d91,
        }
        d91_rows.append(d91_row)

        # D9.2 9D joint uncertainty evaluation
        R_proc = atlas.align_animal(p_s["chart"].components_, fv["labels"], mode="label_procrustes")["R"]
        mac_hi = prior_loro.build_hierarchical_macro(
            p_s["x"][fs:fe], p_s["s"][fs:fe], p_s["o"][fs:fe],
            p_s["x"][cs:ce], p_s["s"][cs:ce], p_s["o"][cs:ce],
            R_proc, step_frames=H, mode="hierarchical", seed=rec_seed + 5,
        )
        cal_orig = _select_cal_origins(fe, ce, H, max_origins=6)
        err_cal, cov_cal = d92._macro_w46_errors_and_covs(mac_hi, p_s["x"][:ce], p_s["s"][:ce], p_s["o"][:ce], cal_orig, H, seed=rec_seed + 6)
        err_te, cov_te = d92._macro_w46_errors_and_covs(mac_hi, p_s["x"], p_s["s"], p_s["o"], origins, H, seed=rec_seed + 7)
        local_q90_emp, _ = d92._local_conformal_q90(err_cal, cov_cal)
        gamma = pop_cov.default_gamma(10, prior_ess=20.0)
        cov_cal_sh = (
            np.stack([pop_cov.shrink_covariance(cov_cal[i], R_proc, gamma=gamma) for i in range(cov_cal.shape[0])], axis=0)
            if cov_cal.shape[0] > 0
            else np.zeros((0, 9, 9), dtype=np.float64)
        )
        s_cal = pop_cov.causal_scale_from_cal(err_cal, cov_cal_sh)
        cov_cal_sh_sc = cov_cal_sh * s_cal
        local_q90_sh, n_cal_sh = d92._local_conformal_q90(err_cal, cov_cal_sh_sc)
        cov_sh = np.stack([pop_cov.shrink_covariance(cov_te[i], R_proc, gamma=gamma) for i in range(cov_te.shape[0])], axis=0) * s_cal
        thr_hier = pop_cov.hierarchical_conformal_threshold(local_q90_sh, n_cal_sh, gamma=gamma)
        thr_loc = float(local_q90_emp) if local_q90_emp is not None else CHI2_9_90

        arms_d92 = {
            "Local_Emp9D_Chi2": pop_cov.score_9d_predictions(err_te, cov_te, CHI2_9_90),
            "Local_Conformal9D": pop_cov.score_9d_predictions(err_te, cov_te, thr_loc),
            "PopCov_Shrink_Chi2": pop_cov.score_9d_predictions(err_te, cov_sh, CHI2_9_90),
            "PopCov_Shrink_HierConformal": pop_cov.score_9d_predictions(err_te, cov_sh, thr_hier),
        }
        d92_row = {"record_key": str(rec_t["record_key"]), "cohort": cohort, "animal_id": sg_t, "arms": arms_d92}
        d92_rows.append(d92_row)
        by_cohort.setdefault(cohort, []).append({"d91": d91_row, "d92": d92_row})

        if idx_t == 0 or (idx_t + 1) % 15 == 0 or idx_t + 1 == len(views):
            print(
                f"[Virgin-Track3-D9 10H] {idx_t + 1:2d}/{len(views)} {sid:<22s} | "
                f"HierES={arms_d91['Hierarchical']['es_norm']:.3f} vs LocES={arms_d91['LocalOnly']['es_norm']:.3f} | "
                f"Pop9D={arms_d92['PopCov_Shrink_HierConformal']['joint_9d_cov90']:.2f}",
                flush=True,
            )

    def _agg_d91(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return d712._aggregate_by_unique_animals(sub, ("StochPersist", "LocalOnly", "Shared", "Hierarchical"), ("macro_mse", "es_norm", "std_ratio", "joint_9d_cov90", "vs_05"))

    def _agg_d92(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return d712._aggregate_by_unique_animals(sub, ("Local_Emp9D_Chi2", "Local_Conformal9D", "PopCov_Shrink_Chi2", "PopCov_Shrink_HierConformal"), ("joint_9d_cov90", "nll_9d", "log_radius_per_dim", "mean_mahal_sq"))

    return {
        "n_evaluated": len(views),
        "skipped_label_rich": skipped_label_rich,
        "loro_boundary_caveat": "D7-pre container-sequential source_group exclusion; biological animal identity across separate source_series is not independently verified",
        "d91_10h_overall": _agg_d91(d91_rows),
        "d92_10h_overall": _agg_d92(d92_rows),
        "by_cohort": {
            c: {
                "n_records": len(items),
                "d91_10h": _agg_d91([it["d91"] for it in items]),
                "d92_10h": _agg_d92([it["d92"] for it in items]),
            }
            for c, items in sorted(by_cohort.items())
        },
        "d91_bootstrap_vs_local_es": d91._paired_bootstrap_ci(
            d91_rows, lambda r: r["arms"]["LocalOnly"]["es_norm"] - r["arms"]["Hierarchical"]["es_norm"]
        ),
        "d92_bootstrap_cov_gain": d92._paired_bootstrap_ci(
            d92_rows, lambda r: r["arms"]["PopCov_Shrink_HierConformal"]["joint_9d_cov90"] - r["arms"]["Local_Emp9D_Chi2"]["joint_9d_cov90"]
        ),
    }


def run_virgin93_locked_confirmation(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261207) -> dict[str, Any]:
    t0 = time.perf_counter()
    hf_rows = b3._hf_manifest()
    virgin_meta_rows = sorted(
        (r for r in hf_rows.values() if str(r.get("origin", "")) in VIRGIN_ORIGINS),
        key=lambda r: (str(r["origin"]), str(r["sample_id"])),
    )
    if len(virgin_meta_rows) != 93:
        raise RuntimeError(f"Expected 93 Virgin HF records, found {len(virgin_meta_rows)}")

    dev_ext_manifest = b3.build_manifest(include_hashes=False)
    existing_sids = {str(r["sample_id"]) for r in dev_ext_manifest["records"]}
    virgin_sids = [str(r["sample_id"]) for r in virgin_meta_rows]
    overlap = sorted(existing_sids & set(virgin_sids))
    if overlap:
        raise RuntimeError(f"Provenance leak! Virgin overlaps existing manifest: {overlap[:5]}")

    selector = DataSupportModelSelector(rho_low=0.55, rho_high=1.05, min_cal_origins_high=4, max_cond_high=40.0)
    lock_info = _compute_virgin_lock(selector, dev_ext_manifest, virgin_meta_rows, seed=seed)
    print(
        f"[D9-VIRGIN93 LOCKED] lock={lock_info['lock_sha256'][:16]} | n_virgin=93 | overlap=0",
        flush=True,
    )

    loaded_recs: list[dict[str, Any]] = []
    meta_by_key: dict[str, dict[str, Any]] = {}
    support_audit: list[dict[str, Any]] = []
    for row in virgin_meta_rows:
        rec, rm = _load_virgin_hf_record(row)
        support_audit.append({
            "sample_id": rm["sample_id"],
            "cohort": rm["cohort"],
            "frames": rm["frames"],
            "rate_hz": rm["rate_hz"],
            "standard": rm["standard"],
            "compact": rm["compact"],
            "standard_reason": rm["standard_reason"],
            "compact_reason": rm["compact_reason"],
        })
        if rec is not None:
            loaded_recs.append(rec)
            meta_by_key[rm["record_key"]] = rm

    std_recs = [r for r in loaded_recs if r["standard"]]
    cmp_recs = [r for r in loaded_recs if r["compact"]]
    print(
        f"[D9-VIRGIN93 Support] total=93 | standard={len(std_recs)} | compact={len(cmp_recs)}",
        flush=True,
    )

    std_results: list[dict[str, Any]] = []
    for idx, rec in enumerate(std_recs):
        rm = meta_by_key[rec["record_key"]]
        res = d8_ext._eval_one_track_record(rec, rm, "standard", selector, seed=seed + idx, mc_draws=32, run_assim=True)
        std_results.append(res)
        if idx == 0 or (idx + 1) % 10 == 0 or idx + 1 == len(std_recs):
            w_ht = res["w46"]["D8_2_Aniso_StudentT_Conformal"]
            dec = res["online_assim"]["D8_5_Decoupled_NIS"]
            print(
                f"[Virgin-Std+Blackout] {idx + 1:2d}/{len(std_recs)} {rm['sample_id']:<22s} "
                f"Conf9D={w_ht['conformal_9d_cov90']:.2f} DecCov90={dec['recovery_steady_cov90']:.2f}",
                flush=True,
            )

    cmp_results: list[dict[str, Any]] = []
    for idx, rec in enumerate(cmp_recs):
        rm = meta_by_key[rec["record_key"]]
        res = d8_ext._eval_one_track_record(rec, rm, "compact", selector, seed=seed + 2000 + idx, mc_draws=32, run_assim=False)
        cmp_results.append(res)
        if idx == 0 or (idx + 1) % 20 == 0 or idx + 1 == len(cmp_recs):
            w_sel = res["w46"]["D8_3_SupportSelector_Conformal"]
            print(
                f"[Virgin-Compact]      {idx + 1:2d}/{len(cmp_recs)} {rm['sample_id']:<22s} "
                f"tier={res['chosen_tier']:16s} ES={w_sel['es_norm']:.3f} Conf9D={w_sel['conformal_9d_cov90']:.2f}",
                flush=True,
            )

    std_sum = d8_ext._summarize_track(std_results, has_assim=True)
    cmp_sum = d8_ext._summarize_track(cmp_results, has_assim=False)
    track3_sum = _run_track3_d9_loro(loaded_recs, seed=seed)

    so = std_sum["OVERALL"]["w46"]
    sa = std_sum["OVERALL"]["online_assim"]
    co = cmp_sum["OVERALL"]["w46"]
    d91_ov = track3_sum["d91_10h_overall"]
    d92_ov = track3_sum["d92_10h_overall"]

    gates = {
        "virgin93_zero_overlap_and_all_supported_finite": bool(
            len(virgin_meta_rows) == 93
            and not overlap
            and std_sum["OVERALL"]["all_finite"]
            and cmp_sum["OVERALL"]["all_finite"]
        ),
        "virgin_std_conformal_9d_beats_d5b_and_d5_3": bool(
            so["D8_2_Aniso_StudentT_Conformal"]["conformal_9d_cov90"]["mean"] > so["Legacy_D5B"]["joint_9d_cov90"]["mean"]
            and so["D8_2_Aniso_StudentT_Conformal"]["conformal_9d_cov90"]["mean"] > so["Integrated_D5_3"]["joint_9d_cov90"]["mean"]
        ),
        "virgin_compact_conformal_9d_beats_d5b_and_d5_3": bool(
            co["D8_2_Aniso_StudentT_Conformal"]["conformal_9d_cov90"]["mean"] > co["Legacy_D5B"]["joint_9d_cov90"]["mean"]
            and co["D8_2_Aniso_StudentT_Conformal"]["conformal_9d_cov90"]["mean"] > co["Integrated_D5_3"]["joint_9d_cov90"]["mean"]
        ),
        "virgin_compact_selector_beats_or_ties_integrated_es": bool(
            co["D8_3_SupportSelector_Conformal"]["es_norm"]["mean"] <= 1.01 * co["Integrated_D5_3"]["es_norm"]["mean"]
        ),
        "virgin_std_decoupled_nis_fixes_closed_loop_blackout": bool(
            sa["D8_5_Decoupled_NIS"]["recovery_steady_cov90"] > sa["D8_2_Aniso_Static"]["recovery_steady_cov90"]
            and sa["D8_5_Decoupled_NIS"]["recovery_steady_nis"] < sa["D8_2_Aniso_Static"]["recovery_steady_nis"]
            and sa["D8_5_Decoupled_NIS"]["recovery_steady_rmse"] <= 1.02 * sa["D8_0_Static"]["recovery_steady_rmse"]
        ),
        "virgin_10h_hierarchical_beats_local_es": bool(
            d91_ov["Hierarchical"]["es_norm"] < d91_ov["LocalOnly"]["es_norm"]
            and d91_ov["Hierarchical"]["macro_mse"] < d91_ov["LocalOnly"]["macro_mse"]
        ),
        "virgin_10h_popcov_hierconformal_improves_9d_cov": bool(
            d92_ov["PopCov_Shrink_HierConformal"]["joint_9d_cov90"] > d92_ov["Local_Emp9D_Chi2"]["joint_9d_cov90"]
        ),
    }

    payload = {
        "schema": "magi_d.d9_virgin93_locked_confirmation.v1",
        "elapsed_s": float(time.perf_counter() - t0),
        "lock": lock_info,
        "census": {
            "total_virgin_rows": len(virgin_meta_rows),
            "overlap_with_dev_ext_177": len(overlap),
            "n_standard_supported": len(std_recs),
            "n_compact_supported": len(cmp_recs),
            "by_origin": {
                ori: {
                    "total": sum(1 for x in support_audit if x["cohort"] == f"HF_{ori}"),
                    "standard": sum(1 for x in support_audit if x["cohort"] == f"HF_{ori}" and x["standard"]),
                    "compact": sum(1 for x in support_audit if x["cohort"] == f"HF_{ori}" and x["compact"]),
                }
                for ori in VIRGIN_ORIGINS
            },
            "support_audit": support_audit,
        },
        "track1_standard_w46_and_track2_blackout": std_sum,
        "track1_compact_w46": cmp_sum,
        "track3_10h_hierarchical_loro": track3_sum,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    passed = sum(1 for v in gates.values() if v)
    print(f"\nCompleted Virgin-93 Single-Shot Confirmation in {payload['elapsed_s']:.1f}s | Gates ({passed}/{len(gates)}):", json.dumps(gates, indent=1))
    return payload


if __name__ == "__main__":
    run_virgin93_locked_confirmation()
