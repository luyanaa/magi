"""Plan B (H6-DIRECT): Direct 6h (174-frame) endpoint predictors vs frozen H6 iterated rollout."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core

DEFAULT_RUN_DIR = ROUND_DIR / "runs" / "rollout_h6_20261116T053253200676Z_f569117fe0"
DEFAULT_OUTPUT_PATH = ROUND_DIR / "direct_6h_results.json"

GMM_MODELS = (
    "state_direct_6h",
    "clock_direct_6h",
    "fullY_GMM_direct_6h",
    "state_plus_Y_GMM_direct_6h",
)
DIRECT_MODELS = GMM_MODELS + ("fullY_Ridge_direct_6h",)
ALL_ENDPOINT_MODELS = DIRECT_MODELS + ("state_rollout_6h", "clock_product_6h")
PAIRED_COMPARISONS = (
    ("state_rollout_6h", "state_direct_6h"),
    ("state_direct_6h", "clock_direct_6h"),
    ("state_rollout_6h", "clock_product_6h"),
    ("state_plus_Y_GMM_direct_6h", "fullY_GMM_direct_6h"),
    ("state_direct_6h", "fullY_GMM_direct_6h"),
    ("state_direct_6h", "fullY_Ridge_direct_6h"),
)
TEMPERATURE_GRID = tuple(10.0 ** (-1.0 + 0.025 * j) for j in range(81))
ETA_GRID = h6_core.b1_core.ETA_GRID
RIDGE_LAMBDA_GRID = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def build_driver_6h(
    u_nom: np.ndarray,
    origins: np.ndarray,
    first_frame: float,
    half_period: float,
) -> np.ndarray:
    """Build 42D compact 6h known-drive feature: 5 step means u_nom[u+j*29:u+(j+1)*29] + D_h(u+145)."""
    n_rows = int(origins.size)
    means = np.empty((n_rows, 5), dtype=np.float64)
    for idx, u_val in enumerate(origins):
        u = int(u_val)
        for j in range(5):
            means[idx, j] = float(np.mean(u_nom[u + j * h6_core.H : u + (j + 1) * h6_core.H]))
    sixth = h6_core.b1_pipeline.driver_features(u_nom, origins + 5 * h6_core.H, h6_core.H, first_frame, half_period)
    out = np.column_stack((means, sixth))
    if out.shape != (n_rows, 42) or not np.isfinite(out).all():
        raise h6_core.H6Failure("invalid 42D D_6h feature matrix", "nonfinite_data")
    return out


def _build_direct_stage(
    y: np.ndarray,
    u_nom: np.ndarray,
    rec_meta: Mapping[str, Any],
    edges: np.ndarray,
    cycle_ranges: Sequence[Sequence[int]],
) -> dict[str, Any]:
    pieces = []
    cycle_parts = []
    for rng_cycles in cycle_ranges:
        orig, cyc, _ = h6_core.enumerate_h6_origins(edges, rng_cycles)
        if orig.size == 0:
            raise h6_core.H6Failure("H6 direct stage partition has zero origins", "unsupported_no_origins")
        pieces.append(orig)
        cycle_parts.append(cyc)
    counts = tuple(int(p.size) for p in pieces)
    fit_stop_cycle = int(cycle_ranges[0][1])
    chart = h6_core.b1_core.PCAChart.fit(y[int(edges[0]) : int(edges[fit_stop_cycle])])
    x_all = chart.transform(y)

    origins = np.concatenate(pieces)
    cycle_ids = np.concatenate(cycle_parts)
    x0 = x_all[origins]
    xminus = x_all[origins - h6_core.H]
    target = x_all[origins + h6_core.FUTURE_FRAMES]
    y_curr = y[origins]

    first_frame = float(rec_meta["analysis_phase_round"]["first_frame"])
    half_period = float(rec_meta["analysis_phase_round"]["half_period_frames"])
    d6h = build_driver_6h(u_nom, origins, first_frame, half_period)
    d6_last = d6h[:, 5:]  # D_h(u + 145), 37D

    inputs = {
        "state_direct_6h": np.column_stack((x0, xminus, d6h)),
        "clock_direct_6h": d6h,
        "fullY_GMM_direct_6h": np.column_stack((y_curr, d6h)),
        "state_plus_Y_GMM_direct_6h": np.column_stack((y_curr, xminus, d6h)),
        "fullY_Ridge_direct_6h": np.column_stack((y_curr, d6h)),
    }
    offsets = np.cumsum((0,) + counts)
    slices = tuple(slice(int(offsets[i]), int(offsets[i + 1])) for i in range(len(counts)))
    return {
        "chart": chart,
        "origins": origins,
        "cycle_ids": cycle_ids,
        "x0": x0,
        "xminus": xminus,
        "target": target,
        "d6h": d6h,
        "d6_last": d6_last,
        "inputs": inputs,
        "slices": slices,
        "cycle_ranges": tuple((int(a), int(b)) for a, b in cycle_ranges),
    }


def _select_temp_3d(
    model: h6_core.b1_core.ConditionalGMM | h6_core.b1_core.GaussianRidge,
    x_cal: np.ndarray,
    z_cal: np.ndarray,
    cycle_ids: np.ndarray,
    cal_range: Sequence[int],
) -> tuple[float, float, bool]:
    best: tuple[float, float, float] | None = None
    for temp in TEMPERATURE_GRID:
        losses = -model.logpdf(x_cal, z_cal, float(temp))
        score = h6_core.b1_pipeline._cycle_equal_mean(losses, cycle_ids, cal_range)
        cand = (score, abs(math.log(float(temp))), float(temp))
        if best is None or cand < best:
            best = cand
    assert best is not None
    sel_t = best[2]
    boundary = sel_t == TEMPERATURE_GRID[0] or sel_t == TEMPERATURE_GRID[-1]
    return sel_t, best[0], boundary


def _fit_gmm_direct(head_id: str, stage: Mapping[str, Any]) -> tuple[dict[str, Any], h6_core.b1_core.ConditionalGMM]:
    fit_sl, cal_sl, val_sl = stage["slices"]
    fit_rng, cal_rng, val_rng = stage["cycle_ranges"]
    weights = h6_core.b1_pipeline.cycle_balanced_weights(stage["cycle_ids"][fit_sl], fit_rng)
    x_all = stage["inputs"][head_id]
    z_all = stage["target"]

    best: tuple[tuple[float, int, float], dict[str, Any], h6_core.b1_core.ConditionalGMM] | None = None
    for k in (1, 2):
        for eta in ETA_GRID:
            try:
                model = h6_core.b1_core.fit_conditional_gmm(x_all[fit_sl], z_all[fit_sl], weights, components=k, eta=float(eta))
                temp, cal_nll, _ = _select_temp_3d(model, x_all[cal_sl], z_all[cal_sl], stage["cycle_ids"][cal_sl], cal_rng)
                val_losses = -model.logpdf(x_all[val_sl], z_all[val_sl], temp)
                val_nll = h6_core.b1_pipeline._cycle_equal_mean(val_losses, stage["cycle_ids"][val_sl], val_rng)
                key = (val_nll, k, -float(eta))
                if best is None or key < best[0]:
                    best = (key, {"components": k, "eta": float(eta), "temperature": temp, "cal_nll": cal_nll, "val_nll": val_nll}, model)
            except h6_core.b1_core.NumericalFailure:
                continue
    if best is None:
        raise h6_core.H6Failure(f"no valid GMM candidate for {head_id}", "no_valid_candidate")
    return best[1], best[2]


def _fit_ridge_direct(head_id: str, stage: Mapping[str, Any]) -> tuple[dict[str, Any], h6_core.b1_core.GaussianRidge]:
    fit_sl, cal_sl, val_sl = stage["slices"]
    fit_rng, cal_rng, val_rng = stage["cycle_ranges"]
    weights = h6_core.b1_pipeline.cycle_balanced_weights(stage["cycle_ids"][fit_sl], fit_rng)
    x_all = stage["inputs"][head_id]
    z_all = stage["target"]

    best: tuple[tuple[float, float], dict[str, Any], h6_core.b1_core.GaussianRidge] | None = None
    for reg in RIDGE_LAMBDA_GRID:
        try:
            model = h6_core.b1_core.fit_gaussian_ridge(x_all[fit_sl], z_all[fit_sl], weights, float(reg))
            temp, cal_nll, _ = _select_temp_3d(model, x_all[cal_sl], z_all[cal_sl], stage["cycle_ids"][cal_sl], cal_rng)
            val_losses = -model.logpdf(x_all[val_sl], z_all[val_sl], temp)
            val_nll = h6_core.b1_pipeline._cycle_equal_mean(val_losses, stage["cycle_ids"][val_sl], val_rng)
            key = (val_nll, -float(reg))
            if best is None or key < best[0]:
                best = (key, {"lambda": float(reg), "temperature": temp, "cal_nll": cal_nll, "val_nll": val_nll}, model)
        except h6_core.b1_core.NumericalFailure:
            continue
    if best is None:
        raise h6_core.H6Failure(f"no valid Ridge candidate for {head_id}", "no_valid_candidate")
    return best[1], best[2]


def _sample_conditional_3d(
    model: h6_core.b1_core.ConditionalGMM | h6_core.b1_core.GaussianRidge,
    x_inputs: np.ndarray,
    temperature: float,
    origins: np.ndarray,
    record_id: str,
    fold: int,
    model_id: str,
    n_draws: int = h6_core.DRAWS_PER_BLOCK,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate independent A/B 3D endpoint draws for a ConditionalGMM or GaussianRidge model."""
    n = int(origins.size)
    draws_a = np.empty((n, n_draws, 3), dtype=np.float64)
    draws_b = np.empty((n, n_draws, 3), dtype=np.float64)

    if isinstance(model, h6_core.b1_core.GaussianRidge):
        means = model.predict(x_inputs)
        chol = model._temperature_factor(temperature)
        for idx, u in enumerate(origins):
            ra = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-DIRECT", record_id, fold, int(u), model_id, "A")))
            rb = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-DIRECT", record_id, fold, int(u), model_id, "B")))
            draws_a[idx] = means[idx][None, :] + ra.standard_normal((n_draws, 3)) @ chol.T
            draws_b[idx] = means[idx][None, :] + rb.standard_normal((n_draws, 3)) @ chol.T
        return draws_a, draws_b

    cond = model.conditional(x_inputs, temperature)
    if model.components == 1:
        chol = cond.lower_cholesky[0]
        means = cond.means[:, 0, :]
        for idx, u in enumerate(origins):
            ra = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-DIRECT", record_id, fold, int(u), model_id, "A")))
            rb = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-DIRECT", record_id, fold, int(u), model_id, "B")))
            draws_a[idx] = means[idx][None, :] + ra.standard_normal((n_draws, 3)) @ chol.T
            draws_b[idx] = means[idx][None, :] + rb.standard_normal((n_draws, 3)) @ chol.T
    else:
        for idx, u in enumerate(origins):
            ra = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-DIRECT", record_id, fold, int(u), model_id, "A")))
            rb = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-DIRECT", record_id, fold, int(u), model_id, "B")))
            for i in range(n_draws):
                ca = 0 if float(ra.random()) < float(cond.weights[idx, 0]) else 1
                draws_a[idx, i] = cond.means[idx, ca] + cond.lower_cholesky[ca] @ ra.standard_normal(3)
                cb = 0 if float(rb.random()) < float(cond.weights[idx, 0]) else 1
                draws_b[idx, i] = cond.means[idx, cb] + cond.lower_cholesky[cb] @ rb.standard_normal(3)
    return draws_a, draws_b


def evaluate_direct_fold(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    parameters: Mapping[str, Any],
    h6_artifacts: Mapping[str, np.ndarray],
    b1_protocol: Mapping[str, Any],
    h6_protocol: Mapping[str, Any],
    record_id: str,
    fold: int,
    draws_per_block: int = h6_core.DRAWS_PER_BLOCK,
) -> dict[str, Any]:
    edges = np.asarray(parameters["cycle_edges_frame"], dtype=np.int64)
    fold_spec = [f for f in b1_protocol["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
    inner_ranges = (
        fold_spec["inner"]["fit_cycles"],
        fold_spec["inner"]["calibration_cycles"],
        fold_spec["inner"]["validation_cycles"],
    )
    final_ranges = (
        fold_spec["final"]["fit_cycles"],
        fold_spec["final"]["calibration_cycles"],
        fold_spec["final"]["test_cycles"],
    )
    rec_meta = h6_protocol["source_identity"]["records"][str(record_id)]

    inner_stage = _build_direct_stage(y, u_nom, rec_meta, edges, inner_ranges)
    final_stage = _build_direct_stage(y, u_nom, rec_meta, edges, final_ranges)

    # Verify exact match of final PCAChart and test H6 origins against frozen H6 artifacts.
    saved_chart = h6_core.b1_core.PCAChart.from_json_dict(parameters["pca_chart"])
    for fld in ("mean", "scale", "components", "eigenvalues"):
        diff = float(np.max(np.abs(getattr(final_stage["chart"], fld) - getattr(saved_chart, fld))))
        if diff > 1e-12:
            raise h6_core.H6Failure(f"recomputed final PCA chart mismatch in {record_id}_{fold}/{fld}: {diff}", "chart_mismatch")
    test_sl = final_stage["slices"][2]
    test_origins = final_stage["origins"][test_sl]
    test_cycle_ids = final_stage["cycle_ids"][test_sl]
    if not np.array_equal(test_origins, np.asarray(h6_artifacts["origins"], dtype=np.int64)):
        raise h6_core.H6Failure(f"H6 direct origins differ from frozen H6 run for {record_id}_{fold}", "support_mismatch")

    fit_sl, cal_sl, _ = final_stage["slices"]
    fit_rng, cal_rng, test_rng = final_stage["cycle_ranges"]
    final_weights = h6_core.b1_pipeline.cycle_balanced_weights(final_stage["cycle_ids"][fit_sl], fit_rng)
    target_train = final_stage["target"][fit_sl]
    target_cal = final_stage["target"][cal_sl]
    target_test = final_stage["target"][test_sl]
    n_test = int(test_origins.size)

    model_configs: dict[str, Any] = {}
    nll_by_model: dict[str, np.ndarray] = {}
    es_by_model: dict[str, np.ndarray] = {}
    mcse_by_model: dict[str, np.ndarray] = {}

    for head_id in DIRECT_MODELS:
        if head_id == "fullY_Ridge_direct_6h":
            sel, _ = _fit_ridge_direct(head_id, inner_stage)
            final_model: h6_core.b1_core.ConditionalGMM | h6_core.b1_core.GaussianRidge = h6_core.b1_core.fit_gaussian_ridge(
                final_stage["inputs"][head_id][fit_sl], target_train, final_weights, float(sel["lambda"])
            )
            cfg_meta = {"lambda": float(sel["lambda"]), "T_inner": float(sel["temperature"]), "inner_val_nll": float(sel["val_nll"])}
        else:
            sel, _ = _fit_gmm_direct(head_id, inner_stage)
            final_model = h6_core.b1_core.fit_conditional_gmm(
                final_stage["inputs"][head_id][fit_sl], target_train, final_weights,
                components=int(sel["components"]), eta=float(sel["eta"]),
            )
            cfg_meta = {"K": int(sel["components"]), "eta": float(sel["eta"]), "T_inner": float(sel["temperature"]), "inner_val_nll": float(sel["val_nll"])}

        x_cal = final_stage["inputs"][head_id][cal_sl]
        t_final, cal_nll, at_boundary = _select_temp_3d(final_model, x_cal, target_cal, final_stage["cycle_ids"][cal_sl], cal_rng)
        cfg_meta.update({"T_final": t_final, "final_cal_nll": cal_nll, "temperature_at_boundary": bool(at_boundary)})
        model_configs[head_id] = cfg_meta

        x_test = final_stage["inputs"][head_id][test_sl]
        nll_by_model[head_id] = -final_model.logpdf(x_test, target_test, t_final)
        da, db = _sample_conditional_3d(final_model, x_test, t_final, test_origins, record_id, fold, head_id, draws_per_block)
        es_arr = np.empty(n_test, dtype=np.float64)
        mcse_arr = np.empty(n_test, dtype=np.float64)
        for idx in range(n_test):
            es_arr[idx], mcse_arr[idx] = h6_core._energy_score_pairs(da[idx], db[idx], target_test[idx])
        es_by_model[head_id] = es_arr
        mcse_by_model[head_id] = mcse_arr

    # Frozen H6 step-6 iterated marginals: state_rollout_6h and clock_product_6h
    state_mu_6 = np.asarray(h6_artifacts["state_exact_mean"][:, 5, :], dtype=np.float64)
    state_cov_66 = np.asarray(h6_artifacts["state_exact_cov"][15:18, 15:18], dtype=np.float64)
    chol_66 = np.linalg.cholesky(state_cov_66)
    nll_by_model["state_rollout_6h"] = -h6_core.b1_core._logpdf_cholesky(target_test, state_mu_6, chol_66)
    es_s = np.empty(n_test, dtype=np.float64)
    mc_s = np.empty(n_test, dtype=np.float64)
    for idx, u in enumerate(test_origins):
        ra = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-DIRECT", record_id, fold, int(u), "state_rollout_6h", "A")))
        rb = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-DIRECT", record_id, fold, int(u), "state_rollout_6h", "B")))
        draws_a = state_mu_6[idx][None, :] + ra.standard_normal((draws_per_block, 3)) @ chol_66.T
        draws_b = state_mu_6[idx][None, :] + rb.standard_normal((draws_per_block, 3)) @ chol_66.T
        es_s[idx], mc_s[idx] = h6_core._energy_score_pairs(draws_a, draws_b, target_test[idx])
    es_by_model["state_rollout_6h"] = es_s
    mcse_by_model["state_rollout_6h"] = mc_s

    clock_entry = parameters["fit_heads"]["clock_h"]
    clock_model = h6_core.b1_core.ConditionalGMM.from_json_dict(clock_entry["model"])
    t_clock = float(clock_entry["temperature"])
    nll_by_model["clock_product_6h"] = -clock_model.logpdf(final_stage["d6_last"][test_sl], target_test, t_clock)
    da_c, db_c = _sample_conditional_3d(
        clock_model, final_stage["d6_last"][test_sl], t_clock, test_origins, record_id, fold, "clock_product_6h", draws_per_block
    )
    es_c = np.empty(n_test, dtype=np.float64)
    mc_c = np.empty(n_test, dtype=np.float64)
    for idx in range(n_test):
        es_c[idx], mc_c[idx] = h6_core._energy_score_pairs(da_c[idx], db_c[idx], target_test[idx])
    es_by_model["clock_product_6h"] = es_c
    mcse_by_model["clock_product_6h"] = mc_c

    c_start, c_stop = test_rng
    per_cycle_models: dict[str, Any] = {}
    for cycle in range(c_start, c_stop):
        mask = test_cycle_ids == cycle
        c_str = str(cycle)
        row_m: dict[str, Any] = {"origin_count": int(np.count_nonzero(mask)), "models": {}}
        for mid in ALL_ENDPOINT_MODELS:
            es_row = h6_core._summarize_cycle_es(es_by_model[mid], mcse_by_model[mid], mask)
            row_m["models"][mid] = {
                "nll_mean": float(np.mean(nll_by_model[mid][mask])),
                "es_mean": es_row["mean"],
                "es_mcse": es_row["mcse"],
            }
        per_cycle_models[c_str] = row_m

    paired_summary: dict[str, Any] = {}
    for first, second in PAIRED_COMPARISONS:
        pair_key = f"{first}__minus__{second}"
        cyc_rows: dict[str, Any] = {}
        d_nll_list, d_es_list, d_mcse_list = [], [], []
        for cycle in range(c_start, c_stop):
            c_str = str(cycle)
            m1 = per_cycle_models[c_str]["models"][first]
            m2 = per_cycle_models[c_str]["models"][second]
            dn = m1["nll_mean"] - m2["nll_mean"]
            de = m1["es_mean"] - m2["es_mean"]
            dmc = math.sqrt(m1["es_mcse"] ** 2 + m2["es_mcse"] ** 2)
            cyc_rows[c_str] = {"delta_nll": dn, "delta_es": de, "delta_es_mcse": dmc}
            d_nll_list.append(dn)
            d_es_list.append(de)
            d_mcse_list.append(dmc)
        n_cyc = len(d_nll_list)
        paired_summary[pair_key] = {
            "cycles": cyc_rows,
            "cycle_equal_delta_nll_mean": float(np.mean(d_nll_list)),
            "cycle_equal_delta_nll_median": float(np.median(d_nll_list)),
            "negative_nll_cycles": int(sum(v < 0.0 for v in d_nll_list)),
            "cycle_equal_delta_es_mean": float(np.mean(d_es_list)),
            "cycle_equal_delta_es_median": float(np.median(d_es_list)),
            "cycle_equal_delta_es_mcse": float(math.sqrt(sum(m * m for m in d_mcse_list)) / n_cyc),
            "negative_es_cycles": int(sum(v < 0.0 for v in d_es_list)),
            "valid_cycles": n_cyc,
        }

    return {
        "record_id": str(record_id),
        "outer_fold": int(fold),
        "h6_origin_count": n_test,
        "selected_configurations": model_configs,
        "per_cycle_models": per_cycle_models,
        "paired_comparisons": paired_summary,
    }


def run_direct_6h(run_dir: Path = DEFAULT_RUN_DIR, output_path: Path = DEFAULT_OUTPUT_PATH) -> dict[str, Any]:
    h6_protocol, h6_sha = h6_core.load_protocol()
    b1_protocol = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest = h6_core.strict_json_load(run_dir / "run_manifest.json")

    record_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for record_id in ("4", "6"):
        files_meta = manifest["records_source_files"][record_id]
        sig_path = Path(files_meta["signal"]["path"])
        stm_path = Path(files_meta["stimulus"]["path"])
        if h6_core.sha256_file(sig_path) != files_meta["signal"]["sha256"]:
            raise h6_core.H6Failure(f"signal SHA changed for record {record_id}", "source_identity_mismatch")
        if h6_core.sha256_file(stm_path) != files_meta["stimulus"]["sha256"]:
            raise h6_core.H6Failure(f"stimulus SHA changed for record {record_id}", "source_identity_mismatch")
        raw_sig = np.load(sig_path, allow_pickle=False)
        y = np.asarray(raw_sig.T, dtype=np.float64)
        del raw_sig
        raw_stm = np.load(stm_path, allow_pickle=False)
        u_nom = np.asarray(raw_stm[0], dtype=np.float64)
        del raw_stm
        record_cache[record_id] = (y, u_nom)

    tasks: dict[str, Any] = {}
    for record_id, fold in h6_core.RECORD_FOLD_TASKS:
        key = f"{record_id}_fold_{fold}"
        param_meta = manifest["frozen_model_parameters"][key]
        parameters = h6_core.strict_json_load(Path(param_meta["path"]))
        art_meta = manifest["artifact_index"][key]
        with np.load(Path(art_meta["artifacts_path"]), allow_pickle=False) as z:
            h6_arrays = {name: np.asarray(z[name]) for name in z.files}
        y, u_nom = record_cache[record_id]
        tasks[key] = evaluate_direct_fold(
            y=y,
            u_nom=u_nom,
            parameters=parameters,
            h6_artifacts=h6_arrays,
            b1_protocol=b1_protocol,
            h6_protocol=h6_protocol,
            record_id=record_id,
            fold=fold,
        )

    payload = {
        "schema": "omp.toyoshima.rollout_h6_direct_6h.v1",
        "status": "ok",
        "h6_protocol_sha256": h6_sha,
        "source_run_dir": run_dir.as_posix(),
        "tasks": tasks,
    }
    output_path.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    res = run_direct_6h()
    summary = {
        k: {
            "configs": {m: {kk: v for kk, v in cfg.items() if kk in ("K", "eta", "lambda", "T_final")} for m, cfg in tv["selected_configurations"].items()},
            "pairs": {
                pk: {
                    "dNLL": pv["cycle_equal_delta_nll_mean"],
                    "neg_nll": f"{pv['negative_nll_cycles']}/{pv['valid_cycles']}",
                    "dES": pv["cycle_equal_delta_es_mean"],
                    "es_mcse": pv["cycle_equal_delta_es_mcse"],
                    "neg_es": f"{pv['negative_es_cycles']}/{pv['valid_cycles']}",
                }
                for pk, pv in tv["paired_comparisons"].items()
            },
        }
        for k, tv in res["tasks"].items()
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
