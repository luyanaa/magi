from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROUND_DIR = ROOT / "experiments" / "toyoshima_rollout_h6_round"
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c19_low_rank_residual_card as c19


def test_ridge_family_matches_primal_and_rrr_projection_rank():
    rng = np.random.default_rng(1901)
    n_fit, n_eval, d_x, d_z, d_y = 48, 11, 5, 8, 9
    x_fit = rng.normal(size=(n_fit, d_x))
    z_fit = rng.normal(size=(n_fit, d_z))
    x_eval = rng.normal(size=(n_eval, d_x))
    z_eval = rng.normal(size=(n_eval, d_z))
    w = rng.uniform(0.2, 1.5, size=n_fit)
    w /= w.sum()
    b_true = rng.normal(size=(d_x, d_y))
    left = rng.normal(size=(d_z, 2))
    right = rng.normal(size=(2, d_y))
    c_true = left @ right
    y_fit = 1.7 + x_fit @ b_true + z_fit @ c_true + 0.05 * rng.normal(size=(n_fit, d_y))
    y_eval = np.zeros((n_eval, d_y))
    lam = 0.37

    predicted = c19._ridge_family_predict(
        x_fit, z_fit, y_fit, w, x_eval, z_eval, (lam,), ranks=(2, 4, d_y),
    )[lam]

    x_mean, x_scale = c19._weighted_mean_scale(x_fit, w)
    z_mean, z_scale = c19._weighted_mean_scale(z_fit, w)
    y_mean = np.sum(w[:, None] * y_fit, axis=0)
    xf = (x_fit - x_mean) / x_scale
    zf = (z_fit - z_mean) / z_scale
    xe = (x_eval - x_mean) / x_scale
    ze = (z_eval - z_mean) / z_scale
    root_w = np.sqrt(w)[:, None]
    xw, zw = root_w * xf, root_w * zf
    yw = root_w * (y_fit - y_mean)

    base_beta = np.linalg.solve(xw.T @ xw + lam * np.eye(d_x), xw.T @ yw)
    full_design = np.column_stack((xw, zw))
    full_beta = np.linalg.solve(
        full_design.T @ full_design + lam * np.eye(d_x + d_z),
        full_design.T @ yw,
    )
    base_primal = y_mean + xe @ base_beta
    full_primal = y_mean + np.column_stack((xe, ze)) @ full_beta
    np.testing.assert_allclose(predicted["BaseRidge"], base_primal, rtol=2e-10, atol=2e-10)
    np.testing.assert_allclose(predicted["FullRidge"], full_primal, rtol=2e-10, atol=2e-10)

    dual_full = np.linalg.solve(full_design @ full_design.T + lam * np.eye(n_fit), yw)
    c_full = zw.T @ dual_full
    cross = zw.T @ (yw - xw @ base_beta)
    projection2, c_rank2 = c19._rank_reduced_projection(cross, c_full, 2)
    assert np.linalg.matrix_rank(c_rank2, tol=1e-9) <= 2
    projection_full, c_rank_full = c19._rank_reduced_projection(cross, c_full, d_y)
    np.testing.assert_allclose(projection_full, np.eye(d_y), rtol=1e-10, atol=1e-10)
    assert np.linalg.matrix_rank(c_rank_full, tol=1e-9) <= d_y
    np.testing.assert_allclose(
        predicted[f"RRR{d_y}"],
        predicted["BaseRidge"] + (predicted["FullRidge"] - predicted["BaseRidge"]) @ projection_full,
        rtol=2e-10,
        atol=2e-10,
    )
    assert projection2.shape == (d_y, d_y)


def _features_for_split(y, chart, edges, rng):
    H = 2
    x = chart.transform(y)
    state = {"x": x, "s": 0.9 * x, "chart": chart}
    rec = {
        "y": y,
        "u_nom": np.sin(np.arange(y.shape[0], dtype=np.float64) * 0.31),
        "first_frame": 0.0,
        "half_period": 0.0,
    }
    cal_origins, cal_cids, cal_weights = c19._guarded_origins(edges, (2, 4), H, 4)
    val_origins, val_cids, _ = c19._guarded_origins(edges, (4, 6), H, 4)
    union = np.unique(np.concatenate((cal_origins, val_origins)))
    baseline = np.zeros((union.size, 18), dtype=np.float64)
    alpha = np.zeros(union.size, dtype=np.float64)
    x_features, z_features = c19._build_head_features(
        rec=rec, state=state, origins=union, base_prediction=baseline, alpha=alpha, H_step=H,
    )
    cal_idx = c19._locate_rows(union, cal_origins)
    val_idx = c19._locate_rows(union, val_origins)
    return rec, state, union, cal_origins, cal_cids, cal_weights, val_origins, val_cids, x_features, z_features, cal_idx, val_idx


def test_guarded_splits_and_future_fluorescence_do_not_change_head_choice_or_early_prediction():
    rng = np.random.default_rng(1902)
    H = 2
    edges = np.arange(0, 13 * 48, 48, dtype=np.int64)
    n_frames = int(edges[-1])
    y = rng.normal(size=(n_frames, 10))
    chart = h6_core.b1_core.PCAChart.fit(y[: edges[2]])
    split = _features_for_split(y, chart, edges, rng)
    rec, state, union, cal_origins, cal_cids, cal_weights, val_origins, val_cids, x_feat, z_feat, cal_idx, val_idx = split

    assert np.all(cal_origins + 6 * H < edges[4])
    assert np.all(val_origins + 6 * H < edges[6])
    assert np.all(np.searchsorted(edges, cal_origins, side="right") - 1 >= 2)
    assert np.all(np.searchsorted(edges, val_origins, side="right") - 1 < 6)

    residual_fit = np.repeat((4.0 * x_feat[cal_idx, :1]), 9, axis=1)
    residual_val = np.repeat((4.0 * x_feat[val_idx, :1]), 9, axis=1)
    baseline_val = np.zeros_like(residual_val)
    selected = c19._select_inner_options(
        x_fit=x_feat[cal_idx],
        z_fit=z_feat[cal_idx],
        residual_fit=residual_fit,
        fit_weights=cal_weights,
        x_val=x_feat[val_idx],
        z_val=z_feat[val_idx],
        baseline_val=baseline_val,
        target_val=residual_val,
        val_cids=val_cids,
        val_cycles=(4, 6),
    )
    assert selected["BaseRidge"]["selected_variant"] == "ridge"
    assert selected["BaseRidge"]["selected_lambda"] in c19.LAMBDA_GRID

    # Freeze the fit-only chart and legal schedule; perturb only fluorescence after the latest inner label.
    y_future_changed = y.copy()
    y_future_changed[edges[6] :] += rng.normal(loc=30.0, scale=4.0, size=y_future_changed[edges[6] :].shape)
    changed = _features_for_split(y_future_changed, chart, edges, rng)
    (rec_changed, state_changed, union_changed, cal_origins_changed, _, cal_weights_changed,
     val_origins_changed, val_cids_changed, x_changed, z_changed, cal_idx_changed, val_idx_changed) = changed
    np.testing.assert_array_equal(union_changed, union)
    np.testing.assert_array_equal(cal_origins_changed, cal_origins)
    np.testing.assert_array_equal(val_origins_changed, val_origins)
    np.testing.assert_allclose(x_changed[np.concatenate((cal_idx_changed, val_idx_changed))], x_feat[np.concatenate((cal_idx, val_idx))])
    np.testing.assert_allclose(z_changed[np.concatenate((cal_idx_changed, val_idx_changed))], z_feat[np.concatenate((cal_idx, val_idx))])
    np.testing.assert_allclose(cal_weights_changed, cal_weights)

    residual_fit_changed = np.repeat((4.0 * x_changed[cal_idx_changed, :1]), 9, axis=1)
    residual_val_changed = np.repeat((4.0 * x_changed[val_idx_changed, :1]), 9, axis=1)
    selected_changed = c19._select_inner_options(
        x_fit=x_changed[cal_idx_changed],
        z_fit=z_changed[cal_idx_changed],
        residual_fit=residual_fit_changed,
        fit_weights=cal_weights_changed,
        x_val=x_changed[val_idx_changed],
        z_val=z_changed[val_idx_changed],
        baseline_val=np.zeros_like(residual_val_changed),
        target_val=residual_val_changed,
        val_cids=val_cids_changed,
        val_cycles=(4, 6),
    )
    assert selected_changed == selected

    final_cal, _, final_weights = c19._guarded_origins(edges, (6, 8), H, 4)
    serving, _, _ = h6_c11b.enumerate_common_8h_origins_step(edges, (8, 10), H)
    early = serving[:1]
    assert early.size == 1
    assert np.all(final_cal + 6 * H < edges[8])
    original_final = _features_for_serving(rec, state, chart, final_cal, early, rng)
    cutoff = int(early[0] + 6 * H + 1)
    y_later = y.copy()
    y_later[cutoff:] -= 25.0
    x_later = chart.transform(y_later)
    state_later = {"x": x_later, "s": 0.9 * x_later, "chart": chart}
    rec_later = {**rec, "y": y_later}
    changed_final = _features_for_serving(rec_later, state_later, chart, final_cal, early, rng)
    np.testing.assert_allclose(original_final[0], changed_final[0])
    np.testing.assert_allclose(original_final[1], changed_final[1])

    cal_x, cal_z, serve_x, serve_z, residual_final = original_final
    lam = float(selected["BaseRidge"]["selected_lambda"])
    prediction = c19._ridge_family_predict(
        cal_x, cal_z, residual_final, final_weights, serve_x, serve_z, (lam,),
    )[lam]["BaseRidge"]
    changed_prediction = c19._ridge_family_predict(
        changed_final[0], changed_final[1], residual_final, final_weights,
        changed_final[2], changed_final[3], (lam,),
    )[lam]["BaseRidge"]
    np.testing.assert_allclose(prediction, changed_prediction)


def _features_for_serving(rec, state, chart, cal_origins, serving_origins, rng):
    H = 2
    union = np.unique(np.concatenate((cal_origins, serving_origins)))
    base = np.zeros((union.size, 18), dtype=np.float64)
    alpha = np.zeros(union.size, dtype=np.float64)
    x_features, z_features = c19._build_head_features(
        rec=rec, state=state, origins=union, base_prediction=base, alpha=alpha, H_step=H,
    )
    cal_idx = c19._locate_rows(union, cal_origins)
    serve_idx = c19._locate_rows(union, serving_origins)
    fit_residual = np.repeat(4.0 * x_features[cal_idx, :1], 9, axis=1)
    return x_features[cal_idx], z_features[cal_idx], x_features[serve_idx], z_features[serve_idx], fit_residual


def test_w46_scoring_seam_uses_one_slice_of_the_full_six_step_target():
    rng = np.random.default_rng(1903)
    x = rng.normal(size=(40, 3))
    origins = np.asarray([0, 2, 12, 14], dtype=np.int64)
    H = 2
    target_18 = c19._six_step_target(x, origins, H)
    assert target_18.shape == (origins.size, 18)
    np.testing.assert_array_equal(target_18[:, 9:18], c19._w46_target(x, origins, H))
    prediction_18 = target_18.copy()
    prediction_18[:, :9] += 1000.0
    prediction_18[:, 9:18] += 0.25
    cids = np.asarray([0, 0, 1, 1], dtype=np.int64)
    score = c19._score_w46(prediction_18, target_18, cids, (0, 2))
    error = target_18[:, 9:18] - prediction_18[:, 9:18]
    per_cycle = [
        float(np.mean(np.sum(error[cids == cycle] ** 2, axis=1)))
        for cycle in range(2)
    ]
    np.testing.assert_allclose(score["W_46"]["cycle_equal_summary"]["trace_S_E"], np.mean(per_cycle))
    assert tuple(score) == ("W_46",)
