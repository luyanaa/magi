from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tools.audit_c0v3_masked_union import (
    _budget_channels,
    _calibrated_best_single_rows,
    _calibration_selection,
    _capture_masked_rica_fit,
    _embed_masked_blocks,
    _fit_diagnostics,
    _identity_shuffle,
    _masked_rica_objective,
    _selection_matrix,
    _factorial_contrasts,
    _validate_common_test_space,
    _width_plan,
)

ROOT = Path(__file__).resolve().parents[1]
V22_PROTOCOL = ROOT / "results" / "closure" / "c0" / "c0v2_2_pooling_protocol.json"
TDERICA_PATH = Path(__import__("json").loads(V22_PROTOCOL.read_text())["tderica_source_path"])
if str(TDERICA_PATH) not in sys.path:
    sys.path.insert(0, str(TDERICA_PATH))
from tderica import _rica  # noqa: E402


def _fake_delayembed(batch: np.ndarray, width: int, n_jobs: int) -> np.ndarray:
    values = batch[:, :, 0]
    windows = np.stack(
        [values[start : start + width] for start in range(values.shape[0] - width + 1)],
        axis=0,
    )
    return windows[:, :, :, None]


def _metrics_row(
    split: str,
    model: str,
    value: float,
    *,
    regime: str = "finite_calibration",
    target_id: str = "1",
    width: int = 30,
    observation: str = "fixed_intersection",
    identity: str = "correct",
    seed: int = 42,
    fold: int | None = None,
) -> dict:
    return {
        "fit_id": f"{model}-{seed}",
        "regime": regime,
        "target_sample_id": target_id,
        "width_frames": width,
        "observation_mode": observation,
        "identity_mode": identity,
        "model_mode": model,
        "seed": seed,
        "evaluation_split": split,
        "fold": fold,
        "target_evaluation_channel_names": ["A", "B"],
        "target_evaluation_channel_count": 2,
        "evaluation_feature_count_per_window": 60,
        "window_count": 7,
        "status": "scored",
        "metrics": {
            "projection_energy_retention_fraction": value,
            "normal_equation_relative_residual": 0.0,
            "tderica_project_matches_direct_lstsq": True,
        },
    }


def test_selection_operator_preserves_known_channel_labels_and_cardinality():
    native = ["ASHL", "RIMR", "RMED"]
    union = ["ASHL", "BAGL", "RIMR", "RMED", "URXL"]
    correct = _selection_matrix(native, union)
    shuffled_map = {"ASHL": "BAGL", "RIMR": "ASHL", "RMED": "RIMR"}
    shuffled = _selection_matrix(native, union, shuffled_map)
    values = np.array([[1.0, 2.0, 3.0]])

    np.testing.assert_array_equal(values @ correct.T, [[1, 0, 2, 3, 0]])
    np.testing.assert_array_equal(values @ shuffled.T, [[2, 1, 3, 0, 0]])
    assert correct.shape == shuffled.shape == (5, 3)
    np.testing.assert_array_equal(correct.sum(axis=0), np.ones(3))
    np.testing.assert_array_equal(shuffled.sum(axis=0), np.ones(3))
    assert np.all(correct.sum(axis=1) <= 1)
    assert np.all(shuffled.sum(axis=1) <= 1)
    assert _identity_shuffle(native, "8", "3", 314159)["true_to_label"] != {
        name: name for name in native
    }


def test_masked_delay_embedding_keeps_masks_explicit_and_matches_observation_budgets():
    native = ["A", "B", "C"]
    union = ["A", "B", "C", "D"]
    values = np.arange(24, dtype=np.float64).reshape(8, 3)
    blocks = [
        {"start_frame": 0, "stop_frame": 4},
        {"start_frame": 4, "stop_frame": 8},
    ]
    identity = {name: name for name in native}
    fixed_x, fixed_mask, fixed_meta = _embed_masked_blocks(
        values, native, union, ["A", "B"], blocks, 2,
        "fixed_intersection", identity, 0, _fake_delayembed,
    )
    union_x, union_mask, union_meta = _embed_masked_blocks(
        values, native, union, ["A", "B"], blocks, 2,
        "masked_union", identity, 0, _fake_delayembed,
    )
    budget_x, budget_mask, budget_meta = _embed_masked_blocks(
        values, native, union, ["A", "B"], blocks, 2,
        "matched_budget_union", identity, 0, _fake_delayembed,
    )

    assert fixed_x.shape == union_x.shape == budget_x.shape == (6, 8)
    np.testing.assert_array_equal(fixed_mask.sum(axis=1), np.full(6, 4))
    np.testing.assert_array_equal(budget_mask.sum(axis=1), np.full(6, 4))
    np.testing.assert_array_equal(union_mask.sum(axis=1), np.full(6, 6))
    assert [row["observed_channel_count"] for row in fixed_meta] == [2, 2]
    assert [row["observed_channel_count"] for row in union_meta] == [3, 3]
    assert [row["observed_channel_count"] for row in budget_meta] == [2, 2]
    assert np.all(fixed_x[:, 2:4] == 0)  # C is absent and is masked, not an observed zero.

    shuffled = {"A": "B", "B": "C", "C": "A"}
    shuffled_x, shuffled_mask, _ = _embed_masked_blocks(
        values, native, union, ["A", "B"], blocks, 2,
        "masked_union", shuffled, 0, _fake_delayembed,
    )
    np.testing.assert_array_equal(shuffled_mask, union_mask)
    assert not np.array_equal(shuffled_x, union_x)


def test_matched_budget_rotation_balances_native_channel_observations():
    schedule = [_budget_channels(["A", "B", "C", "D", "E"], 2, index) for index in range(5)]
    assert all(len(block) == 2 and len(set(block)) == 2 for block in schedule)
    counts = {name: sum(name in block for block in schedule) for name in "ABCDE"}
    assert max(counts.values()) - min(counts.values()) <= 1


def test_masked_rica_objective_matches_stock_full_observation_objective_and_gradient():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, 6))
    components = 2
    parameters = rng.normal(size=(4 * components + components * 6,))
    observed = np.ones_like(x, dtype=bool)
    masked_value, masked_gradient = _masked_rica_objective(
        parameters, x, observed, 4, 6, components, 0.001, _rica
    )
    stock_value, stock_gradient = _rica._rica_objective(
        parameters, x, 4, 6, components, 0.001
    )
    np.testing.assert_allclose(masked_value, stock_value, rtol=0, atol=1e-13)
    np.testing.assert_allclose(masked_gradient, stock_gradient, rtol=0, atol=1e-13)


def test_masked_rica_ignores_unobserved_storage_values_and_gradient_is_correct():
    rng = np.random.default_rng(22)
    x = rng.normal(size=(3, 4))
    observed = np.array(
        [[True, False, True, True], [True, True, False, True], [False, True, True, True]],
        dtype=bool,
    )
    parameters = rng.normal(size=(3 * 2 + 2 * 4,))
    changed = x.copy()
    changed[~observed] += 1e4
    value_a, gradient_a = _masked_rica_objective(
        parameters, x, observed, 3, 4, 2, 0.001, _rica
    )
    value_b, gradient_b = _masked_rica_objective(
        parameters, changed, observed, 3, 4, 2, 0.001, _rica
    )
    np.testing.assert_allclose(value_a, value_b, rtol=0, atol=1e-11)
    np.testing.assert_allclose(gradient_a, gradient_b, rtol=0, atol=1e-11)

    epsilon = 1e-6
    for index in range(parameters.size):
        plus = parameters.copy()
        minus = parameters.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        f_plus = _masked_rica_objective(plus, x, observed, 3, 4, 2, 0.001, _rica)[0]
        f_minus = _masked_rica_objective(minus, x, observed, 3, 4, 2, 0.001, _rica)[0]
        numeric = (f_plus - f_minus) / (2 * epsilon)
        assert abs(numeric - gradient_a[index]) <= 2e-5


def test_fit_plan_matches_windows_and_calibration_budget_without_target_fit_leakage():
    target = {
        "split": {"fit": [0, 100], "calibration": [100, 124], "test": [124, 224]},
    }
    source_a = {"split": {"fit": [0, 80]}}
    source_b = {"split": {"fit": [0, 72]}}
    records = {"t": target, "a": source_a, "b": source_b}
    pair = {
        "target_sample_id": "t",
        "target_subject": "1",
        "source_a_sample_id": "a",
        "source_b_sample_id": "b",
        "union_channel_names": ["A", "B", "C", "D", "E"],
        "target_evaluation_channel_names": ["A", "B", "C"],
        "target_native_channel_names": ["A", "B", "C"],
        "source_a_native_channel_names": ["A", "B", "C", "D"],
        "source_b_native_channel_names": ["A", "B", "E"],
        "fixed_intersection_channel_names": ["A", "B"],
    }
    plan = _width_plan(pair, records, 4)
    no_target = plan["no_target_fit"]
    calibration = plan["finite_calibration"]
    assert no_target["block_count_per_single_or_pool_fit"] == 8
    assert no_target["blocks_per_source_in_pool"] == 4
    assert no_target["window_count_per_fit"] == 8 * 5
    assert len(no_target["source_a_single_blocks"]) == 8
    assert len(no_target["source_a_pool_blocks"]) + len(no_target["source_b_pool_blocks"]) == 8
    assert calibration["block_count_per_fit"] == 9
    assert calibration["block_count_per_source_or_target_in_adapted_pool"] == 3
    assert calibration["window_count_per_fit"] == 9 * 5
    assert len(calibration["source_a_pool_blocks"]) + len(calibration["source_b_pool_blocks"]) + len(calibration["target_calibration_pool_blocks"]) == 9
    assert len(plan["test_folds"]) == 5
    assert all(fold["window_count"] == 17 for fold in plan["test_folds"])


def test_rank_fourteen_is_never_silently_reduced():
    with pytest.raises(ValueError, match="rank 14"):
        _capture_masked_rica_fit(
            np.zeros((13, 20)), np.ones((13, 20), dtype=bool),
            components=14, seed=42, lambda_=0.001, max_iter=5,
            tolerance=1e-6, rica_module=_rica,
        )


def test_target_rank_gate_rejects_a_rank_deficient_union_basis():
    coefficients = np.zeros((14, 2, 10), dtype=np.float64)
    for component in range(13):
        coefficients[component, component // 10, component % 10] = 1.0
    params = {
        "components": 14,
        "relative_singular_value_tolerance": 1e-10,
        "maximum_gram_condition_number": 1e8,
    }
    diagnostics = _fit_diagnostics(
        coefficients,
        {"success": True},
        [f"N{i}" for i in range(10)],
        [f"N{i}" for i in range(10)],
        np.ones((3, 20), dtype=bool),
        params,
    )
    assert diagnostics["full_union"]["component_rank"] == 13
    assert diagnostics["target_evaluation_restriction"]["component_rank"] == 13
    assert diagnostics["numeric_gates"]["full_union_rank_14"] is False
    assert diagnostics["numeric_gates_pass"] is False


def test_common_test_space_gate_rejects_any_arm_specific_denominator():
    pair = {"target_sample_id": "1", "target_evaluation_channel_names": ["A", "B"]}
    rows = []
    for observation in ("fixed_intersection", "masked_union", "matched_budget_union"):
        for identity in ("correct", "shuffled"):
            for model in ("single_source_A", "single_source_B", "pooled_source_A_plus_B"):
                rows.append({
                    "evaluation_split": "test",
                    "target_sample_id": "1",
                    "width_frames": 30,
                    "regime": "no_target_fit",
                    "seed": 42,
                    "fold": 0,
                    "observation_mode": observation,
                    "identity_mode": identity,
                    "model_mode": model,
                    "target_evaluation_channel_names": ["A", "B"],
                    "target_evaluation_channel_count": 2,
                    "evaluation_feature_count_per_window": 60,
                    "window_count": 8,
                })
    _validate_common_test_space(rows, pair, 30)
    rows[-1]["window_count"] = 7
    with pytest.raises(ValueError, match="share target evaluation"):
        _validate_common_test_space(rows, pair, 30)

def test_observation_and_identity_factor_contrasts_are_matched_by_target_fold_and_seed():
    values = {
        ("fixed_intersection", "correct"): 0.70,
        ("masked_union", "correct"): 0.80,
        ("matched_budget_union", "correct"): 0.75,
        ("fixed_intersection", "shuffled"): 0.20,
        ("masked_union", "shuffled"): 0.30,
        ("matched_budget_union", "shuffled"): 0.25,
    }
    audit = {
        "score_results": [
            _metrics_row(
                "test", "pooled_source_A_plus_B", value,
                regime="no_target_fit", observation=observation,
                identity=identity, fold=0,
            )
            for (observation, identity), value in values.items()
        ]
    }
    observation_rows, identity_rows = _factorial_contrasts(audit)
    observation = next(row for row in observation_rows if row["identity_mode"] == "correct")
    assert observation["R_fixed_intersection"] == pytest.approx(0.70)
    assert observation["masked_union_minus_fixed_intersection"] == pytest.approx(0.10)
    assert observation["matched_budget_minus_fixed_intersection"] == pytest.approx(0.05)
    assert observation["masked_union_minus_matched_budget"] == pytest.approx(0.05)
    identity = next(row for row in identity_rows if row["observation_mode"] == "fixed_intersection")
    assert identity["correct_minus_shuffled"] == pytest.approx(0.50)


def test_calibration_selects_best_single_from_calibration_not_test():
    rows = []
    for seed in (42, 43, 44, 45, 46):
        rows.append(_metrics_row("calibration_for_source_selection", "single_source_A", 0.5, seed=seed))
        rows.append(_metrics_row("calibration_for_source_selection", "single_source_B", 0.7, seed=seed))
    rows.extend([
        _metrics_row("test", "single_source_A", 0.99, seed=42, fold=0),
        _metrics_row("test", "single_source_B", 0.10, seed=42, fold=0),
        _metrics_row("test", "pooled_source_A_plus_B_plus_target_calibration", 0.4, seed=42, fold=0),
    ])
    audit = {"score_results": rows}
    pair = {"target_sample_id": "1", "target_evaluation_channel_names": ["A", "B"]}
    selections = _calibration_selection(audit, [pair])
    assert selections[0]["selected_source"] == "single_source_B"
    comparison = {
        "regime": "finite_calibration",
        "target_sample_id": "1",
        "width_frames": 30,
        "observation_mode": "fixed_intersection",
        "identity_mode": "correct",
        "seed": 42,
        "fold": 0,
        "R_A": 0.99,
        "R_B": 0.10,
        "R_pool": 0.4,
    }
    selected_rows = _calibrated_best_single_rows([comparison], selections, audit)
    assert selected_rows[0]["calibration_selected_single_source"] == "single_source_B"
    assert selected_rows[0]["R_calibration_selected_single_source"] == 0.10
    assert selected_rows[0]["pool_minus_calibration_selected_single"] == pytest.approx(0.30)
    assert selected_rows[0]["target_test_values_used_for_selection"] is False
