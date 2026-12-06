import json
import numpy as np
import pytest

from tools import p5_a_v2_inference_repair as repair


def _zero_components(dimensions=2):
    zero = np.zeros((dimensions, dimensions), dtype=np.float64)
    return {
        "training_bundle": zero.copy(),
        "test_path": zero.copy(),
        "bundle_by_path_interaction": zero.copy(),
        "shared_path_by_batch": zero.copy(),
        "bundle_specific_monte_carlo_residual": zero.copy(),
    }


def _known_components():
    return {
        "training_bundle": np.array([[1.2, 0.25], [0.25, 0.9]]),
        "test_path": np.array([[0.8, 0.18], [0.18, 1.0]]),
        "bundle_by_path_interaction": np.array([[0.5, 0.12], [0.12, 0.7]]),
        "shared_path_by_batch": np.array([[0.6, 0.22], [0.22, 0.75]]),
        "bundle_specific_monte_carlo_residual": np.array([[0.3, 0.08], [0.08, 0.4]]),
    }


def test_bootstrap_batch_indices_are_shared_across_bundle_rows():
    rng = np.random.default_rng(17)
    rows, paths, batches = repair.draw_crossed_indices(rng, 7, 5, 8)
    assert rows.shape == (7,)
    assert paths.shape == (5,)
    assert batches.shape == (5, 8)

    path_batch = np.arange(5 * 8, dtype=np.float64).reshape(5, 8)
    oracle_7 = np.broadcast_to(path_batch[None], (7, 5, 8)).copy()
    oracle_19 = np.broadcast_to(path_batch[None], (19, 5, 8)).copy()
    mean_7 = repair.crossed_resample_mean(oracle_7, rows, paths, batches)
    rows_19 = np.arange(19, dtype=np.int64) % 19
    mean_19 = repair.crossed_resample_mean(oracle_19, rows_19, paths, batches)
    assert mean_7 == pytest.approx(mean_19)



def test_repaired_bootstrap_preserves_oracle_path_draws_from_protocol_seed():
    seed = 32_010_123
    expected_rng = np.random.default_rng(seed)
    expected_rng.integers(7, size=7)
    expected_paths = expected_rng.integers(5, size=5)

    _, paths, _ = repair.draw_crossed_indices(np.random.default_rng(seed), 7, 5, 8)
    assert np.array_equal(paths, expected_paths)

def test_paired_metrics_and_nested_conditions_use_identical_bootstrap_weights():
    rng = np.random.default_rng(23)
    base = rng.normal(size=(6, 9, 8))
    draws = repair.crossed_bootstrap(
        {"n4": base, "n32": 2.5 * base}, replicates=80, seed_base=9000,
    )
    assert np.allclose(draws["n32"], 2.5 * draws["n4"], rtol=0.0, atol=1e-12)


def test_shared_and_bundle_specific_mc_have_different_R_scaling():
    covariance = np.array([[2.0, 0.55], [0.55, 1.3]])
    shared = _zero_components()
    shared["shared_path_by_batch"] = covariance
    shared_r2 = repair.mean_covariance(shared, bundles=2, paths=5, batches=8)
    shared_r20 = repair.mean_covariance(shared, bundles=20, paths=5, batches=8)
    assert np.allclose(shared_r2, shared_r20)
    assert shared_r2[0, 1] == pytest.approx(0.55 / (5 * 8))

    independent = _zero_components()
    independent["bundle_specific_monte_carlo_residual"] = covariance
    residual_r2 = repair.mean_covariance(independent, bundles=2, paths=5, batches=8)
    residual_r20 = repair.mean_covariance(independent, bundles=20, paths=5, batches=8)
    assert np.allclose(residual_r2, residual_r20 * 10.0)
    assert residual_r2[0, 1] == pytest.approx(0.55 / (2 * 5 * 8))


def test_random_effect_generator_broadcasts_shared_mc_only():
    components = _zero_components()
    components["shared_path_by_batch"] = np.eye(2)
    shared = repair.assemble_random_effects(
        repair.draw_random_effects(np.random.default_rng(30), 5, 4, 8, components)
    )
    assert np.array_equal(shared, np.broadcast_to(shared[:1], shared.shape))

    components = _zero_components()
    components["bundle_specific_monte_carlo_residual"] = np.eye(2)
    independent = repair.assemble_random_effects(
        repair.draw_random_effects(np.random.default_rng(31), 5, 4, 8, components)
    )
    assert not np.array_equal(independent[0], independent[1])


def test_crossed_component_estimator_recovers_full_covariance_structure():
    expected = _known_components()
    outcomes = repair.assemble_random_effects(
        repair.draw_random_effects(np.random.default_rng(20261016), 700, 400, 8, expected)
    )
    estimates = repair.estimate_shared_batch_components(outcomes)
    actual = estimates["raw_component_covariances"]
    for name, covariance in expected.items():
        assert np.allclose(actual[name], covariance, atol=0.16, rtol=0.0), name
    assert actual["shared_path_by_batch"][0][1] > 0.0
    assert actual["bundle_specific_monte_carlo_residual"][0][1] > 0.0


def test_psd_projection_methods_report_raw_and_projected_changes():
    raw = np.array([[-1.0, 0.2], [0.2, 2.0]])
    nearest, nearest_report = repair.project_covariance(raw, "nearest_psd_positive_part")
    loaded, loaded_report = repair.project_covariance(raw, "minimum_diagonal_loading")
    assert nearest_report["raw_eigenvalues"][0] < 0.0
    assert min(nearest_report["projected_eigenvalues"]) >= -1e-12
    assert min(loaded_report["projected_eigenvalues"]) >= -1e-12
    assert nearest_report["frobenius_change"] > 0.0
    assert loaded_report["minimum_diagonal_loading"] > 0.0
    assert not np.allclose(nearest, loaded)


def test_wilson_rule_exposes_the_legacy_coverage_boundary_sensitivity():
    z90 = repair._wilson_z(0.90)
    z95 = repair._wilson_z(0.95)
    z99 = repair._wilson_z(0.99)
    interval90 = repair.wilson_interval(4720, 5000, z90)
    interval95 = repair.wilson_interval(4720, 5000, z95)
    interval99 = repair.wilson_interval(4720, 5000, z99)
    assert interval95[1] == pytest.approx(0.9500387940051899)
    assert not (interval90[0] <= 0.95 <= interval90[1])
    assert interval95[0] <= 0.95 <= interval95[1]
    assert interval99[0] <= 0.95 <= interval99[1]


def test_small_synthetic_precision_grid_runs_without_project_artifacts(tmp_path):
    plan = repair.run_precision_projection(
        _known_components(),
        delta_reference=0.5,
        simulations=12,
        bootstrap_replicates=24,
        r_grid=(3,),
        t_grid=(4,),
        seed_base=71_000,
        temp_root=tmp_path,
    )
    assert plan["status"] == "completed"
    assert plan["variance_component_uncertainty"] == (
        "projected pilot moment estimates are treated as fixed; estimation uncertainty is not propagated"
    )
    assert len(plan["grid_results"]) == 1
    assert np.allclose(
        plan["grid_results"][0]["predicted_mean_covariance"],
        repair.mean_covariance(_known_components(), bundles=3, paths=4, batches=8),
    )
    assert plan["candidate_is_not_an_authorized_confirmatory_design"] is True
    assert list(tmp_path.iterdir()) == []


def test_real_reanalysis_requires_separate_authorization():
    with pytest.raises(PermissionError, match="separate explicit authorization"):
        repair.run_reanalysis(authorized_reanalysis=False)


def test_review_manifest_must_cover_exact_current_sources(tmp_path, monkeypatch):
    manifest_path = tmp_path / "review.json"
    monkeypatch.setattr(repair, "REVIEW_MANIFEST_PATH", manifest_path)
    reviewed_sha256 = {
        "tools/p5_a_v2_inference_repair.py": repair._sha256_file(
            repair.Path(repair.__file__).resolve()
        ),
        "docs/p5_a_v2_inference_repair.md": repair._sha256_file(repair.REPAIR_DOC_PATH),
        "tests/test_p5_a_v2_inference_repair.py": repair._sha256_file(repair.REPAIR_TEST_PATH),
    }
    manifest = {
        "schema": repair.REVIEW_SCHEMA,
        "verdict": "APPROVE",
        "reviewed_sha256": reviewed_sha256,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert repair._verify_review_manifest() == manifest

    manifest["reviewed_sha256"]["docs/p5_a_v2_inference_repair.md"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PermissionError, match="does not cover the current file"):
        repair._verify_review_manifest()


def test_output_pair_hashes_sidecar_and_refuses_overwrite(tmp_path, monkeypatch):
    root = tmp_path / "repair-root"
    root.mkdir()
    result_path = root / "result.json"
    arrays_path = root / "arrays.npz"
    monkeypatch.setattr(repair, "ROOT", root)
    monkeypatch.setattr(repair, "OUTPUT_RESULT_PATH", result_path)
    monkeypatch.setattr(repair, "OUTPUT_ARRAYS_PATH", arrays_path)

    values = np.arange(5, dtype=np.float64)
    payload = repair._write_new_artifact_pair({"status": "complete"}, {"values": values})
    saved = json.loads(result_path.read_text(encoding="utf-8"))
    assert saved["artifacts"]["array_sidecar_sha256"] == repair._sha256_file(arrays_path)
    assert payload["artifacts"] == saved["artifacts"]
    with np.load(arrays_path, allow_pickle=False) as archive:
        assert np.array_equal(archive["values"], values)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        repair._write_new_artifact_pair({"status": "replacement"}, {"values": values})


def test_output_pair_publication_refuses_competing_destination(tmp_path, monkeypatch):
    original_link = repair.os.link
    for label in ("arrays", "result"):
        root = tmp_path / label
        root.mkdir()
        result_path = root / "result.json"
        arrays_path = root / "arrays.npz"
        raced_path = arrays_path if label == "arrays" else result_path
        monkeypatch.setattr(repair, "ROOT", root)
        monkeypatch.setattr(repair, "OUTPUT_RESULT_PATH", result_path)
        monkeypatch.setattr(repair, "OUTPUT_ARRAYS_PATH", arrays_path)
        monkeypatch.setattr(repair.os, "link", original_link)

        def competing_link(source, destination):
            destination = repair.Path(destination)
            if destination == raced_path:
                destination.write_bytes(b"competing writer")
            return original_link(source, destination)

        monkeypatch.setattr(repair.os, "link", competing_link)
        with pytest.raises(FileExistsError):
            repair._write_new_artifact_pair({"status": "ours"}, {"values": np.arange(2)})
        assert raced_path.read_bytes() == b"competing writer"
        if label == "arrays":
            assert not result_path.exists()
        else:
            assert not arrays_path.exists()
