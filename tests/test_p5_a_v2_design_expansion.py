"""Software-only contracts for the protocol-v1 production runner.

These tests never estimate coverage/precision and never execute an outer or
inner simulation, resource benchmark, pilot fit, or confirmatory analysis.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from tools import p5_a_v2_design_expansion as runner


def _source_hashes() -> dict[str, str]:
    return {"frozen-input": "a" * 64}


def _chunk_key(**overrides):
    key = {
        "protocol_hash": runner.PROTOCOL_SHA256,
        "source_hashes": _source_hashes(),
        "runner_hash": "b" * 64,
        "environment_digest": "c" * 64,
        "entropy": runner.SEED_ENTROPY,
        "projection": runner.PROJECTION_METHODS[0],
        "R": 12,
        "T": 32,
        "decile": 0,
        "inner_start": 0,
        "inner_stop": 100,
    }
    key.update(overrides)
    return key


def _run_identity() -> dict[str, object]:
    return {
        "protocol_sha256": runner.PROTOCOL_SHA256,
        "source_hashes": _source_hashes(),
        "runner_sha256": "b" * 64,
        "environment_digest": "c" * 64,
        "entropy": runner.SEED_ENTROPY,
    }


def _complete_chunk(key=None):
    key = _chunk_key() if key is None else key
    row = runner._complete_row(0, 17, np.array([0.0, -0.01]), np.array([0.0, 0.01]))
    rows = np.empty(runner.CHUNK_SIZE, dtype=runner.ROW_DTYPE)
    for index in range(runner.CHUNK_SIZE):
        values = list(row)
        values[0] = index + key["inner_start"]
        values[1] = (17 + index) % runner.OUTER_REPLICATES
        rows[index] = tuple(values)
    return rows


def _status_one_chunk(key=None):
    key = _chunk_key() if key is None else key
    rows = np.empty(runner.CHUNK_SIZE, dtype=runner.ROW_DTYPE)
    for index in range(runner.CHUNK_SIZE):
        rows[index] = runner._failed_row(index + key["inner_start"])
    return rows


def test_frozen_grid_and_seed_namespaces_match_protocol():
    assert runner.R_GRID == (12, 16, 20, 24, 28, 32)
    assert runner.T_GRID == (32, 40, 48, 56, 64)
    assert (runner.OUTER_REPLICATES, runner.DECILES, runner.INNER_STUDIES) == (1000, 10, 5000)
    assert (runner.BOOTSTRAP_REPLICATES, runner.CHUNK_SIZE, runner.WORKERS) == (5000, 100, 6)
    assert runner.ALPHA_MC == pytest.approx(0.05 / 1200, rel=0, abs=0)
    assert runner._outer_spawn_key(23, resource_only=False) == (1, 23)
    assert runner._outer_spawn_key(23, resource_only=True) == (4, 0, 23)
    assert runner._inner_spawn_key(4, 29, runner.PROJECTION_METHODS[0], resource_only=False) == (2, 4, 29)
    assert runner._bootstrap_spawn_key(4, 29, 77, runner.PROJECTION_METHODS[1], resource_only=False) == (
        3, 4, 29, 77,
    )
    assert runner._inner_spawn_key(4, 29, runner.PROJECTION_METHODS[1], resource_only=True) == (
        4, 1, 4, 1, 29,
    )
    assert runner._bootstrap_spawn_key(4, 29, 77, runner.PROJECTION_METHODS[1], resource_only=True) == (
        4, 2, 4, 1, 29, 77,
    )


def test_inner_rng_uses_protocol_rank_then_c_order_normal_shapes():
    spawn_key = (2, 3, 17)
    actual_rng = runner._rng_for_key(spawn_key)
    actual_rank, actual_arrays = runner._draw_maximum_inner_normals(actual_rng)

    expected_rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(entropy=runner.SEED_ENTROPY, spawn_key=spawn_key)),
    )
    assert actual_rank == int(expected_rng.integers(100))
    expected_arrays = (
        expected_rng.standard_normal((32, 2), dtype=np.float64),
        expected_rng.standard_normal((64, 2), dtype=np.float64),
        expected_rng.standard_normal((32, 64, 2), dtype=np.float64),
        expected_rng.standard_normal((64, 8, 2), dtype=np.float64),
        expected_rng.standard_normal((32, 64, 8, 2), dtype=np.float64),
    )
    assert tuple(array.shape for array in actual_arrays) == (
        (32, 2), (64, 2), (32, 64, 2), (64, 8, 2), (32, 64, 8, 2),
    )
    for actual, expected in zip(actual_arrays, expected_arrays, strict=True):
        assert actual.flags.c_contiguous
        assert np.array_equal(actual, expected)


def test_crossed_bootstrap_weights_use_ordered_maximum_uniform_arrays():
    bundle_uniforms = np.arange(32, dtype=np.float64) / 32.0
    path_uniforms = np.arange(64, dtype=np.float64) / 64.0
    batch_uniforms = np.broadcast_to(
        np.arange(8, dtype=np.float64) / 8.0,
        (64, 8),
    ).copy()

    class FixedRng:
        def __init__(self):
            self.values = [bundle_uniforms, path_uniforms, batch_uniforms]
            self.calls = []

        def random(self, shape, dtype):
            self.calls.append((shape, dtype))
            values = self.values.pop(0)
            assert values.shape == shape
            return values.astype(dtype, copy=False)

    rng = FixedRng()
    weights = runner._draw_crossed_bootstrap_weights(rng, bundles=12, paths=32)
    assert rng.calls == [((32,), np.float64), ((64,), np.float64), ((64, 8), np.float64)]

    bundle_indices = np.floor(bundle_uniforms * 12).astype(np.int64)[:12]
    path_indices = np.floor(path_uniforms * 32).astype(np.int64)[:32]
    bundle_counts = np.bincount(bundle_indices, minlength=12)
    path_counts = np.bincount(path_indices, minlength=32)
    expected = bundle_counts[:, None, None] * path_counts[None, :, None]
    assert weights.shape == (12, 32, 8)
    assert weights.dtype == np.uint16
    assert np.array_equal(weights, np.broadcast_to(expected, weights.shape))


def test_fixed_width_rows_apply_closed_intervals_and_status_sentinels():
    assert runner.ROW_DTYPE.names == (
        "inner_index", "selected_outer_index", "L1", "U1", "L2", "U2",
        "coverage_1", "coverage_2", "joint_coverage", "precision_1", "precision_2",
        "joint_precision", "status",
    )
    assert runner.ROW_DTYPE.itemsize == 43
    assert runner.ROW_DTYPE.isalignedstruct is False

    complete = runner._complete_row(0, 12, np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    assert complete[6:12] == (1, 1, 1, 1, 1, 1)
    assert complete[12] == 0
    failed = runner._failed_row(0)
    assert all(np.isnan(value) for value in failed[2:6])
    assert failed[6:12] == (255, 255, 255, 255, 255, 255)
    assert failed[12] == 1

    _validate_key = _chunk_key()
    runner._validate_chunk_array(_complete_chunk(_validate_key), _validate_key)
    runner._validate_chunk_array(_status_one_chunk(_validate_key), _validate_key)

    inconsistent = _complete_chunk(_validate_key)
    inconsistent["coverage_1"][0] = 0
    inconsistent["joint_coverage"][0] = 0
    with pytest.raises(runner.RunnerIntegrityError, match="disagrees with its interval endpoints"):
        runner._validate_chunk_array(inconsistent, _validate_key)


def test_chunk_key_rejects_out_of_family_ranges_and_projection_paths():
    valid = _chunk_key()
    runner._validate_chunk_key(valid)
    with pytest.raises(runner.RunnerIntegrityError, match="range"):
        runner._validate_chunk_key({**valid, "inner_stop": 101})
    with pytest.raises(runner.RunnerIntegrityError, match="projection"):
        runner._validate_chunk_key({**valid, "projection": "../../outside"})
    with pytest.raises(runner.RunnerIntegrityError, match="grid cell"):
        runner._validate_chunk_key({**valid, "R": 13})


def test_chunk_store_commits_once_and_validates_resume(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "outer_manifest.json").write_text("{}", encoding="utf-8")
    key = _chunk_key()
    store = runner.ChunkStore(run_dir, _run_identity())
    staged = runner._stage_chunk(_complete_chunk(key), store.staging_dir, key)
    store.commit(key, staged["staged_name"], staged["sha256"])
    assert store.is_committed(key)
    assert store.committed_bytes > 0

    reopened = runner.ChunkStore(run_dir, _run_identity())
    assert reopened.is_committed(key)
    with pytest.raises(runner.RunnerIntegrityError, match="already committed"):
        another = runner._stage_chunk(_complete_chunk(key), reopened.staging_dir, key)
        reopened.commit(key, another["staged_name"], another["sha256"])


def test_chunk_store_recovers_publish_after_pending_record(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "outer_manifest.json").write_text("{}", encoding="utf-8")
    key = _chunk_key()
    store = runner.ChunkStore(run_dir, _run_identity())
    staged = runner._stage_chunk(_complete_chunk(key), store.staging_dir, key)
    target = store.chunks_dir / runner._chunk_filename(key)
    store._append(
        {
            "schema": runner.LEDGER_SCHEMA,
            "event": "pending",
            "chunk_key_id": runner._chunk_key_id(key),
            "chunk_key": key,
            "sha256": staged["sha256"],
            "byte_size": staged["byte_size"],
            "staged_name": staged["staged_name"],
        },
    )
    os.link(store.staging_dir / staged["staged_name"], target)

    recovered = runner.ChunkStore(run_dir, _run_identity())
    assert recovered.is_committed(key)
    assert not (store.staging_dir / staged["staged_name"]).exists()
    assert len(recovered._read_events()) == 2


def test_chunk_store_truncates_only_a_torn_final_journal_record(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "outer_manifest.json").write_text("{}", encoding="utf-8")
    store = runner.ChunkStore(run_dir, _run_identity())
    complete_event = {
        "schema": runner.LEDGER_SCHEMA,
        "event": "pending",
        "chunk_key_id": runner._chunk_key_id(_chunk_key()),
        "chunk_key": _chunk_key(),
        "sha256": "d" * 64,
        "byte_size": 0,
        "staged_name": "chunk-not-present.npy",
    }
    store._append(complete_event)
    abandoned_event = {
        **complete_event,
        "event": "abandoned",
        "reason": "test fixture",
    }
    store._append(abandoned_event)
    with store.journal_path.open("ab") as handle:
        handle.write(b'{"schema":"torn')
        handle.flush()
        os.fsync(handle.fileno())

    reopened = runner.ChunkStore(run_dir, _run_identity())
    events = reopened._read_events()
    assert len(events) == 2
    assert json.loads(store.journal_path.read_text(encoding="utf-8").splitlines()[0]) == complete_event
    assert events[1]["event"] == "abandoned"


def test_chunk_publication_refuses_competing_destination(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "outer_manifest.json").write_text("{}", encoding="utf-8")
    key = _chunk_key()
    store = runner.ChunkStore(run_dir, _run_identity())
    staged = runner._stage_chunk(_complete_chunk(key), store.staging_dir, key)
    target = store.chunks_dir / runner._chunk_filename(key)
    original_link = runner.os.link

    def competing_link(source, destination):
        destination = runner.Path(destination)
        if destination == target:
            destination.write_bytes(b"competing writer")
        return original_link(source, destination)

    monkeypatch.setattr(runner.os, "link", competing_link)
    with pytest.raises(FileExistsError):
        store.commit(key, staged["staged_name"], staged["sha256"])
    assert target.read_bytes() == b"competing writer"


def test_expansion_commands_refuse_before_source_reads(monkeypatch):
    def forbidden_source_read():
        raise AssertionError("source validation must not run before authorization")

    monkeypatch.setattr(runner, "_verify_sources", forbidden_source_read)
    with pytest.raises(PermissionError, match="authorization"):
        runner.run_resource_benchmark()
    with pytest.raises(PermissionError, match="authorization"):
        runner.run_design_expansion()


def test_cli_refusal_does_not_enter_benchmark_or_simulation(monkeypatch, capsys):
    def forbidden_source_read():
        raise AssertionError("CLI refusal reached source validation")

    monkeypatch.setattr(runner, "_verify_sources", forbidden_source_read)
    with pytest.raises(SystemExit) as exc:
        runner.run_cli(["benchmark"])
    assert exc.value.code == 2
    assert "resource benchmark requires separate explicit expansion authorization" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        runner.run_cli(["simulate"])
    assert exc.value.code == 2
    assert "design-expansion simulation requires separate explicit authorization" in capsys.readouterr().err


def test_benchmark_report_must_match_current_sources_and_resource_caps(tmp_path):
    environment = {
        "platform_system": "Darwin",
        "platform_release": "27.0.0",
        "machine": "arm64",
        "python": "3.11.15",
        "numpy": "2.4.6",
        "scipy": "1.17.1",
        "blas_backend": "apple_accelerate",
        "veclib_maximum_threads": "1",
        "worker_processes": 6,
    }
    environment_digest = runner._sha256_bytes(runner._canonical_json(environment))
    measured = {
        "outer_stage_seconds": 1.0,
        "six_chunk_wave_seconds": 1.0,
        "fixed_setup_seconds": 1.0,
        "manifest_serialization_seconds": 1.0,
        "peak_aggregate_rss_bytes": 1000,
        "transient_staging_high_water_bytes": 100,
        "maximum_chunk_bytes": 100,
        "complete_manifest_and_ledger_bytes": 1000,
        "all_benchmark_rows_estimable": True,
        "free_scratch_bytes_before_launch": 10 * runner.GIB,
    }
    benchmark_cells = [
        {
            "R": 32,
            "T": 64,
            "decile": decile,
            "projection": projection,
            "inner_start": 0,
            "inner_stop": runner.CHUNK_SIZE,
        }
        for decile in (0, 4, 9)
        for projection in runner.PROJECTION_METHODS
    ]
    report = {
        "schema": runner.BENCHMARK_SCHEMA,
        "status": "PASS",
        "protocol_sha256": runner.PROTOCOL_SHA256,
        "source_hashes": _source_hashes(),
        "runner_sha256": "b" * 64,
        "environment": environment,
        "environment_digest": environment_digest,
        "confirmatory_execution_authorized": False,
        "expansion_benchmark_authorized": True,
        "resource_namespace": "(4,...)",
        "benchmark_cells": benchmark_cells,
        "statistical_outputs_persisted": False,
        "coverage_or_precision_denominators_emitted": False,
        "error": None,
        "measured": measured,
        "projection": {
            "runtime_seconds": 2.0 * (1.0 + 5000 * 1.0 + 1.0 + 1.0),
            "peak_rss_bytes": 2000,
            "scratch_and_ledger_bytes": 2 * (30000 * 100 + 1000 + 100),
        },
        "limits": {
            "runtime_seconds": runner.RUNTIME_LIMIT_SECONDS,
            "peak_rss_bytes": runner.MAX_PEAK_RSS_BYTES,
            "scratch_and_ledger_bytes": runner.MAX_SCRATCH_AND_LEDGER_BYTES,
            "minimum_free_scratch_bytes": runner.MIN_FREE_SCRATCH_BYTES,
            "safety_factor": 2,
        },
    }
    report_path = tmp_path / "benchmark.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    loaded, digest = runner._validate_benchmark_report(
        report_path,
        source_hashes=_source_hashes(),
        runner_sha256="b" * 64,
        environment_digest=environment_digest,
    )
    assert loaded["status"] == "PASS"
    assert digest == runner._sha256_file(report_path)

    report["measured"]["outer_stage_seconds"] = 0.0
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(PermissionError, match="non-positive measurement"):
        runner._validate_benchmark_report(
            report_path,
            source_hashes=_source_hashes(),
            runner_sha256="b" * 64,
            environment_digest=environment_digest,
        )
    report["measured"]["outer_stage_seconds"] = 1.0
    report_path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(PermissionError, match="runner_sha256"):
        runner._validate_benchmark_report(
            report_path,
            source_hashes=_source_hashes(),
            runner_sha256="e" * 64,
            environment_digest=environment_digest,
        )


def test_exact_binomial_lower_bound_handles_zero_and_full_success():
    assert runner._clopper_pearson_lower(0, 5000) == 0.0
    all_success_lower = runner._clopper_pearson_lower(5000, 5000)
    assert 0.0 < all_success_lower < 1.0
    assert np.isclose(all_success_lower, runner.ALPHA_MC ** (1 / 5000), rtol=1e-12, atol=0.0)
    with pytest.raises(ValueError, match="counts"):
        runner._clopper_pearson_lower(5001, 5000)


def test_outer_numerical_failure_is_terminal_and_never_selects_a_candidate():
    summary = runner._outer_failure_summary(
        runner.NonEstimableError("outer component estimate 9 failed numerically"),
        source_hashes=_source_hashes(),
        runner_sha256="b" * 64,
        environment_digest="c" * 64,
        benchmark_sha256="d" * 64,
        elapsed_seconds=3.5,
    )
    assert summary["status"] == "inconclusive"
    assert summary["selection_status"] == "no_candidate_due_to_outer_nonestimable_record"
    assert summary["precision_planning_candidate"] is None
    assert summary["failure_stage"] == "outer_covariance_ensemble"
    assert summary["committed_chunk_count"] is None
    assert summary["confirmatory_sample_size_selected"] is False
    assert summary["confirmatory_execution_authorized"] is False


def test_chunk_store_refuses_symlink_storage_without_touching_external_files(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    protected = external / "chunk-user-data.npy"
    protected.write_bytes(b"must remain untouched")
    (run_dir / ".staging").symlink_to(external, target_is_directory=True)
    (run_dir / "chunks").mkdir()

    with pytest.raises(runner.RunnerIntegrityError, match="must not be symlinks"):
        runner.ChunkStore(run_dir, _run_identity())
    assert protected.read_bytes() == b"must remain untouched"


def test_runtime_deadline_survives_resume_and_terminal_failure_blocks_reentry(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    identity = _run_identity()
    first = runner._load_or_create_runtime_state(run_dir, identity)
    resumed = runner._load_or_create_runtime_state(run_dir, identity)
    assert resumed == first
    assert resumed["deadline_at_epoch_seconds"] - resumed["started_at_epoch_seconds"] == (
        runner.RUNTIME_LIMIT_SECONDS
    )

    terminal = runner._mark_runtime_terminal(run_dir, resumed)
    assert terminal["terminal_failure"] is True
    with pytest.raises(runner.RunnerIntegrityError, match="terminal"):
        runner._load_or_create_runtime_state(run_dir, identity)


def test_run_directory_recovery_removes_only_known_atomic_write_temporaries(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    temporary = run_dir / ".manifest.json.random.tmp"
    temporary.write_bytes(b"interrupted atomic write")
    runner._prepare_run_directory(run_dir)
    assert not temporary.exists()

    unregistered = run_dir / "user-data.bin"
    unregistered.write_bytes(b"preserve")
    with pytest.raises(runner.RunnerIntegrityError, match="unregistered path"):
        runner._prepare_run_directory(run_dir)
    assert unregistered.read_bytes() == b"preserve"

    terminal_run = tmp_path / "terminal"
    terminal_run.mkdir()
    marker = terminal_run / ".runtime-state-interrupted.tmp"
    marker.write_bytes(b'{"terminal_failure": true}')
    with pytest.raises(runner.RunnerIntegrityError, match="interrupted terminal-state marker"):
        runner._prepare_run_directory(terminal_run)
    assert marker.exists()


def test_run_manifest_binds_the_persisted_runtime_deadline(tmp_path):
    identity = {
        "benchmark_report_sha256": "d" * 64,
        "resource_projection": {"runtime_seconds": 7200},
    }
    runtime_state = runner._runtime_state_payload(identity, 1_700_000_000)
    manifest = runner._write_run_manifest(identity, "e" * 64, 128, runtime_state)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    assert runner._verify_run_manifest(path, identity, runtime_state) == manifest
    changed_deadline = dict(runtime_state, deadline_at_epoch_seconds=runtime_state["deadline_at_epoch_seconds"] + 1)
    with pytest.raises(runner.RunnerIntegrityError, match="runtime state"):
        runner._verify_run_manifest(path, identity, changed_deadline)
