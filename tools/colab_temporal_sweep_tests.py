import subprocess
import sys

cwd = "/content/brain_moe_pinn"
tests = [
    "tests/test_manifest_dataset.py::test_loader_filters_requested_merged_sources_before_splitting",
    "tests/test_manifest_dataset.py::test_loader_preserves_positional_roles_after_source_filter_addition",
    "tests/test_manifest_dataset.py::test_loader_seed_repeats_training_order_and_windows",
    "tests/test_free_run_metrics.py",
    "tests/test_remote_free_run_eval.py",
    "tests/test_temporal_refinement_m_sweep.py",
]
result = subprocess.run(
    [sys.executable, "-m", "pytest", "-q", *tests],
    cwd=cwd,
    text=True,
    capture_output=True,
)
print(result.stdout, end="")
print(result.stderr, end="", file=sys.stderr)
if result.returncode:
    raise RuntimeError(f"targeted regression tests failed with {result.returncode}")
