import subprocess
import sys

result = subprocess.run(
    [
        sys.executable, "-m", "pytest", "-q",
        "tests/test_remote_free_run_eval.py::test_validation_window_hash_uses_raw_controls_across_m_substeps",
    ],
    cwd="/content/brain_moe_pinn",
    text=True,
    capture_output=True,
)
print(result.stdout, end="")
print(result.stderr, end="", file=sys.stderr)
if result.returncode:
    raise RuntimeError(f"focused control-hash test failed with {result.returncode}")
