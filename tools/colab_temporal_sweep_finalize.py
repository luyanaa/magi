import subprocess
import sys

command = [
    sys.executable,
    "/content/brain_moe_pinn/tools/temporal_refinement_m_sweep.py",
    "--m-values", "15",
    "--phase-steps", "1",
    "--max-samples", "1",
    "--output-dir", "/content/temporal_refinement_m_sweep_preflight",
]
result = subprocess.run(
    command,
    cwd="/content/brain_moe_pinn",
    text=True,
    capture_output=True,
)
print(result.stdout, end="")
print(result.stderr, end="", file=sys.stderr)
raise SystemExit(result.returncode)
