from pathlib import Path
import json
import os
import subprocess
import sys

root = Path('/content/brain_moe_pinn')
runner = root / 'tools/temporal_refinement_m_sweep.py'
if not runner.is_file():
    raise FileNotFoundError(runner)
log_path = Path('/content/temporal_m_sweep_preflight.log')
pid_path = Path('/content/temporal_m_sweep_preflight.pid')
if pid_path.exists():
    old_pid = int(pid_path.read_text())
    stat_path = Path(f'/proc/{old_pid}/stat')
    if stat_path.exists() and stat_path.read_text().split()[2] != 'Z':
        raise RuntimeError(f'preflight already appears active with pid {old_pid}')
    pid_path.unlink()
command = [
    sys.executable, str(runner),
    '--m-values', '15', '--phase-steps', '1', '--max-samples', '1',
    '--output-dir', '/content/temporal_refinement_m_sweep_preflight',
]
log_stream = log_path.open('w')
process = subprocess.Popen(
    command, cwd=root, stdin=subprocess.DEVNULL,
    stdout=log_stream, stderr=subprocess.STDOUT,
    start_new_session=True, close_fds=True,
)
pid_path.write_text(str(process.pid) + '\n')
print(json.dumps({
    'pid': process.pid,
    'command': command,
    'log': str(log_path),
    'output': '/content/temporal_refinement_m_sweep_preflight',
}, indent=2))
