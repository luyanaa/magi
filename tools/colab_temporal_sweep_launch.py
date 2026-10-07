from pathlib import Path
import json
import subprocess
import sys

root = Path('/content/brain_moe_pinn')
runner = root / 'tools/temporal_refinement_m_sweep.py'
config_path = Path('/content/temporal_sweep_run_config.json')
output = Path('/content/temporal_refinement_m_sweep')
log_path = Path('/content/temporal_refinement_m_sweep_full.log')
pid_path = Path('/content/temporal_refinement_m_sweep_full.pid')
if not runner.is_file() or not config_path.is_file():
    raise FileNotFoundError('sweep runner or per-run config is missing')
run_config = json.loads(config_path.read_text())
m_values = [int(value) for value in run_config.get('m_values', [])]
allowed = [1, 3, 6, 15]
if (not m_values or len(set(m_values)) != len(m_values)
        or m_values != [m for m in allowed if m in m_values]):
    raise ValueError(f'm_values must be a non-empty ordered subset of {allowed}')
if output.exists():
    raise FileExistsError(f'refusing to overwrite existing sweep output: {output}')
if pid_path.exists():
    old_pid = int(pid_path.read_text())
    stat_path = Path(f'/proc/{old_pid}/stat')
    if stat_path.exists() and stat_path.read_text().split()[2] != 'Z':
        raise RuntimeError(f'full sweep already appears active with pid {old_pid}')
    pid_path.unlink()
command = [
    sys.executable, str(runner),
    '--m-values', *[str(value) for value in m_values],
    '--phase-steps', '3000',
    '--max-samples', '10000',
    '--rollout', '8',
    '--seed', '42',
    '--diagnostic-samples', '32',
    '--sigma-min', '1e-6',
    '--output-dir', str(output),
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
    'm_values': m_values,
    'command': command,
    'log': str(log_path),
    'output': str(output),
}, indent=2))
