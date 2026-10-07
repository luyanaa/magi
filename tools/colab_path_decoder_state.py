from pathlib import Path
import json

pid_file = Path('/content/path_decoder_m6_experiment_full.pid')
log_file = Path('/content/path_decoder_m6_experiment_full.log')
output = Path('/content/path_decoder_m6_experiment')
pid = int(pid_file.read_text()) if pid_file.exists() else None
proc_stat = Path(f'/proc/{pid}/stat') if pid is not None else None
proc_state = proc_stat.read_text().split()[2] if proc_stat and proc_stat.exists() else None
cmdline = Path(f'/proc/{pid}/cmdline') if pid is not None else None
protocol_path = output / 'protocol.json'
summary_path = output / 'summary.json'
protocol = json.loads(protocol_path.read_text()) if protocol_path.is_file() else None
summary = json.loads(summary_path.read_text()) if summary_path.is_file() else None
runs = summary.get('runs', []) if summary else []
arm_metadata = {}
for arm in ('path_b1', 'endpoint_b1', 'endpoint_b4', 'path_b4'):
    path = output / 'arms' / arm / 'run_metadata.json'
    arm_metadata[arm] = json.loads(path.read_text()) if path.is_file() else None
lines = log_file.read_text(errors='replace').splitlines() if log_file.exists() else []
print(json.dumps({
    'pid': pid,
    'process_alive': bool(proc_state and proc_state != 'Z'),
    'process_state': proc_state,
    'process_command': (
        cmdline.read_bytes().replace(b'\x00', b' ').decode(errors='replace')
        if cmdline and cmdline.exists() else None),
    'protocol_status': protocol.get('run_status') if protocol else None,
    'summary_status': summary.get('run_status') if summary else None,
    'completed_arms': [run['arm'] for run in runs],
    'run_metadata': arm_metadata,
    'log_first_lines': lines[:12],
    'log_last_lines': lines[-30:],
}, indent=2))
