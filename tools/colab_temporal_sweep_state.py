from pathlib import Path
import json

pid_file = Path('/content/temporal_refinement_m_sweep_full.pid')
log_file = Path('/content/temporal_refinement_m_sweep_full.log')
output = Path('/content/temporal_refinement_m_sweep')
pid = int(pid_file.read_text()) if pid_file.exists() else None
proc_stat = Path(f'/proc/{pid}/stat')
proc_state = proc_stat.read_text().split()[2] if proc_stat.exists() else None
cmdline = Path(f'/proc/{pid}/cmdline')
summary_path = output / 'summary.json'
summary = json.loads(summary_path.read_text()) if summary_path.is_file() else None
runs = summary.get('runs', []) if summary else []
metadata = {}
for m_value in (1, 3, 6, 15):
    path = output / f'M_{m_value}/run_metadata.json'
    metadata[str(m_value)] = json.loads(path.read_text()) if path.is_file() else None
lines = log_file.read_text(errors='replace').splitlines() if log_file.exists() else []
print(json.dumps({
    'pid': pid,
    'process_alive': bool(proc_state and proc_state != 'Z'),
    'process_state': proc_state,
    'process_command': cmdline.read_bytes().replace(b'\x00', b' ').decode(errors='replace') if cmdline.exists() else None,
    'protocol_status': (json.loads((output / 'protocol.json').read_text()).get('run_status')
                        if (output / 'protocol.json').is_file() else None),
    'summary_status': summary.get('run_status') if summary else None,
    'completed_m_values': [run['M'] for run in runs],
    'run_metadata': metadata,
    'log_first_lines': lines[:12],
    'log_last_lines': lines[-30:],
}, indent=2))
